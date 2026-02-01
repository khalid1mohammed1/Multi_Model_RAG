"""
Image Retriever Module using VisRAG-Ret

This module provides semantic image retrieval capabilities using
the VisRAG-Ret model from HuggingFace.
"""

import os
import json
import pickle
import time
from typing import List, Optional, Dict, Any
from pathlib import Path

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


class ImageRetriever:
    """
    A class for semantic image retrieval using VisRAG-Ret.
    
    Features:
    - Load and index images from a directory
    - Compute embeddings using VisRAG-Ret model
    - Query images using text similarity
    - Cache embeddings for faster reloading
    """
    
    def __init__(
        self,
        model_name: str = "openbmb/VisRAG-Ret",
        use_cuda: bool = True
    ):
        """
        Initialize the Image Retriever.
        
        Args:
            model_name: HuggingFace model name for VisRAG-Ret
            use_cuda: Whether to use GPU if available
        """
        self.images: List[Image.Image] = []
        self.image_paths: List[str] = []
        self.embeddings: Optional[np.ndarray] = None
        self.model = None
        self.tokenizer = None
        self.model_name = model_name
        self.use_cuda = use_cuda

    def _init_model(self):
        """Initialize the VisRAG-Ret model and tokenizer."""
        if self.model is None:
            print(f"Loading model: {self.model_name}...")
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, 
                trust_remote_code=True
            )
            
            device = 'cuda' if self.use_cuda and torch.cuda.is_available() else 'cpu'
            print(f"Using device: {device}")
            
            # Load model in float16 for memory efficiency
            self.model = AutoModel.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16,
                trust_remote_code=True
            ).to(device)
            
            # Disable KV cache for inference
            self.model.config.use_cache = False
            self.model.eval()
            print("Model loaded successfully!")

    def weighted_mean_pooling(
        self, 
        hidden: torch.Tensor, 
        attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Apply weighted mean pooling to hidden states.
        
        Args:
            hidden: Hidden states from model
            attention_mask: Attention mask
            
        Returns:
            Pooled representations
        """
        attention_mask_ = attention_mask * attention_mask.cumsum(dim=1)
        s = torch.sum(hidden * attention_mask_.unsqueeze(-1).float(), dim=1)
        d = attention_mask_.sum(dim=1, keepdim=True).float()
        return s / d

    @torch.no_grad()
    def encode(self, text_or_image_list: List) -> np.ndarray:
        """
        Encode text queries or images into embeddings.
        
        Args:
            text_or_image_list: List of text strings or PIL Images
            
        Returns:
            Normalized embedding vectors
        """
        self._init_model()
        
        device = next(self.model.parameters()).device
        all_reps = []
        
        for i in range(len(text_or_image_list)):
            item = text_or_image_list[i]
            
            if isinstance(item, str):
                # Text encoding
                inputs = {
                    "text": [item],
                    'image': [None],
                    'tokenizer': self.tokenizer
                }
            else:
                # Image encoding
                inputs = {
                    "text": [''],
                    'image': [item],
                    'tokenizer': self.tokenizer
                }
            
            # Forward pass without cache
            outputs = self.model(**inputs, use_cache=False)
            
            # Apply weighted mean pooling
            reps = self.weighted_mean_pooling(
                outputs.last_hidden_state, 
                outputs.attention_mask
            )
            all_reps.append(reps.cpu())
        
        # Normalize embeddings
        embeddings = F.normalize(
            torch.cat(all_reps, dim=0), 
            p=2, 
            dim=1
        ).numpy()
        
        return embeddings

    def load_images(
        self, 
        image_dir: str, 
        save_dir: Optional[str] = None,
        supported_formats: set = None
    ) -> None:
        """
        Load images and compute embeddings.
        
        Args:
            image_dir: Directory containing images
            save_dir: Directory to save cached embeddings
            supported_formats: Set of supported image extensions
        """
        if supported_formats is None:
            supported_formats = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
        
        print(f"\nLoading images from: {image_dir}")
        
        # Try to load cached embeddings
        if save_dir and os.path.exists(os.path.join(save_dir, 'embeddings.pkl')):
            print("Found existing embeddings, loading from cache...")
            
            with open(os.path.join(save_dir, 'embeddings.pkl'), 'rb') as f:
                self.embeddings = pickle.load(f)
                
            with open(os.path.join(save_dir, 'image_paths.json'), 'r') as f:
                self.image_paths = json.load(f)['image_paths']
                
            self.images = [
                Image.open(p).convert('RGB') 
                for p in self.image_paths
            ]
            
            print(f"Loaded {len(self.images)} images from cache")
            return

        # Find image files
        self.image_paths = [
            os.path.join(image_dir, f) 
            for f in os.listdir(image_dir)
            if os.path.splitext(f)[1].lower() in supported_formats
        ]

        if not self.image_paths:
            raise ValueError(f"No valid images found in {image_dir}")

        print(f"Found {len(self.image_paths)} images, computing embeddings...")

        # Load and convert images
        self.images = [
            Image.open(p).convert('RGB') 
            for p in tqdm(self.image_paths, desc="Loading images")
        ]
        
        # Compute embeddings
        self.embeddings = self.encode(self.images)
        
        # Cache embeddings if requested
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            
            with open(os.path.join(save_dir, 'embeddings.pkl'), 'wb') as f:
                pickle.dump(self.embeddings, f)
                
            with open(os.path.join(save_dir, 'image_paths.json'), 'w') as f:
                json.dump({'image_paths': self.image_paths}, f)
            
            print(f"Embeddings cached to {save_dir}")

    def query(
        self, 
        question: str, 
        k: int = 3
    ) -> List[Dict[str, Any]]:
        """
        Query images by semantic similarity.
        
        Args:
            question: Text query
            k: Number of top results to return
            
        Returns:
            List of dictionaries with image_path, score, and image
        """
        if self.embeddings is None:
            raise ValueError("No images loaded. Call load_images() first.")
        
        # Encode query with retrieval prompt
        query_text = [
            "Represent this query for retrieving relevant documents: " + question
        ]
        query_embedding = self.encode(query_text)
        
        # Compute similarity scores
        scores = (query_embedding @ self.embeddings.T)[0]
        top_k_indices = np.argsort(scores)[-k:][::-1]

        # Return results
        return [
            {
                'image_path': self.image_paths[idx],
                'score': float(scores[idx]),
                'image': self.images[idx]
            }
            for idx in top_k_indices
        ]

    def get_image_info(self, index: int) -> Dict[str, Any]:
        """
        Get information about a specific image.
        
        Args:
            index: Image index
            
        Returns:
            Dictionary with image information
        """
        if index >= len(self.images):
            raise IndexError(f"Index {index} out of range")
        
        return {
            'index': index,
            'path': self.image_paths[index],
            'size': self.images[index].size,
            'mode': self.images[index].mode
        }


def main():
    """Example usage of ImageRetriever."""
    import time
    from pathlib import Path
    
    retriever = ImageRetriever()
    
    # Get project directories (relative paths)
    project_root = Path(__file__).parent.parent
    image_dir = project_root / "data"
    embeddings_dir = project_root / "models" / "embeddings_cache"
    
    if not image_dir.exists():
        print(f"Image directory not found: {image_dir}")
        return
    
    start_time = time.time()
    retriever.load_images(str(image_dir), save_dir=str(embeddings_dir))
    
    # Query
    question = "What is the main topic of these documents?"
    results = retriever.query(question, k=5)
    
    print(f"\nQuery: {question}")
    print(f"\nTop {len(results)} results:")
    
    for i, result in enumerate(results, 1):
        print(f"{i}. {os.path.basename(result['image_path'])} "
              f"(Score: {result['score']:.4f})")
    
    print(f"\nTotal time: {time.time() - start_time:.2f} seconds")


if __name__ == "__main__":
    main()
