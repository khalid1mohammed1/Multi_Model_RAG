"""
Qwen2.5-VL Processor Module

This module provides a processor class for Qwen2.5-VL-7B-Instruct model
for image analysis and OCR tasks.
"""

import torch
import base64
import os
from typing import List, Union, Dict, Optional
from pathlib import Path
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from qwen_vl_utils import process_vision_info


class QwenVLProcessor:
    """
    A processor class for Qwen2.5-VL-7B-Instruct model.
    
    Supports image encoding, message preparation, and batch processing.
    Uses 4-bit quantization for memory efficiency.
    """
    
    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        device: str = "cuda",
        min_pixels: int = 128*28*28,
        max_pixels: int = 1024*28*28,
        cache_dir: Optional[str] = None
    ):
        """
        Initialize the Qwen2.5-VL processor.
        
        Args:
            model_name: HuggingFace model name or path
            device: Device to load model on ("cuda" or "cpu")
            min_pixels: Minimum image pixels for processing
            max_pixels: Maximum image pixels for processing
            cache_dir: Directory to cache model weights
        """
        os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
        
        if device == "cuda":
            torch.cuda.empty_cache()

        # 4-bit quantization configuration for memory efficiency
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4"
        )

        print(f"Loading model: {model_name}...")
        
        # Load model with eager attention (compatible with T4 GPUs)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            quantization_config=quantization_config,
            attn_implementation="eager",
            cache_dir=cache_dir,
        )

        # Load processor with image size constraints
        self.processor = AutoProcessor.from_pretrained(
            model_name,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            use_fast=True
        )
        
        self.device = device
        print("Model loaded successfully!")

    def _encode_image(self, image_path: str) -> str:
        """
        Encode an image file to base64 string.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Base64 encoded image string with data URI prefix
        """
        with open(image_path, "rb") as image_file:
            encoded_string = base64.b64encode(image_file.read()).decode('utf-8')
        return f"data:image/jpeg;base64,{encoded_string}"

    def prepare_messages(
        self, 
        image_paths: Union[str, List[str]], 
        prompt: str
    ) -> List[Dict]:
        """
        Prepare chat messages for the model.
        
        Args:
            image_paths: Single image path or list of paths
            prompt: Text prompt for the model
            
        Returns:
            List of message dictionaries
        """
        if isinstance(image_paths, str):
            image_paths = [image_paths]
            
        messages = []
        for path in image_paths:
            encoded_image = self._encode_image(path)
            messages.append({
                "role": "user",
                "content": [
                    {"type": "image", "image": encoded_image},
                    {"type": "text", "text": prompt}
                ]
            })
        return messages

    def process_images(
        self,
        image_paths: Union[str, List[str]],
        prompt: str,
        max_new_tokens: int = 2000,
        temperature: float = 0.01,
        top_p: float = 0.9
    ) -> List[str]:
        """
        Process images and generate responses.
        
        Args:
            image_paths: Image path(s) to process
            prompt: Prompt for the model
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature (0-1)
            top_p: Top-p sampling parameter
            
        Returns:
            List of generated text responses
        """
        messages = self.prepare_messages(image_paths, prompt)
        
        with torch.inference_mode():
            # Apply chat template
            text = self.processor.apply_chat_template(
                messages, 
                tokenize=False, 
                add_generation_prompt=True
            )
            
            # Process vision inputs
            image_inputs, video_inputs = process_vision_info(messages)
            
            # Prepare input tensors
            inputs = self.processor(
                text=[text], 
                images=image_inputs, 
                videos=video_inputs, 
                padding=True, 
                return_tensors="pt"
            ).to(self.model.device)

            # Generate response
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                pad_token_id=self.processor.tokenizer.pad_token_id,
                eos_token_id=self.processor.tokenizer.eos_token_id,
            )
            
            # Trim input tokens from output
            generated_ids_trimmed = [
                out_ids[len(in_ids):] 
                for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            
            # Decode response
            return self.processor.batch_decode(
                generated_ids_trimmed, 
                skip_special_tokens=True, 
                clean_up_tokenization_spaces=False
            )


def main():
    """Example usage of QwenVLProcessor."""
    import time
    from pathlib import Path
    
    # Initialize processor
    processor = QwenVLProcessor()
    
    # Get project root directory
    project_root = Path(__file__).parent.parent
    data_dir = project_root / "data"
    
    # Process single image (use any image from data folder)
    sample_images = list(data_dir.glob("*.{jpg,jpeg,png,webp}"))
    if not sample_images:
        print("No sample images found in data/ folder")
        return
    
    image_path = str(sample_images[0])
    print(f"Processing: {image_path}")
    
    start_time = time.time()
    
    result = processor.process_images(
        image_paths=image_path,
        prompt="""You are an expert OCR model. Extract all text from this image 
        in detail and in great precision."""
    )
    
    print(f"Result: {result[0]}")
    print(f"Time: {time.time() - start_time:.2f} seconds")


if __name__ == "__main__":
    main()
