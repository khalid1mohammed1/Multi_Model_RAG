# VisRAG-Ret: Advanced Image Retrieval System

An AI-powered system designed to retrieve relevant document images based on natural language queries, optimized for high-performance inference on consumer-grade GPUs.

---

## 🟢 Credits & Inspiration

This project was developed as part of a technical learning session by Amr Osama, hosted by Ahmed El-emam.

**Eng:** Amr Osama

**Host:** Ahmed El-emam

---

## ⚙️ Engineering Optimizations & Technical Fixes

While following the original tutorial, I implemented several critical optimizations to transform the script from a basic prototype into a robust system capable of running on resource-constrained environments (specifically a single NVIDIA T4 GPU):

### 1. Memory Footprint Optimization (VRAM Management)

**Challenge:** Encountered CUDA Out of Memory (OOM) errors when processing image batches.

**Solution:** Re-engineered the inference pipeline to use Sequential Stream Processing. By processing images individually and explicitly clearing the CUDA cache after each operation, the system can now handle large datasets without crashing.

### 2. Cross-Library Dtype Alignment

**Challenge:** A RuntimeError occurred due to a mismatch between Half (float16) and Byte (4-bit) data types during the Attention mechanism.

**Solution:** Resolved the conflict by enforcing a unified FP16 (Half Precision) compute pipeline. This eliminated quantization-related bottlenecks while maintaining high retrieval accuracy.

### 3. State Persistence & Serialization Layer

**Challenge:** Redundant computation of high-dimensional embeddings on every execution, leading to wasted GPU hours.

**Solution:** Developed a Persistence Layer using Pickle and JSON serialization. This caching mechanism allows for near-instantaneous startup by loading pre-computed vectors from disk.

### 4. DynamicCache Conflict Resolution (Hot-Fix)

**Challenge:** An AttributeError surfaced within the transformers library due to an incompatibility with the DynamicCache object in the model's forward pass.

**Solution:** Implemented a Configuration Hot-fix by explicitly overriding the model's internal cache settings (use_cache=False), ensuring compatibility with the latest library versions.

### 5. Data Integrity & Path Validation

**Challenge:** Potential system crashes when loading cached data if the source image files were moved or deleted.

**Solution:** Integrated a Validation Logic that verifies the existence of every image path in the metadata before attempting to load the cache, ensuring the system's reliability and preventing "File Not Found" exceptions.

---

## 🚀 Core Features

- **Multimodal Retrieval:** Seamless integration of vision-language models with semantic search
- **Multi-Format Support:** Process PNG, JPG, WEBP, and PDF documents
- **High-Dimensional Vector Search:** Fast similarity matching on consumer GPUs
- **Advanced OCR:** Extract and translate text from images in multiple languages
- **PDF Processing:** Automated conversion of PDF documents to searchable images
- **Memory-Efficient:** 4-bit quantization for reduced VRAM requirements

---

## 📁 Project Structure

```
Multi_Model_RAG/
├── README.md                # Project documentation
├── requirements.txt         # Python dependencies
├── LICENSE                  # MIT License
├── .gitignore              # Git ignore rules
├── .gitattributes          # Git attributes
├── Multi_Model_RAG.ipynb   # Jupyter notebook (original)
├── src/
│   ├── __init__.py
│   ├── qwen_vl_processor.py  # Qwen2.5-VL processor
│   ├── image_retriever.py    # VisRAG-Ret retrieval
│   └── pdf_converter.py      # PDF to image conversion
├── data/                   # Sample data files
│   ├── moodys-rating-report.pdf
│   ├── *.png, *.jpg, *.webp
└── models/                 # Model cache directory
```

---

## 🔧 Installation & Setup

### Prerequisites

- **GPU:** NVIDIA T4, A100, or equivalent (8GB+ VRAM)
- **Python:** 3.10 or higher
- **RAM:** 16GB+ system memory
- **Disk:** 50GB+ available space

### Step 1: Clone the Repository

```bash
git clone https://github.com/yourusername/Multi_Model_RAG.git
cd Multi_Model_RAG
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 3: For PDF Processing (Linux/Google Colab)

```bash
apt-get install -y poppler-utils tesseract-ocr
```

### Step 4: Configure HuggingFace Token

```python
from huggingface_hub import login
login(token="your-hf-token")  # Get from https://huggingface.co/settings/tokens
```

---

## 💻 Quick Start

### Using Jupyter Notebook

```bash
jupyter notebook Multi_Model_RAG.ipynb
```

### Python Script Example

```python
import sys
sys.path.append('src')
from qwen_vl_processor import QwenVLProcessor
from image_retriever import ImageRetriever

# Initialize Qwen2.5-VL Processor
processor = QwenVLProcessor(
    model_name="Qwen/Qwen2.5-VL-7B-Instruct",
    device="cuda"
)

# Process single image
result = processor.process_images(
    image_paths="path/to/image.jpg",
    prompt="Extract all text from this image"
)
print(result[0])

# Initialize Image Retriever
retriever = ImageRetriever()
retriever.load_images("path/to/images/")
results = retriever.query("Your question here", k=5)
```

### PDF Conversion

```python
from pdf_converter import convert_pdf_to_images

images = convert_pdf_to_images(
    pdf_path="document.pdf",
    output_folder="output_dir",
    dpi=400
)
```

---

## 📚 Requirements

### Hardware Specifications

- **GPU:** NVIDIA GPU with 8GB+ VRAM (T4, A100, or similar)
- **Python:** 3.10+
- **RAM:** 16GB+ recommended

### Python Dependencies

```
torch>=2.0.0
transformers>=4.40.0
accelerate>=0.30.0
bitsandbytes>=0.43.0
qwen-vl-utils[decord]==0.0.8
huggingface_hub>=0.23.0
Pillow>=10.0.0
pdf2image>=1.17.0
pymupdf>=1.24.0
numpy>=1.26.0
tqdm>=4.66.0
timm>=1.0.0
sentencepiece>=0.2.0
```

---

## ⚙️ Configuration

### Model Parameters

**Qwen2.5-VL-7B-Instruct:**

- Min pixels: 128×28×28
- Max pixels: 1024×28×28
- Max new tokens: 2000
- Temperature: 0.01
- Top-p: 0.9

**4-bit Quantization:**

```python
from transformers import BitsAndBytesConfig
import torch

quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4"
)
```

---

## 📊 Example Use Cases

### OCR Text Extraction

```
"You are an expert OCR model. Extract all text from this image in detail."
```

### Arabic Translation

```
"Extract all text and translate to Arabic..."
```

### Page Number Detection

```
"Extract the page numbers in the upper right or left corner."
```

---

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/YourFeature`
3. Commit changes: `git commit -m 'Add YourFeature'`
4. Push to branch: `git push origin feature/YourFeature`
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- [Qwen Team](https://github.com/QwenLM) for Qwen2.5-VL
- [VisRAG-Ret](https://huggingface.co/openbmb/VisRAG-Ret) by BMBM
- [HuggingFace](https://huggingface.co/) for model hosting

---

## 📧 Contact

For questions or support, please open an issue on GitHub.

```
Multi_Model_RAG/
├── README.md                # Project documentation
├── requirements.txt         # Python dependencies
├── LICENSE                  # MIT License
├── .gitignore              # Git ignore rules
├── .gitattributes          # Git attributes
├── Multi_Model_RAG.ipynb   # Jupyter notebook (original)
├── src/
│   ├── __init__.py
│   ├── qwen_vl_processor.py  # Qwen2.5-VL processor
│   ├── image_retriever.py    # VisRAG-Ret retrieval
│   └── pdf_converter.py      # PDF to image conversion
├── data/                   # Sample data files
│   ├── moodys-rating-report.pdf
│   ├── *.png, *.jpg, *.webp
└── models/                 # Model cache directory
```

## 🛠️ Installation

1. **Clone the repository:**

```bash
git clone https://github.com/yourusername/Multi_Model_RAG.git
cd Multi_Model_RAG
```

2. **Install dependencies:**

```bash
pip install -r requirements.txt
```

3. **For PDF processing (Linux/Colab):**

```bash
apt-get install -y poppler-utils tesseract-ocr
```

4. **System requirements:**

- CUDA-capable GPU (recommended)
- 16GB+ RAM
- 50GB+ disk space

## 📋 Requirements

### Hardware

- NVIDIA GPU with 8GB+ VRAM (T4, A100, or similar)
- Python 3.10+

### Python Packages

```
torch>=2.0.0
transformers>=4.40.0
accelerate>=0.30.0
bitsandbytes>=0.43.0
qwen-vl-utils[decord]==0.0.8
huggingface_hub>=0.23.0
Pillow>=10.0.0
pdf2image>=1.17.0
pymupdf>=1.24.0
numpy>=1.26.0
tqdm>=4.66.0
timm>=1.0.0
sentencepiece>=0.2.0
```

## 🎯 Usage

### 1. Jupyter Notebook

```bash
jupyter notebook Multi_Model_RAG.ipynb
```

### 2. Python Script Example

```python
import sys
sys.path.append('src')

```

🟢 Credits & Inspiration
This project was developed as part of a technical learning session by Amr Osama, hosted by Ahmed El-emam.

Instructor: Amr Osama

Host: Ahmed El-emam

🛠️ Engineering Optimizations & Technical Fixes
While following the original tutorial, I implemented several critical optimizations to transform the script from a basic prototype into a robust system capable of running on resource-constrained environments (specifically a single NVIDIA T4 GPU):

1. Memory Footprint Optimization (VRAM Management)
   Challenge: Encountered CUDA Out of Memory (OOM) errors when processing image batches.

Solution: Re-engineered the inference pipeline to use Sequential Stream Processing. By processing images individually and explicitly clearing the CUDA cache after each operation, the system can now handle large datasets without crashing.

2. Cross-Library Dtype Alignment
   Challenge: A RuntimeError occurred due to a mismatch between Half (float16) and Byte (4-bit) data types during the Attention mechanism.

Solution: Resolved the conflict by enforcing a unified FP16 (Half Precision) compute pipeline. This eliminated quantization-related bottlenecks while maintaining high retrieval accuracy.

3. State Persistence & Serialization Layer
   Challenge: Redundant computation of high-dimensional embeddings on every execution, leading to wasted GPU hours.

Solution: Developed a Persistence Layer using Pickle and JSON serialization. This caching mechanism allows for near-instantaneous startup by loading pre-computed vectors from disk.

4. DynamicCache Conflict Resolution (Hot-Fix)
   Challenge: An AttributeError surfaced within the transformers library due to an incompatibility with the DynamicCache object in the model's forward pass.

Solution: Implemented a Configuration Hot-fix by explicitly overriding the model's internal cache settings (use_cache=False), ensuring compatibility with the latest library versions.

5. Data Integrity & Path Validation
   Challenge: Potential system crashes when loading cached data if the source image files were moved or deleted.

Solution: Integrated a Validation Logic that verifies the existence of every image path in the metadata before attempting to load the cache, ensuring the system's reliability and preventing "File Not Found" exceptions.

## 📝 Examples

```python
from qwen_vl_processor import QwenVLProcessor
from image_retriever import ImageRetriever

# Initialize Qwen2.5-VL Processor
processor = QwenVLProcessor(
    model_name="Qwen/Qwen2.5-VL-7B-Instruct",
    device="cuda"
)

# Process single image
result = processor.process_images(
    image_paths="path/to/image.jpg",
    prompt="Extract all text from this image"
)
print(result[0])

# Initialize Image Retriever
retriever = ImageRetriever()
retriever.load_images("path/to/images/")
```

results = retriever.query("Your question here", k=5)

````

### 3. Run PDF Conversion

```python
from pdf_converter import convert_pdf_to_images

images = convert_pdf_to_images(
    pdf_path="document.pdf",
    output_folder="output_dir",
    dpi=400
)
````

## 🔑 Setup & Configuration

### HuggingFace Token

1. Get your token from [HuggingFace Settings](https://huggingface.co/settings/tokens)
2. Login:

```python
from huggingface_hub import login
login(token="your-hf-token")
```

### Model Configuration

**Qwen2.5-VL-7B-Instruct Parameters:**

- `min_pixels`: 128*28*28 (minimum image size)
- `max_pixels`: 1024*28*28 (maximum image size)
- `max_new_tokens`: 2000 (response length)
- `temperature`: 0.01 (creativity level)
- `top_p`: 0.9 (nucleus sampling)

**4-bit Quantization Config:**

```python
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4"
)
```

## 📊 Example Prompts

### OCR Extraction

```
"You are an expert OCR model. Extract all text from this image in detail."
```

### Arabic Translation

```
"Extract all text and translate to Arabic..."
```

### Page Number Extraction

```
"Extract the page numbers in the under right or left page."
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/NewFeature`
3. Commit changes: `git commit -m 'Add NewFeature'`
4. Push to branch: `git push origin feature/NewFeature`
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see [LICENSE](LICENSE) file.

## 🙏 Acknowledgments

- [Qwen Team](https://github.com/QwenLM) for Qwen2.5-VL
- [VisRAG-Ret](https://huggingface.co/openbmb/VisRAG-Ret) by BMBM
- [HuggingFace](https://huggingface.co/) for model hosting

## 📧 Contact

For issues and suggestions, please open an issue in the repository.

---

⭐ Star the repository if you found it useful!
