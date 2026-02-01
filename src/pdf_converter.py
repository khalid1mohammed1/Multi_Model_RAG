"""
PDF Converter Module

This module provides utilities for converting PDF documents
to images for processing with vision-language models.
"""

import os
from typing import List, Optional
from pathlib import Path

try:
    from pdf2image import convert_from_path
    PDF2IMAGE_AVAILABLE = True
except ImportError:
    PDF2IMAGE_AVAILABLE = False

try:
    import fitz
    FITZ_AVAILABLE = True
except ImportError:
    FITZ_AVAILABLE = False


def convert_pdf_to_images(
    pdf_path: str,
    output_folder: str,
    dpi: int = 300,
    use_poppler: bool = True
) -> List[str]:
    """
    Convert PDF pages to images.
    
    Args:
        pdf_path: Path to the input PDF file
        output_folder: Directory to save output images
        dpi: Resolution for rendering (higher = better quality, larger files)
        use_poppler: Whether to use poppler (pdf2image) or PyMuPDF
        
    Returns:
        List of paths to generated image files
        
    Raises:
        FileNotFoundError: If PDF file doesn't exist
        ImportError: If required packages aren't installed
        RuntimeError: If conversion fails
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    
    # Create output directory
    os.makedirs(output_folder, exist_ok=True)
    
    output_files = []
    
    if use_poppler and PDF2IMAGE_AVAILABLE:
        # Use pdf2image with poppler
        try:
            images = convert_from_path(pdf_path, dpi=dpi)
            
            for i, image in enumerate(images):
                output_path = os.path.join(output_folder, f"page_{i+1}.jpg")
                image.save(output_path, "JPEG")
                output_files.append(output_path)
                print(f"Converted page {i+1} to {output_path}")
                
        except Exception as e:
            if "poppler" in str(e).lower():
                print("Poppler not found, falling back to PyMuPDF...")
                use_poppler = False
            else:
                raise RuntimeError(f"Error converting PDF: {e}")
    
    # Fallback to PyMuPDF
    if not use_poppler or not PDF2IMAGE_AVAILABLE:
        if not FITZ_AVAILABLE:
            raise ImportError(
                "Please install pdf2image or PyMuPDF: "
                "pip install pdf2image pymupdf"
            )
        
        try:
            doc = fitz.open(pdf_path)
            
            for i in range(len(doc)):
                page = doc.load_page(i)
                pix = page.get_pixmap(matrix=fitz.Matrix(dpi/72, dpi/72))
                output_path = os.path.join(output_folder, f"page_{i+1}.jpg")
                pix.save(output_path)
                output_files.append(output_path)
                print(f"Converted page {i+1} to {output_path}")
            
            doc.close()
            
        except Exception as e:
            raise RuntimeError(f"Error converting PDF with PyMuPDF: {e}")
    
    print(f"\nSuccessfully converted {len(output_files)} pages")
    return output_files


def convert_single_page(
    pdf_path: str,
    page_number: int,
    output_path: str,
    dpi: int = 300
) -> str:
    """
    Convert a single PDF page to an image.
    
    Args:
        pdf_path: Path to the PDF file
        page_number: Page number (0-indexed)
        output_path: Path for output image
        dpi: Resolution for rendering
        
    Returns:
        Path to the generated image
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    
    if not PDF2IMAGE_AVAILABLE:
        raise ImportError("pdf2image is required. Install: pip install pdf2image")
    
    images = convert_from_path(pdf_path, dpi=dpi, first_page=page_number+1, last_page=page_number+1)
    
    if images:
        images[0].save(output_path)
        return output_path
    else:
        raise RuntimeError(f"Failed to convert page {page_number}")


def get_page_count(pdf_path: str) -> int:
    """
    Get the number of pages in a PDF file.
    
    Args:
        pdf_path: Path to the PDF file
        
    Returns:
        Number of pages in the PDF
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    
    if FITZ_AVAILABLE:
        doc = fitz.open(pdf_path)
        count = len(doc)
        doc.close()
        return count
    elif PDF2IMAGE_AVAILABLE:
        # Quick check by loading first page
        images = convert_from_path(pdf_path, dpi=100, first_page=1, last_page=1)
        return len(images) if images else 0
    else:
        raise ImportError("Install PyMuPDF or pdf2image to count pages")


def batch_convert_pdfs(
    pdf_files: List[str],
    output_base_dir: str,
    dpi: int = 300
) -> dict:
    """
    Convert multiple PDFs to images.
    
    Args:
        pdf_files: List of PDF file paths
        output_base_dir: Base directory for output
        dpi: Resolution for rendering
        
    Returns:
        Dictionary mapping PDF paths to output image lists
    """
    results = {}
    
    for pdf_path in pdf_files:
        pdf_name = os.path.splitext(os.path.basename(pdf_path))[0]
        output_folder = os.path.join(output_base_dir, pdf_name)
        
        try:
            images = convert_pdf_to_images(pdf_path, output_folder, dpi=dpi)
            results[pdf_path] = images
        except Exception as e:
            print(f"Error converting {pdf_path}: {e}")
            results[pdf_path] = []
    
    return results


def main():
    """Example usage of PDF converter."""
    from pathlib import Path
    
    # Get project directories
    project_root = Path(__file__).parent.parent
    pdf_file = project_root / "data" / "moodys-rating-report.pdf"
    output_dir = project_root / "data" / "moodys-rating-report"
    
    if pdf_file.exists():
        print(f"Converting {pdf_file}...")
        
        page_count = get_page_count(str(pdf_file))
        print(f"PDF has {page_count} pages")
        
        images = convert_pdf_to_images(str(pdf_file), str(output_dir), dpi=400)
        print(f"\nGenerated {len(images)} images")
        
    else:
        print(f"PDF file not found: {pdf_file}")


if __name__ == "__main__":
    main()
