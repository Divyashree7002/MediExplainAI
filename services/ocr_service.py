import io
import os
from pathlib import Path
import fitz
from PIL import Image
import numpy as np
import cv2

# Import cross-platform Tesseract configuration
from services.tesseract_config import configure_tesseract, find_tesseract_binary

def _preprocess_for_ocr(pil_image: Image.Image) -> np.ndarray:
    """Preprocesses image with grayscale, upscale, and gentle bilateral/Gaussian filtering for cleaner OCR."""
    arr = cv2.cvtColor(np.array(pil_image.convert("RGB")), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    
    # Upscale 1.5x for higher character definition
    gray = cv2.resize(gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
    
    # Mild Gaussian blur to reduce high-frequency print noise
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    return gray

def _ocr_image(pil_image: Image.Image):
    """
    Executes OCR with multi-mode Tesseract and fallback to EasyOCR.
    Attempts PSM 6 (uniform block of text / tabular columns) first;
    if text yield is minimal, falls back to PSM 3 (fully automatic page segmentation).
    """
    is_configured, status_msg = configure_tesseract()
    preprocessed = _preprocess_for_ocr(pil_image)

    # 1. Primary Engine: Tesseract OCR
    tess_errors = []
    try:
        import pytesseract
        
        # Ensure tesseract_cmd is set if not already pointing to a valid binary
        current_cmd = getattr(pytesseract.pytesseract, 'tesseract_cmd', '')
        if not current_cmd or current_cmd == 'tesseract':
            found_bin = find_tesseract_binary()
            if found_bin:
                pytesseract.pytesseract.tesseract_cmd = found_bin

        # Mode A: PSM 6 (Uniform text block / table)
        text_psm6 = pytesseract.image_to_string(preprocessed, config="--psm 6")
        if text_psm6 and len(text_psm6.strip()) > 15:
            return text_psm6.strip(), "Tesseract OCR (PSM 6)"

        # Mode B: Fallback to PSM 3 (Fully automatic page segmentation)
        text_psm3 = pytesseract.image_to_string(preprocessed, config="--psm 3")
        if text_psm3 and len(text_psm3.strip()) > 15:
            return text_psm3.strip(), "Tesseract OCR (PSM 3)"

        # If any non-empty text was found between the two
        combined = text_psm6.strip() or text_psm3.strip()
        if combined:
            return combined, "Tesseract OCR"
            
    except Exception as e_tess:
        tess_errors.append(str(e_tess))

    # 2. Secondary Engine: EasyOCR fallback
    easy_errors = []
    try:
        import easyocr
        reader = easyocr.Reader(["en"], gpu=False)
        parts = reader.readtext(preprocessed, detail=0, paragraph=True)
        if parts:
            joined = "\n".join(parts).strip()
            if joined:
                return joined, "EasyOCR (Fallback)"
    except Exception as e_easy:
        easy_errors.append(str(e_easy))

    # Detailed cross-platform failure explanation
    err_summary = []
    if tess_errors:
        err_summary.append(f"Tesseract: {'; '.join(tess_errors)}")
    else:
        err_summary.append(f"Tesseract status: {status_msg}")
    if easy_errors:
        err_summary.append(f"EasyOCR: {'; '.join(easy_errors)}")

    raise RuntimeError(
        f"OCR Processing Error: Neither Tesseract OCR nor EasyOCR could extract legible text. Details: {' | '.join(err_summary)}"
    )

def extract_report(data: bytes, filename: str):
    """
    Extracts text from PDF (embedded text first, fallback to per-page OCR)
    or directly from raster image formats (PNG, JPG, JPEG, WEBP).
    Returns (extracted_text, method_used).
    """
    ext = Path(filename).suffix.lower()
    texts = []
    methods = []

    if ext == ".pdf":
        doc = fitz.open(stream=data, filetype="pdf")
        for page_idx in range(len(doc)):
            page = doc[page_idx]
            text = page.get_text("text").strip()
            if len(text) > 40:
                texts.append(text)
                methods.append("PDF text layer")
            else:
                # Scanned PDF page -> rasterize and run OCR
                pix = page.get_pixmap(matrix=fitz.Matrix(2.0, 2.0), alpha=False)
                img = Image.open(io.BytesIO(pix.tobytes("png")))
                t, m = _ocr_image(img)
                texts.append(t)
                methods.append(m)
    else:
        # Image file (PNG, JPG, JPEG, WEBP)
        img = Image.open(io.BytesIO(data))
        t, m = _ocr_image(img)
        texts.append(t)
        methods.append(m)

    full_text = "\n\n".join(texts).strip()
    distinct_methods = ", ".join(sorted(set(methods)))
    return full_text, distinct_methods
