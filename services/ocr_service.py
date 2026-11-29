import io
import os
from pathlib import Path
import fitz
from PIL import Image
import numpy as np
import cv2

# Import and ensure Tesseract binary configuration
from services.tesseract_config import configure_tesseract, DEFAULT_WINDOWS_PATH

def _ocr_image(pil_image):
    # Ensure Tesseract executable path is configured before any OCR operation
    configure_tesseract()

    arr = cv2.cvtColor(np.array(pil_image.convert("RGB")), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    # 1. Primary Engine: Tesseract OCR
    try:
        import pytesseract
        # Explicit fallback guarantee
        if not hasattr(pytesseract.pytesseract, 'tesseract_cmd') or pytesseract.pytesseract.tesseract_cmd == 'tesseract':
            if os.path.exists(DEFAULT_WINDOWS_PATH):
                pytesseract.pytesseract.tesseract_cmd = DEFAULT_WINDOWS_PATH

        text = pytesseract.image_to_string(gray, config="--psm 6")
        if text.strip():
            return text, "Tesseract OCR"
    except Exception as e_tess:
        # If tesseract has an error, continue to EasyOCR fallback
        pass

    # 2. Secondary Engine: EasyOCR fallback
    try:
        import easyocr
        reader = easyocr.Reader(["en"], gpu=False)
        parts = reader.readtext(gray, detail=0, paragraph=True)
        if parts:
            return "\n".join(parts), "EasyOCR"
    except Exception as e_easy:
        pass

    raise RuntimeError(
        "OCR Error: Neither Tesseract OCR nor EasyOCR could process the image. "
        "Please ensure Tesseract is installed at 'C:\\Program Files\\Tesseract-OCR\\tesseract.exe'."
    )

def extract_report(data: bytes, filename: str):
    ext = Path(filename).suffix.lower()
    texts = []
    methods = []

    if ext == ".pdf":
        doc = fitz.open(stream=data, filetype="pdf")
        for page in doc:
            text = page.get_text("text").strip()
            if len(text) > 30:
                texts.append(text)
                methods.append("PDF text extraction")
            else:
                # Scanned PDF page -> run OCR
                pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
                img = Image.open(io.BytesIO(pix.tobytes("png")))
                t, m = _ocr_image(img)
                texts.append(t)
                methods.append(m)
    else:
        # Image file (PNG, JPG, JPEG)
        img = Image.open(io.BytesIO(data))
        t, m = _ocr_image(img)
        texts.append(t)
        methods.append(m)

    return "\n\n".join(texts), ", ".join(sorted(set(methods)))
