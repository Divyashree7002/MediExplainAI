import io
import os
import re
import logging
from pathlib import Path
from typing import Tuple, List, Dict, Any, Optional

import fitz  # PyMuPDF
from PIL import Image
import numpy as np
import cv2

# Import cross-platform Tesseract configuration
from services.tesseract_config import configure_tesseract, find_tesseract_binary
from services.image_preprocessor import correct_rotation_and_skew, enhance_contrast_and_sharpness, adaptive_binarize
from services.medical_corrector import correct_medical_terminology

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------------------
# Safe EasyOCR loader (Prevents PyTorch c10.dll WinError 1114 from crashing app)
# ------------------------------------------------------------------------------
_EASYOCR_PROBED = False
_EASYOCR_READER = None
_EASYOCR_AVAILABLE = False
_EASYOCR_ERROR: Optional[str] = None


def get_easyocr_reader():
    """
    Safely probes and caches EasyOCR reader.
    Catches OSError (e.g. PyTorch WinError 1114 c10.dll initialization failure)
    and ImportError so that a broken PyTorch installation never crashes the OCR pipeline.
    """
    global _EASYOCR_PROBED, _EASYOCR_READER, _EASYOCR_AVAILABLE, _EASYOCR_ERROR
    if _EASYOCR_PROBED:
        return _EASYOCR_READER if _EASYOCR_AVAILABLE else None

    _EASYOCR_PROBED = True
    try:
        # Check if torch DLLs initialize cleanly before attempting reader
        import torch  # noqa: F401
        import easyocr
        _EASYOCR_READER = easyocr.Reader(["en"], gpu=False)
        _EASYOCR_AVAILABLE = True
        logger.info("EasyOCR loaded successfully as fallback OCR engine.")
    except (ImportError, OSError, Exception) as e:
        _EASYOCR_AVAILABLE = False
        _EASYOCR_ERROR = str(e)
        logger.warning("EasyOCR is unavailable on this environment: %s. Using enhanced multi-stage Tesseract engine.", e)

    return _EASYOCR_READER if _EASYOCR_AVAILABLE else None


# ------------------------------------------------------------------------------
# Multi-Strategy Preprocessing for Medical Documents
# ------------------------------------------------------------------------------
CLINICAL_KEYWORDS = [
    "hemoglobin", "glucose", "cholesterol", "creatinine", "urea", "bilirubin",
    "sgot", "sgpt", "alt", "ast", "platelet", "wbc", "rbc", "hematocrit",
    "reference", "normal", "range", "mg/dl", "g/dl", "mmol/l", "u/l",
    "test", "patient", "specimen", "investigation", "result", "doctor",
    "clinic", "hospital", "laboratory", "prescription", "capsule", "tablet"
]


def _prepare_image_candidates(pil_image: Image.Image) -> List[Tuple[str, np.ndarray]]:
    """
    Produces multiple preprocessed image candidates to maximize OCR recognition:
    1. CLAHE Contrast-Enhanced (sharpened faint ballpoint & print)
    2. Adaptive Gaussian Binarized (high-contrast black-on-white)
    3. Normalized Grayscale (standard Leptonica input)
    4. Inverted Binarization (for dark banners or reverse text)
    """
    # Convert PIL to BGR array
    arr = np.array(pil_image.convert("RGB"))
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

    # 1. Correct deskew
    deskewed, _ = correct_rotation_and_skew(bgr)

    # 2. DPI / dimension normalization
    h, w = deskewed.shape[:2]
    max_dim = max(h, w)
    min_dim = min(h, w)

    # Scale to optimal OCR reading window (width 1400 - 2200px)
    if w < 1200:
        scale = min(2.5, 1600.0 / w)
        deskewed = cv2.resize(deskewed, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    elif max_dim > 2600:
        scale = 2400.0 / max_dim
        deskewed = cv2.resize(deskewed, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(deskewed, cv2.COLOR_BGR2GRAY)

    candidates = []

    # Candidate A: CLAHE enhanced with unsharp masking (Best overall for lab reports & stamps)
    enhanced = enhance_contrast_and_sharpness(gray)
    candidates.append(("CLAHE_Enhanced", enhanced))

    # Candidate B: Clean normalized grayscale
    norm_gray = cv2.normalize(gray, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
    candidates.append(("Normalized_Gray", norm_gray))

    # Candidate C: Adaptive Gaussian binarization (handles uneven lighting & faint copies)
    binary = adaptive_binarize(enhanced)
    candidates.append(("Adaptive_Binary", binary))

    # Candidate D: Otsu thresholding
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    candidates.append(("Otsu_Binary", otsu))

    return candidates


def _score_extracted_text(text: str) -> float:
    """
    Evaluates quality of extracted OCR text based on character count,
    alphanumeric word density, line structure, and recognized clinical keywords.
    Prioritizes coherent words and clinical terms over random punctuation/line noise.
    """
    if not text:
        return 0.0

    clean_text = text.strip()
    if len(clean_text) < 5:
        return 0.0

    # Extract alphanumeric words with length >= 2
    words = [w for w in re.findall(r"[A-Za-z0-9]+", clean_text) if len(w) >= 2]
    if not words:
        return 0.0

    total_word_chars = sum(len(w) for w in words)
    alnum_ratio = total_word_chars / max(1.0, float(len(clean_text)))

    # Words of length >= 3
    meaningful_words = [w for w in words if len(w) >= 3]

    # Clinical keywords
    text_lower = clean_text.lower()
    keyword_hits = sum(1 for kw in CLINICAL_KEYWORDS if kw in text_lower)

    # Numeric lab/dosage tokens (e.g. 14.2, 500, 120, 5.5)
    numeric_tokens = len(re.findall(r"\b\d+(?:\.\d+)?\b", clean_text))

    score = (
        (len(meaningful_words) * 12.0) +
        (total_word_chars * 0.6) +
        (alnum_ratio * 120.0) +
        (keyword_hits * 100.0) +
        (numeric_tokens * 18.0)
    )
    return score


def _ocr_image(pil_image: Image.Image) -> Tuple[str, str]:
    """
    Executes multi-pass Tesseract OCR with adaptive image preprocessing
    and graceful fallback. Never crashes on PyTorch DLL errors.
    """
    configure_tesseract()
    candidates = _prepare_image_candidates(pil_image)

    best_text = ""
    best_score = -1.0
    best_method = "Tesseract OCR"
    tess_errors = []

    # 1. Primary Engine: Multi-candidate Tesseract OCR
    try:
        import pytesseract

        current_cmd = getattr(pytesseract.pytesseract, "tesseract_cmd", "")
        if not current_cmd or current_cmd == "tesseract":
            found_bin = find_tesseract_binary()
            if found_bin:
                pytesseract.pytesseract.tesseract_cmd = found_bin

        # Test primary modes first: PSM 6 (tables/blocks) & PSM 3 (auto page segmentation)
        primary_modes = ["--psm 6", "--psm 3"]

        for cand_name, cand_img in candidates:
            for psm in primary_modes:
                try:
                    raw_txt = pytesseract.image_to_string(cand_img, config=psm)
                    if raw_txt:
                        sc = _score_extracted_text(raw_txt)
                        if sc > best_score:
                            best_score = sc
                            best_text = raw_txt.strip()
                            best_method = "Tesseract OCR"

                        # Early exit if we have a very strong clinical match
                        if sc > 300.0:
                            break
                except Exception as ex_mode:
                    tess_errors.append(str(ex_mode))

            if best_score > 300.0:
                break

        # Fallback to sparse text mode (PSM 11) only if primary modes yielded minimal text
        if best_score < 60.0 and candidates:
            try:
                cand_name, cand_img = candidates[0]
                raw_txt = pytesseract.image_to_string(cand_img, config="--psm 11")
                if raw_txt:
                    sc = _score_extracted_text(raw_txt)
                    if sc > best_score:
                        best_score = sc
                        best_text = raw_txt.strip()
                        best_method = "Tesseract OCR"
            except Exception as ex_mode:
                tess_errors.append(str(ex_mode))

    except Exception as e_tess:
        tess_errors.append(str(e_tess))

    # 2. Secondary Engine: Safe EasyOCR Fallback (if Tesseract yield was low)
    if len(best_text) < 25:
        reader = get_easyocr_reader()
        if reader is not None:
            try:
                # Use the primary CLAHE candidate for EasyOCR
                primary_img = candidates[0][1] if candidates else np.array(pil_image)
                parts = reader.readtext(primary_img, detail=0, paragraph=True)
                if parts:
                    easy_txt = "\n".join(parts).strip()
                    easy_score = _score_extracted_text(easy_txt)
                    if easy_score > best_score:
                        best_text = easy_txt
                        best_method = "EasyOCR (Deep Learning Fallback)"
            except Exception as e_easy:
                logger.warning("EasyOCR extraction attempt failed: %s", e_easy)

    # 3. Post-processing: Correct common medical OCR terminology misreadings
    if best_text:
        try:
            correction_res = correct_medical_terminology(best_text)
            if correction_res and "corrected_text" in correction_res:
                best_text = correction_res["corrected_text"]
        except Exception:
            pass
        return best_text, best_method

    # 4. Graceful handling when no legible text could be recognized
    # Return empty string with descriptive status instead of an unhandled fatal exception
    return "", "Local OCR (0 characters extracted - Document may be handwritten or low contrast)"


def extract_report(data: bytes, filename: str) -> Tuple[str, str]:
    """
    Extracts text from PDF (embedded digital text layer first, per-page OCR fallback)
    or directly from raster image formats (PNG, JPG, JPEG, WEBP, TIFF).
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
                methods.append(f"PDF Page {page_idx + 1} (Digital Layer)")
            else:
                # Scanned PDF page -> rasterize at high 2.5x matrix for sharp OCR
                pix = page.get_pixmap(matrix=fitz.Matrix(2.5, 2.5), alpha=False)
                img = Image.open(io.BytesIO(pix.tobytes("png")))
                t, m = _ocr_image(img)
                if t:
                    texts.append(t)
                methods.append(f"PDF Page {page_idx + 1} ({m})")
    else:
        # Image file (PNG, JPG, JPEG, WEBP, TIFF)
        img = Image.open(io.BytesIO(data))
        t, m = _ocr_image(img)
        if t:
            texts.append(t)
        methods.append(m)

    full_text = "\n\n".join(texts).strip()
    distinct_methods = ", ".join(sorted(set(methods))) if methods else "None"
    return full_text, distinct_methods
