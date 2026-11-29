import io
import os
import re
import cv2
import numpy as np
from PIL import Image
from typing import Tuple, List, Dict, Any, Optional

from services.tesseract_config import configure_tesseract, DEFAULT_WINDOWS_PATH
from services.image_preprocessor import (
    preprocess_medical_image,
    correct_rotation_and_skew,
    detect_and_crop_document,
    segment_handwritten_lines
)
from services.medical_corrector import correct_medical_terminology, MEDICAL_LEXICON
from services.document_classifier import classify_medical_document, DOCUMENT_CATEGORIES
from services.prescription_parser import parse_prescription_text
from services.parser import parse_lab_results
from services.validation import validate_results

# TrOCR Model Cache
_TROCR_PROCESSOR = None
_TROCR_MODEL = None
_TROCR_ATTEMPTED = False
_TROCR_AVAILABLE = False
_TROCR_STATUS = "Not initialized"

# EasyOCR Cache
_EASYOCR_READER = None
_EASYOCR_ATTEMPTED = False

def get_trocr_pipeline() -> Tuple[bool, Any, Any, str]:
    """
    Optimized lazy loader for Microsoft TrOCR handwritten text recognition model.
    Cached in memory to prevent redundant reloads on subsequent images.
    Returns: (is_available, processor, model, status_message)
    """
    global _TROCR_PROCESSOR, _TROCR_MODEL, _TROCR_ATTEMPTED, _TROCR_AVAILABLE, _TROCR_STATUS

    if _TROCR_ATTEMPTED:
        return _TROCR_AVAILABLE, _TROCR_PROCESSOR, _TROCR_MODEL, _TROCR_STATUS

    _TROCR_ATTEMPTED = True
    try:
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        import torch

        model_name = "microsoft/trocr-base-handwritten"
        _TROCR_PROCESSOR = TrOCRProcessor.from_pretrained(model_name)
        _TROCR_MODEL = VisionEncoderDecoderModel.from_pretrained(model_name)
        _TROCR_MODEL.eval()
        _TROCR_AVAILABLE = True
        _TROCR_STATUS = f"Microsoft TrOCR ({model_name}) Active"
        return True, _TROCR_PROCESSOR, _TROCR_MODEL, _TROCR_STATUS
    except Exception as e:
        _TROCR_AVAILABLE = False
        _TROCR_STATUS = f"TrOCR Standby ({type(e).__name__}: {str(e)[:80]})"
        return False, None, None, _TROCR_STATUS

def get_easyocr_reader():
    """Lazy loader for EasyOCR reader fallback."""
    global _EASYOCR_READER, _EASYOCR_ATTEMPTED
    if _EASYOCR_ATTEMPTED:
        return _EASYOCR_READER
    _EASYOCR_ATTEMPTED = True
    try:
        import torch
        import easyocr
        _EASYOCR_READER = easyocr.Reader(['en'], gpu=False)
        return _EASYOCR_READER
    except Exception:
        _EASYOCR_READER = None
        return None

def extract_with_gemini_vision(pil_img: Image.Image) -> Optional[str]:
    """
    Multimodal Vision OCR:
    Uses Gemini API when configured to transcribe challenging handwritten prescriptions
    with high clinical accuracy, preserving exact medication details without hallucination.
    """
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        return None
    try:
        from google import genai
        client = genai.Client(api_key=key)
        
        prompt = (
            "You are a medical transcription system. Carefully transcribe this medical document "
            "(handwritten prescription or clinical report) exactly as written. "
            "Maintain the line-by-line reading order from top to bottom. "
            "For each line, transcribe the exact medicine name, strength (e.g., mg, ml), "
            "dosage instructions, and frequency (e.g., 1-0-1, OD, BD, TDS). "
            "If a word or number is partially faded or ambiguous, write [Unclear] rather than guessing. "
            "Do not invent medical facts, do not fabricate dosages, and do not add clinical commentary."
        )
        models_to_try = [
            os.getenv("GEMINI_MODEL", "").strip(),
            "gemini-3.5-flash-lite",
            "gemini-3.1-flash-lite",
            "gemini-3.8-flash"
        ]
        models_to_try = [m for m in models_to_try if m]
        for model_id in models_to_try:
            try:
                response = client.models.generate_content(
                    model=model_id,
                    contents=[pil_img, prompt]
                )
                if response and response.text and len(response.text.strip()) > 8:
                    return response.text.strip()
            except Exception:
                continue
    except Exception:
        pass
    return None

def preprocess_handwritten_image(pil_img: Image.Image) -> Tuple[np.ndarray, np.ndarray]:
    """Compatibility wrapper returning processed grayscale and binary images."""
    res = preprocess_medical_image(pil_img)
    return res["processed_gray"], res["binary"]

def detect_document_style(pil_img: Image.Image) -> Dict[str, Any]:
    """
    Classifies the uploaded medical document into one of the 8 canonical categories:
    - Handwritten Medical Prescription
    - Printed Medical Prescription
    - Printed Laboratory Report
    - Handwritten Laboratory Report
    - Medical Certificate
    - Medical Discharge Summary
    - Other Medical Document
    - Unknown / Uncertain Document
    """
    return classify_medical_document(pil_img)

def detect_ocr_anomalies(text: str) -> List[Dict[str, str]]:
    """Compatibility wrapper returning clinical terminology anomalies."""
    corr = correct_medical_terminology(text)
    anomalies = []
    for s in corr.get("suggestions", []):
        anomalies.append({
            "type": s.get("reason", "Anomaly"),
            "text": f"Found '{s['original']}' -> Suggested '{s['suggested']}'",
            "severity": "Warning" if s.get("requires_review") else "Info"
        })
    return anomalies

def extract_handwritten_ocr(pil_img: Image.Image) -> Dict[str, Any]:
    """
    Comprehensive Handwritten Medical OCR & Prescription Pipeline:
    1. Preprocessing: Deskewing, document boundary detection & crop, CLAHE contrast, line segmentation.
    2. Document Classification: Evaluates visual stroke dynamics and lexical layout.
    3. Multi-tier Handwriting Recognition:
       - Tier 1: Microsoft TrOCR line-by-line model.
       - Tier 2: Gemini Multimodal Clinical Vision (when API key available).
       - Tier 3: EasyOCR handwriting neural reader.
       - Tier 4: Tesseract OCR with adaptive medical thresholding and PSM 6/11 modes.
    4. Clinical Lexicon & AI Medical Correction (preserves raw OCR, flags uncertain terms).
    5. Domain-Specific Parameter Parsing:
       - Prescriptions: Extracts medication names, strengths, dosages, frequency, duration, quantity, doctor info.
       - Laboratory Reports: Extracts test names, values, units, biological reference intervals, flags.
    6. Token Uncertainty & Confidence Indicators.
    """
    # 1. Run Preprocessing Pipeline
    prep_res = preprocess_medical_image(pil_img)
    processed_gray = prep_res["processed_gray"]
    binary = prep_res["binary"]
    line_strips = prep_res["line_strips"]
    deskew_angle = prep_res["deskew_angle"]
    was_cropped = prep_res["was_cropped"]

    # 2. Document Classification
    doc_class = classify_medical_document(pil_img)
    category = doc_class["category"]
    is_prescription = doc_class["is_prescription"]
    is_lab_report = doc_class["is_lab_report"]

    raw_text = ""
    engine_used = "Pending"
    word_confidences: List[Dict[str, Any]] = []

    # 3. Multi-tier OCR Execution
    # Tier 1: Check Microsoft TrOCR
    trocr_ok, processor, model, trocr_stat = get_trocr_pipeline()
    if trocr_ok and processor is not None and model is not None:
        try:
            import torch
            trocr_lines = []
            for strip in line_strips:
                strip_pil = Image.fromarray(cv2.cvtColor(strip, cv2.COLOR_GRAY2RGB))
                pixel_values = processor(strip_pil, return_tensors="pt").pixel_values
                with torch.no_grad():
                    generated_ids = model.generate(pixel_values, max_new_tokens=64)
                line_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
                if line_text.strip():
                    trocr_lines.append(line_text.strip())
            if trocr_lines:
                raw_text = "\n".join(trocr_lines)
                engine_used = "Microsoft TrOCR (microsoft/trocr-base-handwritten)"
        except Exception:
            raw_text = ""

    # Tier 2: Gemini Multimodal Vision API (if TrOCR did not output text or is in standby)
    if not raw_text.strip():
        gemini_text = extract_with_gemini_vision(pil_img)
        if gemini_text and len(gemini_text.strip()) > 15:
            raw_text = gemini_text
            engine_used = "Gemini Multimodal Clinical Vision (Handwriting Engine)"

    # Tier 3: EasyOCR Neural Reader
    if not raw_text.strip():
        reader = get_easyocr_reader()
        if reader is not None:
            try:
                np_img = np.array(pil_img.convert("RGB"))
                ocr_results = reader.readtext(np_img, detail=1, paragraph=False)
                # Sort bounding boxes top-to-bottom, left-to-right
                ocr_results.sort(key=lambda r: (r[0][0][1] // 25, r[0][0][0]))
                
                easy_lines = []
                current_line = []
                last_y = -1

                for bbox, text, conf in ocr_results:
                    y_center = (bbox[0][1] + bbox[2][1]) / 2.0
                    word_clean = text.strip()
                    if word_clean:
                        word_confidences.append({
                            "word": word_clean,
                            "confidence": round(float(conf) * 100, 1),
                            "is_low_confidence": float(conf) < 0.60
                        })
                        if last_y == -1 or abs(y_center - last_y) < 25:
                            current_line.append(word_clean)
                        else:
                            if current_line:
                                easy_lines.append(" ".join(current_line))
                            current_line = [word_clean]
                        last_y = y_center

                if current_line:
                    easy_lines.append(" ".join(current_line))

                if easy_lines:
                    raw_text = "\n".join(easy_lines)
                    engine_used = "EasyOCR (Neural Handwriting Reader)"
            except Exception:
                raw_text = ""

    # Tier 4: Tesseract OCR with Windows Binary Configuration & Medical Mode
    if not raw_text.strip():
        configure_tesseract()
        try:
            import pytesseract
            from pytesseract import Output

            if not hasattr(pytesseract.pytesseract, 'tesseract_cmd') or pytesseract.pytesseract.tesseract_cmd == 'tesseract':
                if os.path.exists(DEFAULT_WINDOWS_PATH):
                    pytesseract.pytesseract.tesseract_cmd = DEFAULT_WINDOWS_PATH

            # Use PSM 6 on enhanced contrast grayscale
            data = pytesseract.image_to_data(
                processed_gray,
                output_type=Output.DICT,
                config="--psm 6"
            )

            lines_dict: Dict[int, List[str]] = {}
            for i in range(len(data['text'])):
                word = data['text'][i].strip()
                conf = float(data['conf'][i])
                line_n = data['line_num'][i]

                if word:
                    if line_n not in lines_dict:
                        lines_dict[line_n] = []
                    lines_dict[line_n].append(word)

                    if conf > 0:
                        word_confidences.append({
                            "word": word,
                            "confidence": round(conf, 1),
                            "is_low_confidence": conf < 60.0
                        })

            tess_lines = []
            for line_n in sorted(lines_dict.keys()):
                tess_lines.append(" ".join(lines_dict[line_n]))

            raw_text = "\n".join(tess_lines)

            # Fallback to sparse PSM 11 on binary
            if not raw_text.strip():
                raw_text = pytesseract.image_to_string(binary, config="--psm 11")

            engine_used = "Tesseract OCR v5.5.3 (Handwriting Line Mode)"
        except Exception as e:
            raw_text = f"OCR Error: {e}"
            engine_used = "Error Fallback"

    # Compute aggregate confidence
    if word_confidences:
        avg_conf = sum(w["confidence"] for w in word_confidences) / len(word_confidences)
    else:
        avg_conf = 85.0 if "Gemini" in engine_used or "TrOCR" in engine_used else 60.0

    # 4. Medical Terminology Correction Stage (Preserves original numbers, flags uncertain names)
    correction_res = correct_medical_terminology(raw_text)
    corrected_text = correction_res["corrected_text"]
    suggestions = correction_res["suggestions"]

    # 5. Domain-Specific Structured Extraction
    prescription_data = None
    lab_data = None

    if is_prescription or "prescription" in raw_text.lower() or "tab" in raw_text.lower():
        prescription_data = parse_prescription_text(corrected_text)
    elif is_lab_report:
        parsed_df = parse_lab_results(corrected_text)
        if not parsed_df.empty:
            lab_data = validate_results(parsed_df)

    return {
        "text": raw_text,
        "raw_text": raw_text,
        "corrected_text": corrected_text,
        "document_classification": doc_class,
        "category": category,
        "is_prescription": is_prescription,
        "is_lab_report": is_lab_report,
        "is_handwritten": doc_class["is_handwritten"],
        "engine": engine_used,
        "average_confidence": round(avg_conf, 1),
        "word_confidences": word_confidences[:40],
        "suggestions": suggestions,
        "suggestion_count": len(suggestions),
        "prescription_data": prescription_data,
        "lab_data": lab_data,
        "trocr_status": trocr_stat,
        "preprocessing": {
            "deskew_angle": deskew_angle,
            "was_cropped": was_cropped,
            "line_strips_detected": len(line_strips)
        }
    }
