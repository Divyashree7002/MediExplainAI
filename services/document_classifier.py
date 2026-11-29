import re
import cv2
import numpy as np
from PIL import Image
from typing import Dict, Any, Optional, Tuple, List

# Standardized Medical Document Taxonomy
DOCUMENT_CATEGORIES = [
    "Handwritten Medical Prescription",
    "Printed Medical Prescription",
    "Printed Laboratory Report",
    "Handwritten Laboratory Report",
    "Medical Certificate",
    "Medical Discharge Summary",
    "Other Medical Document",
    "Unknown / Uncertain Document"
]

# Lexical signature patterns for document classification
PRESCRIPTION_KEYWORDS = {
    "strong": [
        r"\brx\b", r"\br_{x}\b", r"\bprescri(?:be|ption)\b", r"\btablet\b", r"\btab\b", r"\bcapsule\b",
        r"\bcap\b", r"\bsyrup\b", r"\bsyr\b", r"\binjection\b", r"\binj\b", r"\bointment\b",
        r"\bdosage\b", r"\bdisp\b", r"\bsig\b", r"\bod\b", r"\bbd\b", r"\btds\b", r"\btid\b",
        r"\bbid\b", r"\bqid\b", r"\bsos\b", r"\bhs\b", r"\bpo\b", r"\bprn\b", r"\b1-0-1\b",
        r"\b1-0-0\b", r"\b0-0-1\b", r"\b1-1-1\b", r"\bafter food\b", r"\bbefore food\b",
        r"\bpost prandial\b", r"\bduration\b", r"\bdays\b", r"\bweeks\b", r"\bmg\b", r"\bml\b"
    ],
    "context": [
        r"\bdr\b", r"\bdoctor\b", r"\bclinic\b", r"\bhospital\b", r"\bmbbs\b", r"\bmd\b",
        r"\breg\s*no\b", r"\bpatient\b", r"\bage\b", r"\bsex\b", r"\bgender\b", r"\bdate\b"
    ]
}

LAB_REPORT_KEYWORDS = {
    "strong": [
        r"\breference (?:range|interval|values?)\b", r"\bbiological ref\b", r"\bnormal range\b",
        r"\bha?ematology\b", r"\bbiochemistry\b", r"\bpathology\b", r"\bmicrobiology\b",
        r"\blipid profile\b", r"\bcomplete blood count\b", r"\bcbc\b", r"\burine analysis\b",
        r"\bserology\b", r"\bspecimen\b", r"\btest name\b", r"\binvestigation\b", r"\bobserved value\b",
        r"\bunits?\b", r"\bflag\b", r"\bmg/dl\b", r"\bg/dl\b", r"\bmmol/l\b", r"\bu/l\b",
        r"\bcells/(?:cumm|mcl)\b", r"\bpg\b", r"\bfl\b", r"\b%\b"
    ],
    "context": [
        r"\blaboratory\b", r"\blab\b", r"\bdiagnostics\b", r"\bpathologist\b", r"\bcollected\b",
        r"\breported\b", r"\breferred by\b", r"\bsample id\b", r"\bbarcode\b"
    ]
}

CERTIFICATE_KEYWORDS = [
    r"\bmedical certificate\b", r"\bcertificate of fitness\b", r"\bfitness certificate\b",
    r"\bthis is to certify that\b", r"\bfit to resume\b", r"\bunfit for duty\b",
    r"\bsuffering from\b", r"\bunder my care\b", r"\bbed rest recommended\b",
    r"\babsence from duty\b", r"\bperiod of .* days\b"
]

DISCHARGE_SUMMARY_KEYWORDS = [
    r"\bdischarge summary\b", r"\bdate of admission\b", r"\bdate of discharge\b",
    r"\bchief complaints?\b", r"\bhospital course\b", r"\bdischarge condition\b",
    r"\bdischarge medications?\b", r"\bfinal diagnosis\b", r"\bprovisional diagnosis\b",
    r"\boperative procedure\b", r"\btreatment given\b", r"\bfollow[- ]up advice\b"
]

def analyze_visual_texture(pil_img: Image.Image) -> Dict[str, Any]:
    """
    Examines low-level morphological stroke properties, height distributions,
    and aspect ratios of connected components to accurately measure handwriting characteristics.
    """
    gray = np.array(pil_img.convert("L"))
    
    # Adaptive Otsu binarization
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # Filter very small noise and huge bounding boxes
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(thresh, connectivity=8)
    if num_labels <= 5:
        return {"handwriting_score": 0.1, "is_handwritten": False, "variance_score": 0.0, "stroke_irregularity": 0.0}

    # Bounding box dimensions
    widths = stats[1:, cv2.CC_STAT_WIDTH]
    heights = stats[1:, cv2.CC_STAT_HEIGHT]
    areas = stats[1:, cv2.CC_STAT_AREA]

    # Valid character/stroke components filter
    min_dim = 6
    max_h = gray.shape[0] * 0.35
    valid_mask = (heights >= min_dim) & (heights <= max_h) & (widths >= min_dim) & (areas >= 15)
    
    if np.sum(valid_mask) < 8:
        return {"handwriting_score": 0.2, "is_handwritten": False, "variance_score": 0.0, "stroke_irregularity": 0.0}

    v_heights = heights[valid_mask]
    v_widths = widths[valid_mask]
    v_areas = areas[valid_mask]

    # 1. Height variance (Coefficient of Variation)
    # Printed text has very tight uniform height clustering; handwritten has wide variation
    h_mean = float(np.mean(v_heights))
    h_std = float(np.std(v_heights))
    cv_height = h_std / (h_mean + 1e-5)

    # 2. Aspect ratio variance (width / height)
    aspect_ratios = v_widths / (v_heights + 1e-5)
    ar_std = float(np.std(aspect_ratios))

    # 3. Density / solidity metric (area / (w * h))
    boxes_area = v_widths * v_heights
    fill_ratio = v_areas / (boxes_area + 1e-5)
    fill_std = float(np.std(fill_ratio))

    # 4. Horizontal line alignment test (check baseline uniformity)
    y_coords = stats[1:, cv2.CC_STAT_TOP][valid_mask]
    y_diffs = np.diff(np.sort(y_coords))
    small_y_diffs = y_diffs[(y_diffs > 0) & (y_diffs < 20)]
    baseline_variance = float(np.std(small_y_diffs)) if len(small_y_diffs) > 5 else 0.0

    # Composite handwriting score normalized [0.0, 1.0]
    # In printed documents: cv_height < 0.45, ar_std < 0.65
    # In handwritten prescriptions: cv_height > 0.55, ar_std > 0.70, fill_std > 0.15
    hw_score = 0.0
    if cv_height > 0.50:
        hw_score += 0.45 * min(1.0, (cv_height - 0.50) / 0.40)
    if ar_std > 0.60:
        hw_score += 0.35 * min(1.0, (ar_std - 0.60) / 0.50)
    if fill_std > 0.14:
        hw_score += 0.20 * min(1.0, (fill_std - 0.14) / 0.10)

    hw_score = min(1.0, max(0.0, hw_score))
    is_hw = hw_score >= 0.48

    return {
        "handwriting_score": round(hw_score, 2),
        "is_handwritten": is_hw,
        "cv_height": round(cv_height, 2),
        "ar_std": round(ar_std, 2),
        "fill_std": round(fill_std, 2)
    }

def analyze_document_content(text: str) -> Dict[str, float]:
    """
    Computes keyword and structural pattern scores for document categories based on extracted text.
    """
    if not text or not text.strip():
        return {
            "prescription_score": 0.0,
            "lab_score": 0.0,
            "certificate_score": 0.0,
            "discharge_score": 0.0
        }

    t_lower = text.lower()

    # 1. Prescription score
    rx_strong_hits = sum(1 for p in PRESCRIPTION_KEYWORDS["strong"] if re.search(p, t_lower))
    rx_context_hits = sum(1 for p in PRESCRIPTION_KEYWORDS["context"] if re.search(p, t_lower))
    prescription_score = min(1.0, (rx_strong_hits * 0.25) + (rx_context_hits * 0.10))

    # 2. Lab report score
    lab_strong_hits = sum(1 for p in LAB_REPORT_KEYWORDS["strong"] if re.search(p, t_lower))
    lab_context_hits = sum(1 for p in LAB_REPORT_KEYWORDS["context"] if re.search(p, t_lower))
    lab_score = min(1.0, (lab_strong_hits * 0.25) + (lab_context_hits * 0.10))

    # 3. Medical Certificate score
    cert_hits = sum(1 for p in CERTIFICATE_KEYWORDS if re.search(p, t_lower))
    cert_score = min(1.0, cert_hits * 0.35)

    # 4. Discharge Summary score
    discharge_hits = sum(1 for p in DISCHARGE_SUMMARY_KEYWORDS if re.search(p, t_lower))
    discharge_score = min(1.0, discharge_hits * 0.30)

    return {
        "prescription_score": round(prescription_score, 2),
        "lab_score": round(lab_score, 2),
        "certificate_score": round(cert_score, 2),
        "discharge_score": round(discharge_score, 2)
    }

def classify_medical_document(pil_img: Image.Image, text: Optional[str] = None) -> Dict[str, Any]:
    """
    Comprehensive Multimodal Medical Document Classifier:
    Combines visual stroke/layout handwriting dynamics with lexical signature modeling.
    Outputs one of the 8 canonical categories:
    - Handwritten Medical Prescription
    - Printed Medical Prescription
    - Printed Laboratory Report
    - Handwritten Laboratory Report
    - Medical Certificate
    - Medical Discharge Summary
    - Other Medical Document
    - Unknown / Uncertain Document
    """
    # 1. Visual texture analysis (Handwritten vs Printed)
    visual_res = analyze_visual_texture(pil_img)
    is_handwritten = visual_res["is_handwritten"]
    hw_score = visual_res["handwriting_score"]

    # 2. Text extraction if not provided
    if text is None:
        try:
            import pytesseract
            from services.tesseract_config import configure_tesseract, DEFAULT_WINDOWS_PATH
            configure_tesseract()
            # Fast downsampled preview OCR for classification
            w, h = pil_img.size
            if max(w, h) > 1200:
                scale = 1200 / max(w, h)
                preview = pil_img.resize((int(w * scale), int(h * scale)), Image.Resampling.BILINEAR)
            else:
                preview = pil_img
            text = pytesseract.image_to_string(preview, config="--psm 11")
        except Exception:
            text = ""

    # 3. Lexical content scoring
    content_scores = analyze_document_content(text)
    rx_score = content_scores["prescription_score"]
    lab_score = content_scores["lab_score"]
    cert_score = content_scores["certificate_score"]
    discharge_score = content_scores["discharge_score"]

    # 4. Classification Decision Logic
    # Check specialized documents first
    if cert_score >= 0.50:
        category = "Medical Certificate"
        confidence = max(0.70, cert_score)
        explanation = "Detected official medical certification statements ('Certificate of Fitness' / 'Fit to resume duty')."
    elif discharge_score >= 0.50:
        category = "Medical Discharge Summary"
        confidence = max(0.70, discharge_score)
        explanation = "Identified clinical inpatient discharge markers ('Date of Admission/Discharge', 'Hospital Course')."
    elif rx_score > lab_score and rx_score >= 0.20:
        if is_handwritten:
            category = "Handwritten Medical Prescription"
            confidence = min(0.96, 0.55 + (rx_score * 0.25) + (hw_score * 0.20))
            explanation = "Document exhibits handwritten stroke dynamics combined with clinical prescription markers ('Rx', medication lines, dosage signatures)."
        else:
            category = "Printed Medical Prescription"
            confidence = min(0.96, 0.60 + (rx_score * 0.35))
            explanation = "Uniform printed font structure with medication lines, dosage directions, and prescription layout."
    elif lab_score > rx_score and lab_score >= 0.20:
        if is_handwritten:
            category = "Handwritten Laboratory Report"
            confidence = min(0.94, 0.55 + (lab_score * 0.25) + (hw_score * 0.20))
            explanation = "Handwritten entries laid out in laboratory parameter or test value structure."
        else:
            category = "Printed Laboratory Report"
            confidence = min(0.98, 0.60 + (lab_score * 0.35))
            explanation = "Standard clinical laboratory report containing diagnostic test names, numerical values, units, and reference intervals."
    else:
        # Ambiguous or sparse text cases
        if is_handwritten:
            # If handwritten with weak text, check visual shape:
            # Most handwritten documents uploaded to health AI apps are prescriptions or doctor notes
            category = "Handwritten Medical Prescription"
            confidence = max(0.60, hw_score)
            explanation = "Handwritten doctor notes or prescription format identified through stroke irregularity analysis."
        elif lab_score >= 0.15 or ("mg/dl" in text.lower() or "reference" in text.lower()):
            category = "Printed Laboratory Report"
            confidence = 0.65
            explanation = "Tabular printed clinical format with laboratory reference markers."
        elif rx_score >= 0.15 or ("tab" in text.lower() or "dr" in text.lower()):
            category = "Printed Medical Prescription"
            confidence = 0.65
            explanation = "Printed clinical medication format."
        elif text and len(text.strip()) > 30:
            category = "Other Medical Document"
            confidence = 0.55
            explanation = "Clinical text detected without a distinct laboratory or prescription format."
        else:
            category = "Unknown / Uncertain Document"
            confidence = 0.40
            explanation = "Image quality or text density is insufficient for definitive clinical classification."

    return {
        "category": category,
        "style": category,
        "is_prescription": "Prescription" in category,
        "is_lab_report": "Laboratory Report" in category,
        "is_handwritten": is_handwritten or "Handwritten" in category,
        "confidence": round(confidence, 2),
        "height_variation": round(visual_res.get("cv_height", 0.0), 2),
        "scores": {
            "handwriting": hw_score,
            "prescription": rx_score,
            "lab_report": lab_score,
            "certificate": cert_score,
            "discharge_summary": discharge_score
        },
        "explanation": explanation
    }
