import os
import io
import json
import re
import time
from typing import Dict, Any, List, Optional, Tuple
from PIL import Image
from services.multilingual_service import get_language_directive, get_language_native_name, LANGUAGE_REGISTRY

def get_gemini_api_key() -> str:
    """
    Retrieves Gemini API key with priority order:
    1. Streamlit session state (user-entered UI key)
    2. Environment variables (GEMINI_API_KEY, GOOGLE_API_KEY)
    3. Streamlit secrets (.streamlit/secrets.toml) - handles top-level and nested keys
    """
    # 1. Check Streamlit session state if available
    try:
        import streamlit as st
        if "custom_gemini_api_key" in st.session_state and st.session_state.custom_gemini_api_key.strip():
            return st.session_state.custom_gemini_api_key.strip()
    except Exception:
        pass

    # 2. Check environment variables
    for var in ["GEMINI_API_KEY", "GOOGLE_API_KEY", "GEMINI_KEY"]:
        env_key = os.getenv(var, "").strip()
        if env_key:
            return env_key

    # 3. Check Streamlit secrets
    try:
        import streamlit as st
        if hasattr(st, "secrets"):
            for sec_name in ["GEMINI_API_KEY", "gemini_api_key", "GOOGLE_API_KEY", "google_api_key"]:
                if sec_name in st.secrets:
                    val = str(st.secrets[sec_name]).strip()
                    if val:
                        return val
            # Check nested table e.g. [gemini] api_key = "..."
            if "gemini" in st.secrets:
                gemini_sec = st.secrets["gemini"]
                if hasattr(gemini_sec, "get"):
                    val = str(gemini_sec.get("api_key", "")).strip()
                    if val:
                        return val
    except Exception:
        pass

    return ""

def is_gemini_configured() -> bool:
    """Returns True if a valid non-empty Gemini API key is configured."""
    return bool(get_gemini_api_key())

def convert_upload_to_images(file_bytes: bytes, filename: str) -> List[Image.Image]:
    """
    Converts uploaded document bytes into PIL Image objects.
    Supports JPG, JPEG, PNG, WEBP, and multi-page PDF documents.
    For PDFs, each page is rasterized at high resolution (2x matrix / ~144-300 DPI).
    """
    fn_lower = filename.lower()
    images = []

    if fn_lower.endswith(".pdf"):
        import fitz  # PyMuPDF
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        for page_idx in range(len(doc)):
            page = doc[page_idx]
            pix = page.get_pixmap(matrix=fitz.Matrix(2.0, 2.0))
            img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
            images.append(img)
    else:
        # Standard image formats (JPG, PNG, JPEG, WEBP)
        img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
        images.append(img)

    return images

# =============================================================================
# SYSTEM PROMPTS
# =============================================================================

PRESCRIPTION_VISION_SYSTEM_PROMPT = """You are MediExplain AI's clinical prescription transcription system.
Analyze the provided medical prescription image (handwritten or printed) and extract all readable medication orders, prescriber information, and clinical details.

CRITICAL MEDICAL SAFETY & TRANSCRIPTION RULES:
1. STRICTLY PRESERVE EXACT TRANSCRIPTION: Do not alter, "correct", or substitute medicine names, dosages, or frequencies automatically. Transcribe exactly what is written.
2. NEVER GUESS UNREADABLE HANDWRITING: If handwriting or numerical values are faint, obscured, or ambiguous, mark the field as "[Unreadable]" and add it to the "unreadable_content" list. Never claim certainty for ambiguous strokes.
3. DO NOT FABRICATE CONFIDENCE SCORES: Provide realistic qualitative uncertainty estimates ("Low", "Medium", "High") based on legibility.
4. NO PRESCRIPTION OR DOSAGE DIRECTIVES: Do not recommend medications, alter dosages, or provide therapeutic directives.
5. EXTRACT CLINICAL FIELDS: For every medication line, separate medicine name, dosage strength (e.g. 500 mg, 10 ml), dosage form (tablet, capsule, syrup, injection), frequency (e.g. 1-0-1, OD, BD, TDS), instructions (timing relative to meals), duration (e.g. 5 days), and quantity.

You must respond with a single, valid JSON object matching this exact schema:
{
  "document_type": "Handwritten Medical Prescription | Printed Medical Prescription | Other Medical Document",
  "extracted_text": "Complete line-by-line transcription of the entire document exactly as read",
  "doctor_information": {
    "name": "Doctor name or [Unreadable]",
    "qualification": "Degrees (e.g., MBBS, MD) or [Unreadable]",
    "registration_number": "Registration number or [Unreadable]",
    "clinic_or_hospital": "Clinic, hospital, or practice name or [Unreadable]",
    "date": "Prescription date (DD/MM/YYYY) or [Unreadable]",
    "contact": "Contact phone or address or [Unreadable]"
  },
  "patient_information": {
    "name": "Patient name or [Unreadable]",
    "age": "Patient age or [Unreadable]",
    "gender": "Patient gender or [Unreadable]"
  },
  "medications": [
    {
      "medicine_name": "Transcribed brand or generic medicine name",
      "strength": "Dosage strength (e.g., 500 mg, 650 mg, 40 mg, 10 ml) or [Not specified]",
      "dosage_form": "Tablet / Capsule / Syrup / Injection / Ointment / Drops",
      "frequency": "Frequency code and explanation (e.g., 1-0-1 Twice daily, 1-0-0 Once daily, BD, TDS, PRN)",
      "instructions": "Administration timing (e.g., After food, Before breakfast, At bedtime) or [Not specified]",
      "duration": "Course duration (e.g., 5 days, 1 week, 1 month) or [Not specified]",
      "quantity": "Quantity dispensed (e.g., 10 tablets, 1 bottle) or [Not specified]",
      "original_transcription": "Exact unedited line transcribed from the image",
      "uncertainty": "Low | Medium | High",
      "uncertainty_reason": "Specific reason (e.g., 'Clear print', 'Cursive cursive loop', 'Faint blue ink')"
    }
  ],
  "uncertain_fields": [
    {
      "field": "Name of field (e.g. Medication #1 dosage)",
      "raw_text": "The characters visible on image",
      "reason": "Why manual physician verification is necessary"
    }
  ],
  "unreadable_content": [
    "List of any sections or words completely illegible"
  ]
}
"""

HANDWRITTEN_LAB_REPORT_SYSTEM_PROMPT = """You are MediExplain AI's clinical laboratory report visual transcription system.
Analyze the provided medical laboratory test report image (handwritten or printed clinical bench note) and extract all readable test parameters, observed values, measurement units, biological reference intervals, and clinical notes.

CRITICAL MEDICAL SAFETY & TRANSCRIPTION RULES:
1. STRICT TRANSCRIPTION ACCURACY: Transcribe exact test names, numerical values, comparator symbols (<, >, <=, >=), and units. Do NOT round, convert, or fabricate numerical values.
2. NEVER GUESS ILLEGIBLE HANDWRITING: If a numerical result, unit, or test name is ambiguous or faint, record it as "[Unreadable]" and add it to the "uncertain_fields" or "unreadable_content" list.
3. STRUCTURED PARAMETERS: For every diagnostic test line, extract:
   - test_name: Full clinical name (e.g. Hemoglobin, Serum Creatinine, Fasting Blood Glucose, Platelet Count)
   - value: Observed result exactly as written (e.g. "14.2", "0.9", "< 0.05", "Positive", "Negative")
   - unit: Measurement unit (e.g. "g/dL", "mg/dL", "U/L", "10^3/uL", "%") or "" if not specified
   - reference_range: Biological reference interval (e.g. "12.0 - 15.5", "70 - 99", "< 200") or "" if not specified
   - category: One of Hematology, Lipid, Renal, Liver, Metabolic, Thyroid, Cardiac, Immunology, Urine, or General
   - status: "Normal", "High", "Low", "Abnormal", or "Unable to Determine" based strictly on the visible reference range
   - uncertainty: "Low", "Medium", or "High" based on handwriting clarity
   - original_transcription: Exact line as read from the image
4. CLINICAL SAFETY: Do not offer unsolicited medical diagnoses or treatment directives.

You must respond with a single, valid JSON object matching this exact schema:
{
  "document_type": "Handwritten Laboratory Report | Printed Laboratory Report | Medical Document",
  "extracted_text": "Complete line-by-line transcription of the entire document exactly as read",
  "patient_information": {
    "name": "Patient name or [Unreadable]",
    "age": "Patient age or [Unreadable]",
    "gender": "Patient gender or [Unreadable]",
    "specimen_date": "Date or [Unreadable]"
  },
  "laboratory_parameters": [
    {
      "test_name": "Standardized clinical test name",
      "value": "Observed test result",
      "unit": "Unit of measurement or [None]",
      "reference_range": "Normal reference interval or [None]",
      "category": "Hematology | Lipid | Renal | Liver | Metabolic | Thyroid | Cardiac | Immunology | Urine | General",
      "status": "Normal | High | Low | Abnormal | Unable to Determine",
      "uncertainty": "Low | Medium | High",
      "uncertainty_reason": "Specific note on handwriting legibility",
      "original_transcription": "Exact line transcribed from image"
    }
  ],
  "uncertain_fields": [
    {
      "field": "Name of ambiguous test or value",
      "raw_text": "Visible character strokes",
      "reason": "Why manual laboratory verification is needed"
    }
  ],
  "unreadable_content": [
    "Sections or words completely illegible"
  ]
}
"""

# =============================================================================
# GEMINI VISION CALL ENGINE
# =============================================================================

def _sanitize_error(err_text: Any, key: Optional[str] = None) -> str:
    """Sanitizes error messages to ensure API keys are never exposed in UI or logs."""
    if not err_text:
        return ""
    s = str(err_text)
    if key and len(key) > 6:
        s = s.replace(key, "[PROTECTED_KEY]")
    s = re.sub(r"key=[A-Za-z0-9_\-\.]{8,}", "key=[PROTECTED_KEY]", s)
    s = re.sub(r"AIza[0-9A-Za-z-_]{35}", "[PROTECTED_KEY]", s)
    s = re.sub(r"AQ\.[A-Za-z0-9_\-\.]{20,}", "[PROTECTED_KEY]", s)
    return s


def _call_gemini_vision(
    pil_img: Image.Image,
    system_prompt: str,
    target_lang: str,
    lang_native: str,
    api_key: Optional[str] = None
) -> Dict[str, Any]:
    """Internal helper to execute Gemini vision call with model fallbacks and timing."""
    key = api_key or get_gemini_api_key()
    img_info = {
        "dimensions": f"{pil_img.width}x{pil_img.height}" if hasattr(pil_img, "width") else "Unknown",
        "mode": getattr(pil_img, "mode", "Unknown"),
        "attached": True if pil_img is not None else False
    }

    if not key:
        return {
            "success": False,
            "error_type": "MISSING_API_KEY",
            "request_executed": False,
            "image_attached": img_info["attached"],
            "image_metadata": img_info,
            "api_status": "Not Executed (Missing Key)",
            "message": "Gemini API key is not configured.",
            "help_instructions": (
                "To enable Gemini Multimodal Vision:\n"
                "1. Get a free API key at: https://aistudio.google.com/app/apikey\n"
                "2. Paste it in the 'Gemini API Key' input field in the sidebar or below.\n"
                "3. Or save in project '.env': GEMINI_API_KEY=your_key\n"
                "4. Or in Streamlit Cloud secrets: GEMINI_API_KEY = \"your_key\""
            ),
            "diagnostics": {
                "selected_model": "None (No API Key)",
                "request_executed": False,
                "image_attached": img_info["attached"],
                "image_dimensions": img_info["dimensions"],
                "api_status": "Missing Key",
                "raw_response": None,
                "error": "Gemini API key is not configured in .env, Streamlit secrets, or UI session.",
                "attempts": []
            }
        }

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=key)

        # Active supported models with fast multimodal vision support
        env_model = os.getenv("GEMINI_MODEL", "").strip()
        models_to_try = [
            env_model,
            "gemini-3.5-flash-lite",
            "gemini-3.1-flash-lite",
            "gemini-3.8-flash"
        ]
        # Deduplicate while preserving order
        seen = set()
        model_list = [m for m in models_to_try if m and not (m in seen or seen.add(m))]

        active_prompt = system_prompt
        if target_lang != "English":
            active_prompt += f"""

CRITICAL MULTILINGUAL LOCALIZATION DIRECTIVE:
The user's preferred language is: {lang_native} ({target_lang}).
1. STRICT PRESERVATION: Keep medical test/medicine names, numerical values, and units exactly in standard nomenclature. Do NOT alter numbers.
2. TRANSLATION: Translate patient-facing clinical instructions, uncertainty reasons, and unreadable descriptions into fluent {target_lang}.
3. PATIENT GUIDANCE: Include a field "patient_guidance_translated" with 2-3 clear sentences in {target_lang} summarizing what this document indicates in plain language, advising consultation with a healthcare professional.
"""

        last_error = None
        attempt_logs = []
        t0 = time.time()

        for model_name in model_list:
            try:
                m_t0 = time.time()
                response = client.models.generate_content(
                    model=model_name,
                    contents=[pil_img, active_prompt],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.1
                    )
                )
                latency = round(time.time() - m_t0, 2)

                if response and response.text:
                    text_resp = response.text.strip()
                    clean_json = re.sub(r"^```(?:json)?\s*", "", text_resp, flags=re.I)
                    clean_json = re.sub(r"\s*```$", "", clean_json)

                    data = json.loads(clean_json)
                    return {
                        "success": True,
                        "model_used": f"Google Gemini Vision ({model_name})",
                        "model_name": model_name,
                        "request_executed": True,
                        "image_attached": True,
                        "image_metadata": img_info,
                        "latency_seconds": latency,
                        "language_applied": target_lang,
                        "language_native": lang_native,
                        "patient_guidance": data.get("patient_guidance_translated", ""),
                        "api_status": "200 OK (Content Generated)",
                        "raw_response": text_resp,
                        "raw_json": clean_json,
                        "data": data,
                        "diagnostics": {
                            "selected_model": model_name,
                            "language_applied": f"{lang_native} ({target_lang})",
                            "request_executed": True,
                            "image_attached": True,
                            "image_dimensions": img_info["dimensions"],
                            "api_status": "200 OK",
                            "latency_seconds": latency,
                            "raw_response": text_resp,
                            "error": None,
                            "attempts": attempt_logs
                        }
                    }
            except Exception as model_err:
                err_str = _sanitize_error(model_err, key)
                attempt_logs.append({"model": model_name, "error": err_str})
                last_error = err_str
                continue

        # If all tried models failed
        clean_last_err = _sanitize_error(last_error, key)
        return {
            "success": False,
            "error_type": "API_CALL_FAILED",
            "request_executed": True,
            "image_attached": True,
            "image_metadata": img_info,
            "api_status": "Failed",
            "message": f"Gemini API call could not complete across attempted vision models ({', '.join(model_list)}).",
            "details": clean_last_err,
            "diagnostics": {
                "selected_model": model_list[0] if model_list else "None",
                "request_executed": True,
                "image_attached": True,
                "image_dimensions": img_info["dimensions"],
                "api_status": "API Error",
                "raw_response": None,
                "error": clean_last_err,
                "attempts": attempt_logs
            }
        }

    except Exception as e:
        clean_e = _sanitize_error(e, key)
        return {
            "success": False,
            "error_type": "CLIENT_INIT_FAILED",
            "request_executed": False,
            "image_attached": img_info["attached"],
            "image_metadata": img_info,
            "api_status": "Init Failed",
            "message": f"Failed to initialize Gemini Vision client: {clean_e}",
            "details": clean_e,
            "diagnostics": {
                "selected_model": "None (Client Init Error)",
                "request_executed": False,
                "image_attached": img_info["attached"],
                "image_dimensions": img_info["dimensions"],
                "api_status": f"Init Error: {clean_e}",
                "raw_response": None,
                "error": clean_e,
                "attempts": []
            }
        }


def analyze_prescription_with_gemini(
    pil_img: Image.Image,
    api_key: Optional[str] = None,
    language: str = "English"
) -> Dict[str, Any]:
    """Directly analyzes an uploaded prescription image using Gemini Multimodal Vision API."""
    target_lang = language or "English"
    if target_lang == "Auto" or target_lang.startswith("Auto"):
        target_lang = "English"
    lang_native = get_language_native_name(target_lang)
    return _call_gemini_vision(pil_img, PRESCRIPTION_VISION_SYSTEM_PROMPT, target_lang, lang_native, api_key)


def analyze_handwritten_lab_report_with_gemini(
    pil_img: Image.Image,
    api_key: Optional[str] = None,
    language: str = "English"
) -> Dict[str, Any]:
    """Directly analyzes a handwritten or bench laboratory test report using Gemini Multimodal Vision API."""
    target_lang = language or "English"
    if target_lang == "Auto" or target_lang.startswith("Auto"):
        target_lang = "English"
    lang_native = get_language_native_name(target_lang)
    return _call_gemini_vision(pil_img, HANDWRITTEN_LAB_REPORT_SYSTEM_PROMPT, target_lang, lang_native, api_key)


def analyze_medical_document_with_gemini(
    pil_img: Image.Image,
    doc_type: str = "Auto-Detect",
    api_key: Optional[str] = None,
    language: str = "English"
) -> Dict[str, Any]:
    """
    Unified entry point for multimodal medical document recognition.
    Routes between Prescription and Laboratory Report prompts based on explicit selection or auto-detection.
    """
    selected_mode = doc_type.strip() if doc_type else "Auto-Detect"

    # If auto-detect, use document classifier
    if selected_mode == "Auto-Detect":
        try:
            from services.document_classifier import classify_medical_document
            cls_res = classify_medical_document(pil_img)
            cat = cls_res.get("category", "")
            if "Laboratory" in cat or "Report" in cat:
                selected_mode = "Handwritten Laboratory Report"
            else:
                selected_mode = "Handwritten Medical Prescription"
        except Exception:
            selected_mode = "Handwritten Medical Prescription"

    if selected_mode == "Handwritten Laboratory Report":
        result = analyze_handwritten_lab_report_with_gemini(pil_img, api_key, language)
        result["mode_used"] = "Handwritten Laboratory Report"
        return result
    else:
        result = analyze_prescription_with_gemini(pil_img, api_key, language)
        result["mode_used"] = "Handwritten Medical Prescription"
        return result
