import os
import io
import json
import re
from typing import Dict, Any, List, Optional, Tuple
from PIL import Image
from services.multilingual_service import get_language_directive, get_language_native_name, LANGUAGE_REGISTRY

def get_gemini_api_key() -> str:
    """
    Retrieves Gemini API key from:
    1. Streamlit session state (user-entered UI key)
    2. Environment variable (GEMINI_API_KEY)
    3. Streamlit secrets (.streamlit/secrets.toml)
    """
    # 1. Check Streamlit session state if available
    try:
        import streamlit as st
        if "custom_gemini_api_key" in st.session_state and st.session_state.custom_gemini_api_key.strip():
            return st.session_state.custom_gemini_api_key.strip()
    except Exception:
        pass

    # 2. Check environment variable
    env_key = os.getenv("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key

    # 3. Check Streamlit secrets
    try:
        import streamlit as st
        if hasattr(st, "secrets") and "GEMINI_API_KEY" in st.secrets:
            sec_key = str(st.secrets["GEMINI_API_KEY"]).strip()
            if sec_key:
                return sec_key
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
            # Use 2x zoom matrix for sharp text rendering
            pix = page.get_pixmap(matrix=fitz.Matrix(2.0, 2.0))
            img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
            images.append(img)
    else:
        # Standard image formats (JPG, PNG, JPEG, WEBP)
        img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
        images.append(img)

    return images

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

def analyze_prescription_with_gemini(
    pil_img: Image.Image,
    api_key: Optional[str] = None,
    language: str = "English"
) -> Dict[str, Any]:
    """
    Directly analyzes an uploaded handwritten or printed prescription image using
    Gemini Multimodal Vision API. Returns structured JSON containing medications,
    doctor info, extracted text, uncertainty indicators, and execution diagnostics.
    Supports all 24+ languages with exact medical terminology & numeric preservation.
    """
    key = api_key or get_gemini_api_key()
    target_lang = language or "English"
    if target_lang == "Auto" or target_lang.startswith("Auto"):
        target_lang = "English"

    lang_native = get_language_native_name(target_lang)

    img_info = {
        "dimensions": f"{pil_img.width}x{pil_img.height}" if hasattr(pil_img, "width") else "Unknown",
        "mode": getattr(pil_img, "mode", "Unknown"),
        "attached": True if pil_img is not None else False
    }

    # Handle Missing API Key with full setup guidance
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
                "To enable Gemini Multimodal Vision prescription recognition:\n"
                "1. Get a free API key at: https://aistudio.google.com/app/apikey\n"
                "2. Paste it directly in the 'Gemini API Key' input field in the sidebar or below.\n"
                "3. Or save it in your project '.env' file as: GEMINI_API_KEY=your_key_here\n"
                "4. Or in Streamlit secrets (.streamlit/secrets.toml) as: GEMINI_API_KEY = \"your_key_here\""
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

    # Execute Gemini Vision Call using verified supported models
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=key)

        # Prioritize currently active and supported multimodal models
        env_model = os.getenv("GEMINI_MODEL", "").strip()
        models_to_try = [
            env_model,
            "gemini-3.1-flash-lite",
            "gemini-3.6-flash",
            "gemini-2.5-flash-lite",
            "gemini-3.8-flash",
            "gemini-3.7-flash",
            "gemini-3.5-flash",
            "gemini-2.5-flash-image",
            "gemini-3.1-flash-lite-image",
            "gemini-1.5-flash",
            "gemini-2.0-flash",
            "gemini-1.5-pro"
        ]

        # Deduplicate while preserving order
        seen = set()
        model_list = [m for m in models_to_try if m and not (m in seen or seen.add(m))]

        last_error = None
        attempt_logs = []

        active_prompt = PRESCRIPTION_VISION_SYSTEM_PROMPT
        if target_lang != "English":
            active_prompt += f"""

CRITICAL MULTILINGUAL LOCALIZATION DIRECTIVE:
The patient's preferred language is: {lang_native} ({target_lang}).
1. STRICT PRESERVATION: Keep brand/generic medicine names, numerical dosages, and units (e.g. Paracetamol 650 mg, 10 ml, 1-0-1, OD, BD) exactly as transcribed in medical nomenclature. Do NOT alter numbers.
2. TRANSLATION: Translate the patient-facing clinical instructions (administration timing e.g. 'after meals', 'at bedtime'), uncertainty reasons, and unreadable descriptions into fluent {target_lang}.
3. PATIENT GUIDANCE: Include a field "patient_guidance_translated" with 2-3 clear sentences in {target_lang} summarizing what these prescribed medications are for and how to safely take them, advising consultation with a pharmacist or doctor.
"""

        for model_name in model_list:
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=[pil_img, active_prompt],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.1  # Low temperature for deterministic transcription
                    )
                )

                if response and response.text:
                    text_resp = response.text.strip()
                    # Strip potential markdown fences if present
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
                            "raw_response": text_resp,
                            "error": None,
                            "attempts": attempt_logs
                        }
                    }
            except Exception as model_err:
                err_str = str(model_err)
                attempt_logs.append({"model": model_name, "error": err_str})
                last_error = model_err
                continue

        # If all tried models failed
        return {
            "success": False,
            "error_type": "API_CALL_FAILED",
            "request_executed": True,
            "image_attached": True,
            "image_metadata": img_info,
            "api_status": f"Failed ({type(last_error).__name__})",
            "message": f"Gemini API call failed across attempted vision models ({', '.join(model_list)}).",
            "details": str(last_error),
            "diagnostics": {
                "selected_model": model_list[0] if model_list else "None",
                "request_executed": True,
                "image_attached": True,
                "image_dimensions": img_info["dimensions"],
                "api_status": f"Error: {type(last_error).__name__}",
                "raw_response": None,
                "error": str(last_error),
                "attempts": attempt_logs
            }
        }

    except Exception as e:
        return {
            "success": False,
            "error_type": "CLIENT_INIT_FAILED",
            "request_executed": False,
            "image_attached": img_info["attached"],
            "image_metadata": img_info,
            "api_status": f"Init Failed ({type(e).__name__})",
            "message": f"Failed to initialize Gemini Vision client: {e}",
            "details": str(e),
            "diagnostics": {
                "selected_model": "None (Client Init Error)",
                "request_executed": False,
                "image_attached": img_info["attached"],
                "image_dimensions": img_info["dimensions"],
                "api_status": f"Init Error: {e}",
                "raw_response": None,
                "error": str(e),
                "attempts": []
            }
        }
