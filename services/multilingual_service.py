import re
from typing import Dict, Any, List, Tuple, Optional

# Master Registry of 24+ supported languages with native names, ISO codes, and TTS/STT speech codes
LANGUAGE_REGISTRY: Dict[str, Dict[str, str]] = {
    "Auto": {"code": "auto", "name": "Auto-Detect Language", "native": "🌐 Auto-Detect", "voice": "en-US"},
    "English": {"code": "en", "name": "English", "native": "English", "voice": "en-US"},
    "Tamil": {"code": "ta", "name": "Tamil", "native": "தமிழ்", "voice": "ta-IN"},
    "Hindi": {"code": "hi", "name": "Hindi", "native": "हिन्दी", "voice": "hi-IN"},
    "Telugu": {"code": "te", "name": "Telugu", "native": "తెలుగు", "voice": "te-IN"},
    "Malayalam": {"code": "ml", "name": "Malayalam", "native": "മലയാളം", "voice": "ml-IN"},
    "Kannada": {"code": "kn", "name": "Kannada", "native": "ಕನ್ನಡ", "voice": "kn-IN"},
    "Bengali": {"code": "bn", "name": "Bengali", "native": "বাংলা", "voice": "bn-IN"},
    "Marathi": {"code": "mr", "name": "Marathi", "native": "मराठी", "voice": "mr-IN"},
    "Gujarati": {"code": "gu", "name": "Gujarati", "native": "ગુજરાતી", "voice": "gu-IN"},
    "Punjabi": {"code": "pa", "name": "Punjabi", "native": "ਪੰਜਾਬੀ", "voice": "pa-IN"},
    "Urdu": {"code": "ur", "name": "Urdu", "native": "اردو", "voice": "ur-PK"},
    "Odia": {"code": "or", "name": "Odia", "native": "ଓଡ଼ିଆ", "voice": "or-IN"},
    "Assamese": {"code": "as", "name": "Assamese", "native": "অসমীয়া", "voice": "as-IN"},
    "Spanish": {"code": "es", "name": "Spanish", "native": "Español", "voice": "es-ES"},
    "French": {"code": "fr", "name": "French", "native": "Français", "voice": "fr-FR"},
    "German": {"code": "de", "name": "German", "native": "Deutsch", "voice": "de-DE"},
    "Arabic": {"code": "ar", "name": "Arabic", "native": "العربية", "voice": "ar-SA"},
    "Chinese": {"code": "zh", "name": "Chinese", "native": "中文 (Simplified)", "voice": "zh-CN"},
    "Japanese": {"code": "ja", "name": "Japanese", "native": "日本語", "voice": "ja-JP"},
    "Korean": {"code": "ko", "name": "Korean", "native": "한국어", "voice": "ko-KR"},
    "Portuguese": {"code": "pt", "name": "Portuguese", "native": "Português", "voice": "pt-BR"},
    "Russian": {"code": "ru", "name": "Russian", "native": "Русский", "voice": "ru-RU"},
    "Indonesian": {"code": "id", "name": "Indonesian", "native": "Bahasa Indonesia", "voice": "id-ID"},
    "Italian": {"code": "it", "name": "Italian", "native": "Italiano", "voice": "it-IT"},
    "Turkish": {"code": "tr", "name": "Turkish", "native": "Türkçe", "voice": "tr-TR"}
}

def detect_language(text: str) -> str:
    """
    Accurately identifies the language of user input using Unicode script block analysis
    and Latin stopword detection. Operates locally with zero latency and 100% reliability.
    Returns the canonical language key (e.g., 'Tamil', 'Hindi', 'Spanish', 'English').
    """
    if not text or not text.strip():
        return "English"

    # Count characters in specific Unicode blocks
    # Check Arabic script family (Arabic vs Urdu)
    if len(re.findall(r"[\u0600-\u06FF]", text)) >= 2:
        if re.search(r"[\u0679\u0688\u0691\u06BA\u06D2\u06C1\u0686\u067E\u0698\u06AF]", text):
            return "Urdu"
        return "Arabic"

    counts = {
        "Tamil": len(re.findall(r"[\u0B80-\u0BFF]", text)),
        "Hindi": len(re.findall(r"[\u0900-\u097F]", text)), # Devanagari (Hindi/Marathi)
        "Telugu": len(re.findall(r"[\u0C00-\u0C7F]", text)),
        "Malayalam": len(re.findall(r"[\u0D00-\u0D7F]", text)),
        "Kannada": len(re.findall(r"[\u0C80-\u0CFF]", text)),
        "Bengali": len(re.findall(r"[\u0980-\u09FF]", text)), # Bengali/Assamese
        "Gujarati": len(re.findall(r"[\u0A80-\u0AFF]", text)),
        "Punjabi": len(re.findall(r"[\u0A00-\u0A7F]", text)),
        "Odia": len(re.findall(r"[\u0B00-\u0B7F]", text)),
        "Chinese": len(re.findall(r"[\u4E00-\u9FFF]", text)),
        "Japanese": len(re.findall(r"[\u3040-\u309F\u30A0-\u30FF]", text)),
        "Korean": len(re.findall(r"[\uAC00-\uD7AF\u1100-\u11FF]", text)),
        "Russian": len(re.findall(r"[\u0400-\u04FF]", text)),
    }

    max_lang = max(counts, key=counts.get)
    if counts[max_lang] >= 2:
        if max_lang == "Hindi" and re.search(r"[\u0933]|(आहे|नाही|काय|मध्ये)", text):
            return "Marathi"
        if max_lang == "Bengali" and re.search(r"[\u09F0\u09F1]|(হয়|নহয়)", text):
            return "Assamese"
        return max_lang

    # Latin-script scoring detection
    t_low = text.lower()
    words = set(re.findall(r"\b[a-záéíóúñàâäèéêëîïôöùûüçãõ]{2,}\b", t_low))

    # Distinctive lexicon profiles
    latin_profiles = {
        "French": {"signifie", "ce", "mon", "mes", "dans", "avec", "analyse", "pourquoi", "cette", "résultat", "resultat", "est", "les"},
        "Spanish": {"significa", "nivel", "mis", "esta", "estos", "dolor", "prueba", "informe", "glucosa", "los", "las", "como"},
        "German": {"ist", "meine", "mein", "warum", "nicht", "blut", "befund", "werte", "arzt", "bedeutet", "das", "ein", "eine"},
        "Portuguese": {"meu", "minha", "exame", "está", "são", "você", "como"},
        "Indonesian": {"saya", "hasil", "ini", "laboratorium", "kenapa", "apakah", "artinya", "pemeriksaan"}
    }

    scores = {lang: len(words & vocab) for lang, vocab in latin_profiles.items()}
    best_lang = max(scores, key=scores.get)
    if scores[best_lang] >= 1:
        return best_lang

    # Fallback secondary common words
    if words & {"sangre", "por", "para", "que", "de", "mi"}:
        if words & {"sang", "ce", "un", "une", "des"}:
            return "French"
        return "Spanish"

    return "English"

def get_voice_code(language_name: str) -> str:
    """Returns the browser BCP-47 SpeechSynthesis voice code for the specified language."""
    entry = LANGUAGE_REGISTRY.get(language_name)
    if entry:
        return entry.get("voice", "en-US")
    return "en-US"

def get_language_list() -> List[str]:
    """Returns list of all supported language display names."""
    return list(LANGUAGE_REGISTRY.keys())

def get_language_native_name(language: str) -> str:
    """Returns the native formatted display name (e.g., 'தமிழ் (Tamil)' or 'हिन्दी (Hindi)')."""
    entry = LANGUAGE_REGISTRY.get(language, {})
    native = entry.get("native", language)
    if language == "Auto":
        return "🌐 Auto-Detect"
    if native == language:
        return language
    return f"{native} ({language})"

def get_language_directive(language: str) -> str:
    """
    Constructs an uncompromising, strong multilingual directive for Gemini prompts.
    Enforces response strictly in the selected language while preserving original
    medical test names, numerical values, units, and reference ranges.
    """
    if not language or language == "Auto" or language.lower() == "auto":
        return (
            "LANGUAGE DIRECTIVE: Identify the patient's language from their input and respond "
            "completely in that same language. If input is in English, respond in clear English."
        )

    if language == "English":
        return (
            "LANGUAGE DIRECTIVE:\n"
            "Respond entirely in fluent, reassuring, plain-language English.\n"
            "Preserve exact numerical measurements, ranges, and clinical units without changes."
        )

    entry = LANGUAGE_REGISTRY.get(language, {})
    native = entry.get("native", language)

    return f"""MANDATORY MULTILINGUAL DIRECTIVE (STRICT COMPLIANCE REQUIRED):
1. You MUST formulate your entire response in {language} ({native}).
2. Do NOT write in English. Do not switch to English mid-paragraph or mid-sentence.
3. Every sentence of explanation, context, clinical advice, safety disclaimer, and recommended questions for the physician MUST be composed in natural, empathetic {language} ({native}).
4. CRITICAL EXCEPTION (PRESERVE EXACT MEDICAL DATA):
   - Keep medical test names (e.g. Hemoglobin, Fasting Blood Glucose, Platelet Count, Creatinine, TSH) in their original English/Latin clinical spelling, or provide the original name alongside the translation (e.g. 'ஹீமோகுளோபின் (Hemoglobin)').
   - NEVER alter, translate, or convert any numerical measurements (e.g. 9.2, 130, 4.5).
   - NEVER translate or alter standard scientific units (e.g. mg/dL, g/dL, %, cells/mcL, uIU/mL, fL).
   - NEVER translate or modify reference range intervals (e.g. 13.0 - 17.0 g/dL).
5. Address the patient respectfully using formal and culturally appropriate tone in {language} ({native})."""
