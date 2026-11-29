import os
import pandas as pd
from typing import Tuple, List, Dict, Any
from services.gemini_vision_service import get_gemini_api_key
from services.multilingual_service import get_language_directive, get_language_native_name, LANGUAGE_REGISTRY

SYSTEM_INSTRUCTION = """You are MediExplain AI, a clinical decision-support and patient health literacy explainer.
Your mission is to translate complex laboratory report values into clear, calm, and reassuring educational explanations.

CRITICAL MEDICAL SAFETY GUARDRAILS (STRICT COMPLIANCE REQUIRED):
1. NO DIAGNOSIS: Under NO circumstances should you state or imply that the patient has a specific medical condition or disease (e.g. NEVER say "You have diabetes", "This indicates anemia", or "You suffer from kidney failure").
2. NO PRESCRIPTIONS OR DOSAGES: Do not mention, prescribe, adjust, or recommend any pharmaceutical medications, dosages, or drug treatments.
3. NO FABRICATION: Do not invent lab values, normal ranges, or medical sources. Cite only the retrieved reference context notes provided.
4. RANGE CONTEXT: Compare values solely against the laboratory's stated reference interval. Clarify that mild elevations or reductions can occur due to hydration, diet, exercise, stress, circadian rhythm, or assay differences.
5. RECOMMEND PROFESSIONAL CONSULTATION: Conclude by encouraging the user to discuss these findings with their treating physician, and mention specific constructive questions they can ask.
"""

def explain_report(df: pd.DataFrame, context: str, language: str) -> Tuple[str, str]:
    """
    Generates an educational, context-aware, safety-guardrailed clinical explanation
    of laboratory results strictly formulated in the patient's selected language.
    """
    key = get_gemini_api_key()
    rows = df.to_dict(orient="records") if df is not None and not df.empty else []
    target_lang = language if (language and language != "Auto") else "English"
    native_label = get_language_native_name(target_lang)

    if key:
        models_to_try = [
            os.getenv("GEMINI_MODEL", "").strip(),
            "gemini-2.5-flash",
            "gemini-2.0-flash",
            "gemini-1.5-flash",
            "gemini-1.5-pro",
            "gemini-2.5-flash-lite",
            "gemini-3.1-flash-lite",
            "gemini-3.6-flash",
            "gemini-3.8-flash"
        ]
        seen = set()
        model_list = [m for m in models_to_try if m and not (m in seen or seen.add(m))]

        prompt = _build_prompt(rows, context, target_lang)
        last_error = None

        for model_name in model_list:
            try:
                from google import genai
                client = genai.Client(api_key=key)
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt
                )
                if response and response.text:
                    return response.text, f"Google Gemini ({model_name}) · {native_label}"
            except Exception as e:
                last_error = e
                continue

        # If all tried models failed
        err_msg = f"Gemini API generation failed ({last_error}). Providing localized RAG synthesis in {native_label}."
        return f"> ⚠️ **Generation Notice:** {err_msg}\n\n{_local_fallback(rows, target_lang, context)}", f"Local RAG Engine ({native_label} Fallback)"

    # Graceful degradation when GEMINI_API_KEY is not configured
    return (
        f"> ℹ️ **Language Mode:** {native_label} (Local RAG Synthesis · Gemini API Key Not Configured)\n\n"
        f"{_local_fallback(rows, target_lang, context)}",
        f"Local Medical RAG Engine ({native_label})"
    )

def _build_prompt(rows: list, context: str, language: str) -> str:
    lang_directive = get_language_directive(language)

    return f"""{SYSTEM_INSTRUCTION}

{lang_directive}

DOCUMENTED LABORATORY RESULTS:
{rows}

RETRIEVED MEDICAL REFERENCE CONTEXT:
{context}

Please structure your response with the following clear markdown sections (write all headings and explanations in {language}):
### 1. 📋 Summary of Extracted Parameters
(Provide a gentle high-level summary of what panels were tested without giving a diagnosis)

### 2. 🔬 Detailed Parameter Explanations
(For each abnormal or key parameter, explain in simple words: What it measures, How the observed value relates to the report's reference interval, and common non-disease physiological factors that affect it. Keep the test name and numerical value intact.)

### 3. 🛡️ Clinical Context & Safety Considerations
(Emphasize that reference intervals represent 95% of a healthy population and that clinical correlation with a physician is mandatory)

### 4. 💬 Recommended Questions for Your Doctor
(Provide 3 thoughtful, constructive questions the patient can ask their physician during their next visit)
"""

def _local_fallback(rows: list, language: str, context: str) -> str:
    if language.startswith("Tamil") or "தமிழ்" in language:
        lines = [
            "### 📋 மருத்துவ ஆய்வக அறிக்கை பகுப்பாய்வு (கல்வி வழிகாட்டி)",
            "இந்த விளக்கம் உங்கள் மருத்துவ அறிக்கையை எளிதாகப் புரிந்து கொள்ள உதவும் ஒரு கல்வி வழிகாட்டி மட்டுமே; **இது மருத்துவ நோயறிதல் அல்ல**.\n",
            "#### 🔬 பிரித்தெடுக்கப்பட்ட பரிசோதனை முடிவுகள்:"
        ]
        for r in rows:
            name = r.get('test_name', 'பரிசோதனை')
            val = r.get('value', 'குறிப்பிடப்படவில்லை')
            unit = r.get('unit', '')
            ref = r.get('reference_range', 'தெரியவில்லை')
            status = r.get('status', 'தீர்மானிக்க முடியாது')

            status_tag = "வரம்பிற்குள் உள்ளது (Normal)"
            if "Above" in status: status_tag = "⚠️ அறிக்கையின் வரம்பிற்கு மேல் (Above Range)"
            elif "Below" in status: status_tag = "⚠️ அறிக்கையின் வரம்பிற்கு கீழ் (Below Range)"

            lines.append(f"- **{name}**: அளவீடு **{val} {unit}** (அறிக்கையின் குறிப்பு வரம்பு: `{ref}`) — நிலை: **{status_tag}**")

        lines.extend([
            "\n#### 🛡️ மருத்துவ பாதுகாப்பு வழிகாட்டுதல்:",
            "- ஆய்வக வரம்புகள் நபர் வயது, பாலினம், பரிசோதனை முறை மற்றும் நீரேற்ற நிலையைப் பொறுத்து மாறுபடும்.",
            "- ஒரு பரிசோதனை முடிவு இயல்பு வரம்பிற்கு வெளியே இருப்பது தானாகவே ஒரு நோயைக் குறிக்காது.",
            "- மருந்துகளையோ வாழ்க்கை முறையையோ மாற்றுவதற்கு முன் உங்கள் மருத்துவரிடம் ஆலோசனை பெறவும்.\n",
            "#### 💬 உங்கள் மருத்துவரிடம் கேட்க வேண்டிய கேள்விகள்:",
            "1. இந்த அளவீட்டு மாறுபாடுகள் எனது தற்போதைய அறிகுறிகளுடன் தொடர்புடையவையா?",
            "2. இந்த பரிசோதனையை மீண்டும் செய்ய வேண்டுமா அல்லது கூடுதல் சோதனைகள் தேவையா?",
            "3. எனது உணவு முறை அல்லது வாழ்க்கை முறையில் ஏதேனும் மாற்றம் தேவையா?"
        ])
    elif language.startswith("Hindi") or "हिन्दी" in language:
        lines = [
            "### 📋 नैदानिक प्रयोगशाला रिपोर्ट अवलोकन (शैक्षिक मार्गदर्शिका)",
            "यह सारांश आपकी चिकित्सा रिपोर्ट को आसानी से समझने के लिए एक शैक्षिक मार्गदर्शिका है; **यह कोई चिकित्सीय निदान या उपचार सलाह नहीं है**।\n",
            "#### 🔬 निकाले गए परीक्षण परिणाम:"
        ]
        for r in rows:
            name = r.get('test_name', 'परीक्षण')
            val = r.get('value', 'उपलब्ध नहीं')
            unit = r.get('unit', '')
            ref = r.get('reference_range', 'अज्ञात')
            status = r.get('status', 'अनिर्धारित')

            status_tag = "🟢 सामान्य सीमा के भीतर (Normal)"
            if "Above" in status: status_tag = "🔴 रिपोर्ट सीमा से अधिक (Above Range)"
            elif "Below" in status: status_tag = "🟡 रिपोर्ट सीमा से कम (Below Range)"

            lines.append(f"- **{name}**: मापा गया मान **{val} {unit}** (संदर्भ सीमा: `{ref}`) — स्थिति: **{status_tag}**")

        lines.extend([
            "\n#### 🛡️ नैदानिक सुरक्षा एवं विचारणीय बिंदु:",
            "- प्रयोगशाला संदर्भ सीमाएँ आयु, लिंग, परीक्षण विधि और जलयोजन (hydration) स्तर के आधार पर भिन्न हो सकती हैं।",
            "- किसी एकल परीक्षण का सीमा से बाहर होना स्वतः किसी बीमारी का प्रमाण नहीं है।",
            "- किसी भी दवा या जीवनशैली में बदलाव करने से पूर्व अपने चिकित्सक से परामर्श अवश्य लें।\n",
            "#### 💬 अपने डॉक्टर से पूछने योग्य प्रश्न:",
            "1. क्या ये परीक्षण परिणाम मेरे वर्तमान लक्षणों से संबंधित हैं?",
            "2. क्या इस परीक्षण को कुछ हफ्तों बाद दोहराने की आवश्यकता है?",
            "3. क्या मेरी वर्तमान दवाओं या आहार का इन परिणामों पर कोई प्रभाव पड़ा है?"
        ])
    else:
        lines = [
            "### 📋 Comprehensive Clinical Parameter Overview (Educational Guide)",
            "This summary provides plain-language educational context based on verified medical reference standards. **It is not a clinical diagnosis or treatment prescription.**\n",
            "#### 🔬 Structured Test Analysis:"
        ]
        for r in rows:
            name = r.get('test_name', 'Test')
            val = r.get('value', 'N/A')
            unit = r.get('unit', '')
            ref = r.get('reference_range', 'Not detected')
            status = r.get('status', 'Unable to Determine')

            badge = "🟢 Within Stated Range"
            if "Above" in status: badge = "🔴 Above Report Range"
            elif "Below" in status: badge = "🟡 Below Report Range"
            elif "Unable" in status: badge = "⚪ Range Not Detected"

            lines.append(f"- **{name}**: Measured Value **{val} {unit}** | Lab Reference Interval: `{ref}` — **{badge}**")

        lines.extend([
            "\n#### 💡 Clinical Context & Physiological Variation:",
            "- Laboratory reference intervals represent 95% of a healthy reference population; modest variations frequently stem from hydration, recent dietary intake, sleep cycle, physical activity, or specimen timing.",
            "- An isolated abnormal metric does not establish clinical disease and must be correlated with your overall health history, medications, and physical examination.\n",
            "#### 💬 Recommended Questions to Ask Your Doctor:",
            "1. *Do these findings correlate with my physical symptoms or reason for testing?*",
            "2. *Are any repeated tests or complementary biomarker assessments recommended?*",
            "3. *Could any of my current medications, supplements, or dietary habits have influenced these numbers?*"
        ])

    if context and context.strip():
        lines.append("\n---\n#### 📚 Retrieved Clinical References Used:")
        for block in context.split("REFERENCE:"):
            if block.strip():
                first_line = block.strip().split("\n")[0]
                lines.append(f"- *{first_line}*")

    return "\n\n".join(lines)
