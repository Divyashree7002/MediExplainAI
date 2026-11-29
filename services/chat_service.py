import os
import re
import pandas as pd
from typing import List, Dict, Any, Tuple
from services.rag_service import retrieve_context
from services.multilingual_service import detect_language, LANGUAGE_REGISTRY, get_language_directive, get_language_native_name
from services.gemini_vision_service import get_gemini_api_key

CHAT_SYSTEM_INSTRUCTION = """You are MediExplain AI, an empathetic, highly knowledgeable, and strictly guardrailed clinical laboratory literacy assistant.
Your goal is to help patients understand their medical laboratory reports, biomarker definitions, and biological reference ranges in simple, reassuring language.

CRITICAL CLINICAL SAFETY GUARDRAILS (ABSOLUTE COMPLIANCE REQUIRED):
1. STRICTLY NO DIAGNOSIS: Under NO circumstances should you state or imply that the patient has a specific medical disease or illness (e.g., never say "You have anemia", "This indicates diabetes", "You have kidney disease").
2. NO PRESCRIPTIONS OR DOSAGE CHANGES: Never recommend, adjust, prescribe, or suggest changing any medication, pharmaceutical therapy, or dosages.
3. GROUNDED MEDICAL REASONING: Ground all factual medical claims in the provided laboratory report context and retrieved clinical reference documentation.
4. RANGE CONTEXTUALIZATION: Compare patient values exclusively against the report's printed biological reference interval. Explain that biological ranges represent 95% of a healthy population and that mild variations commonly stem from hydration, diet, exercise, stress, sleep, or laboratory assay differences.
5. PRESERVE VALUES & UNITS: Always preserve the exact numerical measurements, ranges, and standard medical units (e.g., mg/dL, g/dL, cells/mcL, uIU/mL, %, fL) accurately without translating the unit names.
6. MANDATORY CLINICIAN CONSULTATION: Conclude by encouraging the user to discuss their questions with their treating physician, offering constructive questions they can ask.
7. EMERGENCY GUIDANCE: If the user describes acute severe symptoms (e.g., acute chest pain, shortness of breath, sudden numbness, severe hemorrhage), immediately instruct them to seek emergency local medical care (such as calling 112 / 911 / 108).
"""

def generate_chat_response(
    user_query: str,
    active_df: pd.DataFrame,
    chat_history: List[Dict[str, str]],
    language: str = "Auto"
) -> Tuple[str, List[Dict[str, str]], str]:
    """
    Generates a context-aware, multilingual, RAG-grounded response to patient questions.
    Returns: (response_text, sources_list, generation_mode)
    """
    if not user_query or not user_query.strip():
        return "Please ask a question regarding your laboratory report.", [], "Input Validation"

    # 1. Resolve Target Language (Auto-detect or manual override)
    target_language = language
    if language == "Auto" or language.startswith("Auto"):
        target_language = detect_language(user_query)
    elif language not in LANGUAGE_REGISTRY:
        target_language = "English"

    native_label = get_language_native_name(target_language)

    # 2. Check for Immediate Medical Emergency Keywords (Multilingual)
    emergency_pattern = (
        r"(chest\s*pain|heart\s*attack|can'?t\s*breathe|cannot\s*breathe|severe\s*bleeding|stroke|unconscious|fainted|head\s*trauma|"
        r"நெஞ்சு\s*வலி|மாரடைப்பு|மூச்சுத்\s*திணறல்|மயக்கம்|"
        r"सीने\s*में\s*(?:तेज\s*)?दर्द|हार्ट\s*अटैक|सांस\s*नहीं|बेहोश|"
        r"ఛాతీ\s*నొప్పి|గుండెపోటు|శ్వాస\s*ఆడటం\s*లేదు|"
        r"dolor\s*de\s*pecho|ataque\s*al\s*coraz[oó]n|no\s*puedo\s*respirar|dificultad\s*para\s*respirar|"
        r"douleur\s*thoracique|crise\s*cardiaque|peine\s*[aà]\s*respirer|"
        r"brustschmerz|herzinfarkt|keine\s*luft)"
    )
    if re.search(emergency_pattern, user_query, re.I):
        emergency_msg = _get_emergency_guidance(target_language)
        return emergency_msg, [], "Safety Emergency Interceptor"

    # 3. Format Patient Lab Report Context
    report_context = "No specific laboratory report is currently loaded in active session."
    if active_df is not None and not active_df.empty:
        rows = active_df.to_dict(orient="records")
        outside_count = int(active_df["status"].isin(["Below Report Range", "Above Report Range"]).sum()) if "status" in active_df.columns else 0
        report_context = (
            f"PATIENT'S ACTIVE LABORATORY REPORT DATA:\n"
            f"Total parameters: {len(active_df)}. Parameters outside reference interval: {outside_count}.\n"
            f"Results ledger: {rows}"
        )

    # 4. Retrieve Grounded Clinical Reference Context (RAG)
    temp_query_df = pd.DataFrame([{"test_name": user_query}])
    rag_context, sources = retrieve_context(temp_query_df, top_k=4)

    # 5. Check for Google Gemini API
    key = get_gemini_api_key()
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
        seen_models = set()
        unique_models = [m for m in models_to_try if m and not (m in seen_models or seen_models.add(m))]

        # Format conversation history
        conv_str = ""
        for msg in chat_history[-8:]:
            role_label = "Patient" if msg.get("role") == "user" else "MediExplain AI"
            conv_str += f"{role_label}: {msg.get('content', '')}\n"

        lang_directive = get_language_directive(target_language)

        prompt = f"""{CHAT_SYSTEM_INSTRUCTION}

{lang_directive}

ACTIVE PATIENT REPORT CONTEXT:
{report_context}

RETRIEVED CLINICAL KNOWLEDGE (RAG):
{rag_context}

RECENT CONVERSATION HISTORY:
{conv_str}

PATIENT'S QUESTION:
{user_query}

Formulate a calm, empathetic, and clear explanation answering the patient's specific question completely in {target_language} ({native_label})."""

        for model_name in unique_models:
            try:
                from google import genai
                client = genai.Client(api_key=key)
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt
                )
                if response and response.text:
                    return response.text, sources, f"Google Gemini ({model_name}) · {native_label}"
            except Exception:
                continue

    # 6. Comprehensive Multilingual Local RAG Fallback (Deterministic & Safe)
    fallback_text = _multilingual_local_fallback(user_query, active_df, rag_context, target_language, sources)
    notice = f"> ℹ️ **Language Mode:** {native_label}\n\n" if target_language != "English" else ""
    mode_info = f"Local Clinical RAG Engine ({native_label})"
    if key:
        mode_info += " · Offline Fallback"

    return f"{notice}{fallback_text}", sources, mode_info

def _get_emergency_guidance(language: str) -> str:
    """Returns immediate emergency redirection in the target language."""
    if language == "Tamil" or language.startswith("Tamil"):
        return (
            "🚨 **அவசர மருத்துவ எச்சரிக்கை:** நீங்கள் குறிப்பிட்டுள்ள அறிகுறிகள் தீவிரமான அவசரநிலையைக் குறிக்கலாம். "
            "தயவுசெய்து உடனடியாக அருகிலுள்ள அவசர சிகிச்சைப் பிரிவை (Emergency Room) அணுகவும் அல்லது அவசர உதவி எண்ணை (108 / 112) அழைக்கவும். "
            "இணையதள ஆலோசனையை நம்பி அவசர சிகிச்சையைத் தாமதப்படுத்தாதீர்கள்."
        )
    elif language == "Hindi" or language.startswith("Hindi"):
        return (
            "🚨 **आपातकालीन चिकित्सा सूचना:** आपके द्वारा बताए गए लक्षण गंभीर आपातकालीन स्थिति का संकेत हो सकते हैं। "
            "कृपया तुरंत निकटतम आपातकालीन अस्पताल जाएँ या आपातकालीन नंबर (112 / 108) पर कॉल करें। "
            "आपातकालीन स्थिति में ऑनलाइन जानकारी पर निर्भर न रहें।"
        )
    elif language == "Telugu":
        return (
            "🚨 **అత్యవసర వైద్య హెచ్చరిక:** మీరు పేర్కొన్న లక్షణాలు అత్యవసర పరిస్థితిని సూచించవచ్చు. "
            "దయచేసి వెంటనే సమీపంలోని అత్యవసర విభాగానికి వెళ్లండి లేదా అత్యవసర నంబర్‌కు (108 / 112) కాల్ చేయండి."
        )
    elif language == "Spanish":
        return (
            "🚨 **AVISO MÉDICO DE EMERGENCIA:** Los síntomas que describe pueden indicar una emergencia médica inmediata. "
            "Por favor, acuda a la sala de emergencias más cercana o llame a los servicios de emergencia (911 / 112) de inmediato."
        )
    else:
        return (
            "🚨 **IMMEDIATE MEDICAL EMERGENCY WARNING:** The symptoms you described may indicate an acute medical emergency. "
            "Please call local emergency services immediately (911, 112, or 108) or proceed to the nearest hospital emergency department. "
            "Do not delay urgent care to read online information."
        )

def _multilingual_local_fallback(
    query: str,
    df: pd.DataFrame,
    rag_context: str,
    language: str,
    sources: List[Dict[str, str]]
) -> str:
    """
    Intelligent local multilingual fallback engine that comprehensively handles:
    1. Abnormal parameter requests ("Explain abnormal results", "Why is my X low/high?")
    2. Specific parameter definitions ("What does hemoglobin measure?")
    3. Complete report summaries
    4. Doctor discussion questions
    Generates structured, reassuring educational content in the user's selected language.
    """
    q_low = query.lower()

    # Check for abnormal results queries
    is_abnormal_query = any(w in q_low for w in ["abnormal", "out of range", "high", "low", "outside", "concerning", "flagged"])
    is_doctor_query = any(w in q_low for w in ["question", "doctor", "ask", "physician", "appointment"])
    is_summary_query = any(w in q_low for w in ["summary", "explain my report", "overview", "all results"])

    # Match specific test parameter in user query
    matched_test = None
    if df is not None and not df.empty:
        for _, r in df.iterrows():
            t_name = str(r.get("test_name", "")).lower()
            if t_name and (t_name in q_low or any(w in q_low for w in t_name.split() if len(w) > 3)):
                matched_test = r
                break

    # Separate parameters if report is loaded
    outside_tests = []
    within_tests = []
    if df is not None and not df.empty and "status" in df.columns:
        outside_tests = df[df["status"].isin(["Below Report Range", "Above Report Range"])].to_dict(orient="records")
        within_tests = df[df["status"] == "Within Report Range"].to_dict(orient="records")

    # Render Local Response Based on Language
    if language == "Tamil":
        return _render_tamil_response(query, matched_test, outside_tests, within_tests, rag_context, is_abnormal_query, is_doctor_query)
    elif language == "Hindi":
        return _render_hindi_response(query, matched_test, outside_tests, within_tests, rag_context, is_abnormal_query, is_doctor_query)
    elif language == "Telugu":
        return _render_telugu_response(query, matched_test, outside_tests, within_tests, rag_context, is_abnormal_query, is_doctor_query)
    elif language == "Spanish":
        return _render_spanish_response(query, matched_test, outside_tests, within_tests, rag_context, is_abnormal_query, is_doctor_query)
    else:
        return _render_english_response(query, matched_test, outside_tests, within_tests, rag_context, is_abnormal_query, is_doctor_query)

def _render_english_response(query, matched_test, outside_tests, within_tests, rag_context, is_abnormal, is_doctor):
    lines = []
    if matched_test is not None:
        lines.append(f"### Understanding Your **{matched_test.get('test_name')}** Result\n")
        lines.append(f"- **Observed Value:** `{matched_test.get('value')} {matched_test.get('unit','')}`")
        lines.append(f"- **Report Biological Reference Interval:** `{matched_test.get('reference_range','Not stated')}`")
        lines.append(f"- **Status Flag:** **{matched_test.get('status','Unable to Determine')}**\n")
        lines.append(
            "This parameter measures specific physiological activity in your blood or biological fluid sample. "
            "A result outside the standard interval does NOT establish a medical diagnosis on its own. "
            "Common non-disease factors that cause mild fluctuations include hydration status, recent dietary intake, exercise, sleep quality, and normal circadian rhythm."
        )
    elif is_abnormal and outside_tests:
        lines.append("### Parameters Outside Reference Interval in Your Report\n")
        lines.append(f"Your uploaded report has **{len(outside_tests)} parameters** flagged outside the laboratory's printed reference range:\n")
        for t in outside_tests:
            lines.append(f"- **{t.get('test_name')}**: Measured `{t.get('value')} {t.get('unit','')}` | Reference: `{t.get('reference_range')}` — **{t.get('status')}**")
        lines.append("\n**Clinical Perspective:** Modest elevations or reductions frequently represent temporary physiological adaptation rather than disease. Share these specific values with your doctor to interpret them in the context of your complete health history.")
    elif is_doctor:
        lines.append("### Recommended Questions for Your Doctor\n")
        lines.append("Here are constructive, prioritized questions you can discuss during your next appointment:")
        lines.append("1. *Do these laboratory observations correlate with my current symptoms or reason for testing?*")
        lines.append("2. *Could any of my current medications, supplements, or dietary habits have influenced these numbers?*")
        lines.append("3. *Is a repeat test recommended in 4–8 weeks to observe the baseline trend?*")
        lines.append("4. *Are there any specific lifestyle, hydration, or nutritional adjustments you recommend?*")
    else:
        lines.append(f"### Laboratory Education Overview: *\"{query}\"*\n")
        if outside_tests:
            lines.append(f"In your current report, **{len(outside_tests)} tests** are outside the reference interval and **{len(within_tests)} tests** are within the standard range.")
        lines.append("Laboratory reference intervals represent the expected range for 95% of healthy individuals. Values slightly above or below may still be completely normal for your unique physiology.")

    if rag_context.strip():
        lines.append("\n---\n**📚 Grounded Medical Reference Notes:**")
        for b in rag_context.split("REFERENCE:"):
            if b.strip():
                lines.append(f"• *{b.strip().splitlines()[0]}*")

    lines.append("\n\n🛡️ **Safety Notice:** MediExplain AI provides health literacy information only. It does not diagnose diseases or recommend medication changes.")
    return "\n".join(lines)

def _render_tamil_response(query, matched_test, outside_tests, within_tests, rag_context, is_abnormal, is_doctor):
    lines = []
    if matched_test is not None:
        lines.append(f"### **{matched_test.get('test_name')}** பரிசோதனை விளக்கம்\n")
        lines.append(f"- **அளவிடப்பட்ட மதிப்பு:** `{matched_test.get('value')} {matched_test.get('unit','')}`")
        lines.append(f"- **குறிப்பு வரம்பு:** `{matched_test.get('reference_range','குறிப்பிடப்படவில்லை')}`")
        lines.append(f"- **நிலை:** **{matched_test.get('status')}**\n")
        lines.append("இந்த பரிசோதனை உங்கள் உடலில் உள்ள குறிப்பிட்ட உயிரியல் செயல்பாட்டை அளவிடுகிறது. வரம்பை விட சற்று அதிகமாகவோ குறைவாகவோ இருப்பது தானாகவே ஒரு நோயைக் குறிக்காது. நீர்ச்சத்து, உணவு, தூக்கம் மற்றும் உடல் உழைப்பால் இத்தகைய சிறிய மாறுபாடுகள் ஏற்படலாம்.")
    elif is_abnormal and outside_tests:
        lines.append("### ஆய்வக அறிக்கையில் வரம்பிற்கு வெளியே உள்ள முடிவுகள்\n")
        lines.append(f"உங்கள் அறிக்கையில் **{len(outside_tests)} பரிசோதனைகள்** குறிப்பு வரம்பிற்கு வெளியே உள்ளன:\n")
        for t in outside_tests:
            lines.append(f"- **{t.get('test_name')}**: `{t.get('value')} {t.get('unit','')}` (வரம்பு: `{t.get('reference_range')}`) — **{t.get('status')}**")
        lines.append("\nஇந்த முடிவுகளை உங்கள் மருத்துவரிடம் காண்பித்து ஆலோசிக்கவும்.")
    elif is_doctor:
        lines.append("### உங்கள் மருத்துவரிடம் கேட்க வேண்டிய கேள்விகள்\n")
        lines.append("1. *இந்த பரிசோதனை முடிவுகள் எனது தற்போதைய அறிகுறிகளுடன் தொடர்புடையவையா?*")
        lines.append("2. *நான் உட்கொள்ளும் மருந்துகள் அல்லது உணவுகள் இந்த முடிவுகளில் தாக்கத்தை ஏற்படுத்தியிருக்கலாமா?*")
        lines.append("3. *இந்த பரிசோதனையை சில வாரங்களில் மீண்டும் செய்ய வேண்டுமா?*")
    else:
        lines.append(f"### ஆய்வக அறிக்கை தகவல்: *\"{query}\"*\n")
        lines.append("ஆய்வக வரம்புகள் 95% ஆரோக்கியமான நபர்களின் சராசரி அளவீடுகளாகும். சிறிய அளவீட்டு மாறுபாடுகள் இயல்பான உடலியல் மாற்றங்களால் ஏற்படலாம்.")

    lines.append("\n\n🛡️ **பாதுகாப்பு குறிப்பு:** இது பொதுவான கல்வி விளக்கம் மட்டுமே; மருத்துவ நோயறிதல் அல்ல.")
    return "\n".join(lines)

def _render_hindi_response(query, matched_test, outside_tests, within_tests, rag_context, is_abnormal, is_doctor):
    lines = []
    if matched_test is not None:
        lines.append(f"### **{matched_test.get('test_name')}** परीक्षण का विवरण\n")
        lines.append(f"- **मापा गया मान:** `{matched_test.get('value')} {matched_test.get('unit','')}`")
        lines.append(f"- **सामान्य संदर्भ सीमा:** `{matched_test.get('reference_range','उल्लिखित नहीं')}`")
        lines.append(f"- **स्थिति:** **{matched_test.get('status')}**\n")
        lines.append("यह परीक्षण आपके शरीर में विशिष्ट शारीरिक क्रियाओं को मापता है। संदर्भ सीमा से थोड़ा बाहर होना अपने आप में किसी बीमारी का निदान नहीं है। पानी की कमी, खान-पान, व्यायाम और नींद से भी मान बदल सकते हैं।")
    elif is_abnormal and outside_tests:
        lines.append("### संदर्भ सीमा से बाहर परीक्षण परिणाम\n")
        lines.append(f"आपकी रिपोर्ट में **{len(outside_tests)} परीक्षण** संदर्भ सीमा से बाहर पाए गए हैं:\n")
        for t in outside_tests:
            lines.append(f"- **{t.get('test_name')}**: `{t.get('value')} {t.get('unit','')}` (सीमा: `{t.get('reference_range')}`) — **{t.get('status')}**")
        lines.append("\nकृपया इन परिणामों पर अपने डॉक्टर से चर्चा करें।")
    elif is_doctor:
        lines.append("### डॉक्टर से पूछने के लिए महत्वपूर्ण प्रश्न\n")
        lines.append("1. *क्या ये परिणाम मेरे वर्तमान लक्षणों से संबंधित हैं?*")
        lines.append("2. *क्या मेरी दवाइयों या खान-पान ने इन मानों को प्रभावित किया है?*")
        lines.append("3. *क्या कुछ हफ्तों बाद दोबारा जांच की आवश्यकता है?*")
    else:
        lines.append(f"### लैब रिपोर्ट विवरण: *\"{query}\"*\n")
        lines.append("प्रयोगशाला संदर्भ सीमाएं सामान्य आबादी के औसत पर आधारित होती हैं। थोड़ा ऊपर या नीचे होना सामान्य शारीरिक भिन्नता हो सकती है।")

    lines.append("\n\n🛡️ **सुरक्षा सूचना:** यह केवल शैक्षिक जानकारी है; चिकित्सीय निदान या उपचार सलाह नहीं है।")
    return "\n".join(lines)

def _render_telugu_response(query, matched_test, outside_tests, within_tests, rag_context, is_abnormal, is_doctor):
    lines = []
    if matched_test is not None:
        lines.append(f"### **{matched_test.get('test_name')}** ఫలితాల వివరణ\n")
        lines.append(f"- **కొలిచిన విలువ:** `{matched_test.get('value')} {matched_test.get('unit','')}`")
        lines.append(f"- **రిఫరెన్స్ పరిధి:** `{matched_test.get('reference_range','తెలియదు')}`")
        lines.append(f"- **స్థితి:** **{matched_test.get('status')}**\n")
        lines.append("ఈ పరీక్ష మీ శరీరంలోని నిర్దిష్ట జీవక్రియలను కొలుస్తుంది. పరిధి కంటే కొద్దిగా ఎక్కువ లేదా తక్కువగా ఉండటం వ్యాధిని సూచించదు. నీరు తాగడం, ఆహారం, నిద్ర వంటి అంశాల వల్ల కూడా మార్పులు రావచ్చు.")
    elif is_abnormal and outside_tests:
        lines.append("### రిఫరెన్స్ పరిధి వెలుపల ఉన్న ఫలితాలు\n")
        lines.append(f"మీ రిపోర్టులో **{len(outside_tests)} పరీక్షలు** సాధారణ పరిధి కంటే భిన్నంగా ఉన్నాయి:\n")
        for t in outside_tests:
            lines.append(f"- **{t.get('test_name')}**: `{t.get('value')} {t.get('unit','')}` — **{t.get('status')}**")
    else:
        lines.append(f"### ప్రయోగశాల సమాచారం: *\"{query}\"*\n")
        lines.append("ఈ వివరణ మీ నివేదికను అర్థం చేసుకోవడానికి మాత్రమే ఉపయోగపడుతుంది.")

    lines.append("\n\n🛡️ **భద్రతా సూచన:** ఇది కేవలం విద్యా ప్రయోజనాల కోసం మాత్రమే; వైద్య నిర్ధారణ కాదు.")
    return "\n".join(lines)

def _render_spanish_response(query, matched_test, outside_tests, within_tests, rag_context, is_abnormal, is_doctor):
    lines = []
    if matched_test is not None:
        lines.append(f"### Comprensión de su resultado de **{matched_test.get('test_name')}**\n")
        lines.append(f"- **Valor observado:** `{matched_test.get('value')} {matched_test.get('unit','')}`")
        lines.append(f"- **Intervalo de referencia:** `{matched_test.get('reference_range','No indicado')}`")
        lines.append(f"- **Estado:** **{matched_test.get('status')}**\n")
        lines.append("Este parámetro mide una actividad fisiológica específica en su organismo. Un valor ligeramente fuera del rango normal no constituye por sí solo un diagnóstico médico. Factores como la hidratación, dieta reciente, ejercicio y sueño influyen en estas variaciones.")
    elif is_abnormal and outside_tests:
        lines.append("### Parámetros fuera del intervalo de referencia\n")
        lines.append(f"Su informe contiene **{len(outside_tests)} pruebas** fuera del intervalo de referencia del laboratorio:\n")
        for t in outside_tests:
            lines.append(f"- **{t.get('test_name')}**: `{t.get('value')} {t.get('unit','')}` (Rango: `{t.get('reference_range')}`) — **{t.get('status')}**")
    else:
        lines.append(f"### Información general de laboratorio: *\"{query}\"*\n")
        lines.append("Los intervalos de referencia representan el rango del 95% de la población sana. Siempre consulte a su médico para correlacionar con su historia clínica.")

    lines.append("\n\n🛡️ **Aviso de seguridad:** MediExplain AI proporciona únicamente educación sanitaria y no diagnósticos médicos ni prescripciones.")
    return "\n".join(lines)
