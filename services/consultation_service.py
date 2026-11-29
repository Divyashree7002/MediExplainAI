import os
import re
import pandas as pd
from io import BytesIO
from datetime import datetime
from typing import Dict, Any, List
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm

from services.multilingual_service import get_language_directive, get_language_native_name, LANGUAGE_REGISTRY
from services.gemini_vision_service import get_gemini_api_key

def generate_consultation_guide(df: pd.DataFrame, filename: str, language: str = "English") -> Dict[str, Any]:
    """
    Generates structured preparation materials for a physician appointment based on laboratory report metrics.
    Supports all 24+ languages with exact preservation of test names, numerical values, and reference ranges.
    """
    target_lang = language or "English"
    if target_lang == "Auto" or target_lang.startswith("Auto"):
        target_lang = "English"

    native_name = get_language_native_name(target_lang)

    outside_df = df[df["status"].isin(["Below Report Range", "Above Report Range"])] if df is not None and not df.empty else pd.DataFrame()
    missing_ranges = df[df["status"] == "Unable to Determine"] if df is not None and not df.empty else pd.DataFrame()

    discussion_tests = []
    if not outside_df.empty:
        for _, r in outside_df.iterrows():
            name = r.get("test_name", "Test")
            val = r.get("value", "")
            unit = r.get("unit", "")
            stat = r.get("status", "")
            discussion_tests.append(f"{name} ({val} {unit} — {stat})")

    # 1. Attempt AI synthesis via Gemini for requested language
    api_key = get_gemini_api_key()
    if api_key and (target_lang != "English" or os.getenv("USE_AI_FOR_CONSULTATION", "1") == "1"):
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=api_key)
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

            test_details = []
            for _, r in df.iterrows():
                test_details.append(f"- {r.get('test_name')}: {r.get('value')} {r.get('unit','')} (Ref: {r.get('reference_range')}, Status: {r.get('status')})")
            test_str = "\n".join(test_details)

            lang_directive = get_language_directive(target_lang)
            prompt = f"""You are MediExplain AI's clinical appointment preparation assistant.
Generate 4-5 prioritized, highly respectful questions for a patient to ask their doctor based on these lab findings.

{lang_directive}

LABORATORY FINDINGS:
{test_str}

CRITICAL RULES:
1. STRICT PRESERVATION: Keep test names (e.g. Hemoglobin, Glucose), numbers, and units intact.
2. Formulate 4-5 questions in {native_name} ({target_lang}) that empower the patient to understand their results without self-diagnosing.
3. Return ONLY a JSON list of question strings, e.g. ["Question 1", "Question 2", "Question 3"]
"""
            for model_name in model_list:
                try:
                    resp = client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            temperature=0.2
                        )
                    )
                    if resp and resp.text:
                        clean_j = re.sub(r"^```(?:json)?\s*", "", resp.text.strip(), flags=re.I)
                        clean_j = re.sub(r"\s*```$", "", clean_j)
                        import json
                        ai_questions = json.loads(clean_j)
                        if isinstance(ai_questions, list) and len(ai_questions) > 0:
                            return {
                                "report_name": filename,
                                "abnormal_count": len(outside_df),
                                "discussion_tests": discussion_tests[:6],
                                "prioritized_questions": ai_questions[:5],
                                "clarification_items": [],
                                "language_used": target_lang,
                                "language_native": native_name
                            }
                except Exception:
                    continue
        except Exception:
            pass

    # 2. Local Fallback generation
    questions = []
    is_tamil = target_lang == "Tamil" or target_lang.startswith("Tamil")
    is_hindi = target_lang == "Hindi" or target_lang.startswith("Hindi")

    if not outside_df.empty:
        for _, r in outside_df.iterrows():
            name = r.get("test_name", "Test")
            val = r.get("value", "")
            unit = r.get("unit", "")
            stat = r.get("status", "")
            ref = r.get("reference_range", "")

            if is_tamil:
                direction = "அதிகமாக" if "Above" in stat else "குறைவாக"
                questions.append(
                    f"எனது **{name}** அளவு {val} {unit} ஆக உள்ளது, இது இயல்பான வரம்பை ({ref}) விட {direction} உள்ளது. எனது உணவு அல்லது தற்போதைய அறிகுறிகள் இதற்குக் காரணமா?"
                )
                questions.append(
                    f"இந்த **{name}** பரிசோதனையை சில வாரங்களில் மீண்டும் செய்து கண்காணிக்க வேண்டுமா?"
                )
            elif is_hindi:
                direction = "अधिक" if "Above" in stat else "कम"
                questions.append(
                    f"मेरा **{name}** स्तर {val} {unit} है, जो सामान्य सीमा ({ref}) से {direction} है। क्या यह मेरी जीवनशैली या खान-पान से संबंधित हो सकता है?"
                )
                questions.append(
                    f"क्या मुझे कुछ हफ्तों बाद **{name}** जांच दोबारा करवानी चाहिए?"
                )
            else:
                direction = "elevated" if "Above" in stat else "lower than the reference interval"
                questions.append(
                    f"My **{name}** is {val} {unit}, which is {direction} (reference: {ref}). Could this be related to my recent lifestyle, hydration, or current symptoms?"
                )
                questions.append(
                    f"Do we need to repeat the **{name}** test in a few weeks to monitor the trend, or should we consider complementary tests?"
                )
    else:
        if is_tamil:
            questions.append("இந்த அறிக்கையில் உள்ள அனைத்து பரிசோதனைகளும் இயல்பான வரம்பிற்குள் உள்ளன. எனது வயது மற்றும் ஆரோக்கியத்திற்கு வழக்கமான சோதனைகளை எப்போது செய்ய வேண்டும்?")
            questions.append("இந்த அறிக்கையின் அடிப்படையில் நான் பின்பற்ற வேண்டிய உணவு அல்லது வாழ்க்கை முறை ஆலோசனைகள் என்ன?")
        elif is_hindi:
            questions.append("इस रिपोर्ट के सभी परिणाम सामान्य सीमा के भीतर हैं। मेरी उम्र के अनुसार मुझे नियमित जांच कितने समय बाद करवानी चाहिए?")
            questions.append("क्या इस रिपोर्ट के आधार पर आप कोई विशेष आहार या जीवनशैली बदलाव की सलाह देंगे?")
        else:
            questions.append("All extracted parameters in this report were within the printed reference intervals. How often do you recommend routine laboratory monitoring for my age and health profile?")
            questions.append("Are there any specific dietary, activity, or lifestyle habits you recommend based on this profile?")

    if is_tamil:
        questions.append("நான் தற்போது உட்கொள்ளும் வைட்டமின்கள் அல்லது மருந்துகள் இந்த ஆய்வக முடிவுகளை பாதித்திருக்க வாய்ப்பு உள்ளதா?")
    elif is_hindi:
        questions.append("क्या मेरे द्वारा ली जा रही किसी दवा या सप्लीमेंट का इन जांच परिणामों पर कोई प्रभाव पड़ा हो सकता है?")
    else:
        questions.append("Could any of my current over-the-counter vitamins, medications, or supplements have influenced these laboratory values?")

    clarification_items = []
    if not missing_ranges.empty:
        for _, r in missing_ranges.iterrows():
            clarification_items.append(f"{r.get('test_name')}: Value was {r.get('value')} {r.get('unit','')}, but no reference interval was detected on the report sheet.")

    return {
        "report_name": filename,
        "abnormal_count": len(outside_df),
        "discussion_tests": discussion_tests[:6],
        "prioritized_questions": questions[:5],
        "clarification_items": clarification_items[:4],
        "language_used": target_lang,
        "language_native": native_name
    }

def make_consultation_pdf(guide: Dict[str, Any]) -> bytes:
    """
    Generates a printable 1-page physician appointment discussion sheet in PDF format.
    Handles Unicode characters safely to prevent encoding crashes.
    """
    out = BytesIO()
    doc = SimpleDocTemplate(out, pagesize=A4, rightMargin=14*mm, leftMargin=14*mm, topMargin=14*mm, bottomMargin=14*mm)
    styles = getSampleStyleSheet()

    title_s = ParagraphStyle('TitleS', parent=styles['Heading1'], fontName='Helvetica-Bold', fontSize=16, textColor=colors.HexColor('#0d9488'), spaceAfter=2)
    sub_s = ParagraphStyle('SubS', parent=styles['Normal'], fontSize=8.5, textColor=colors.HexColor('#475569'), spaceAfter=8)
    h2_s = ParagraphStyle('H2S', parent=styles['Heading2'], fontName='Helvetica-Bold', fontSize=11, textColor=colors.HexColor('#0f766e'), spaceBefore=8, spaceAfter=4)
    item_s = ParagraphStyle('ItemS', parent=styles['BodyText'], fontSize=8.5, leading=12, textColor=colors.HexColor('#1e293b'))
    disc_s = ParagraphStyle('DiscS', parent=styles['Italic'], fontSize=7.5, leading=10, textColor=colors.HexColor('#991b1b'))

    def safe_text(txt: str) -> str:
        """Sanitizes text for Helvetica font, escaping XML entities and converting non-Latin-1 chars."""
        if not txt:
            return ""
        s = str(txt).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        # Replace non-latin-1 characters with unicode escape or closest ascii to avoid crash in standard Helvetica
        try:
            s.encode('latin-1')
            return s
        except UnicodeEncodeError:
            return s.encode('ascii', 'xmlcharrefreplace').decode('ascii')

    story = [
        Paragraph("MediExplain AI — Doctor Consultation Discussion Sheet", title_s),
        Paragraph(f"Personalized Appointment Preparation for: {safe_text(guide.get('report_name', 'Laboratory Report'))} · Date: {datetime.now().strftime('%Y-%m-%d')}", sub_s),
        HRFlowable(width="100%", thickness=1.5, color=colors.HexColor('#0d9488'), spaceBefore=2, spaceAfter=8)
    ]

    # Section 1: Parameters to discuss
    story.append(Paragraph("1. Laboratory Parameters Flagged for Clinician Review", h2_s))
    tests = guide.get("discussion_tests", [])
    if tests:
        t_data = [[Paragraph(f"• <b>{safe_text(t)}</b>", item_s)] for t in tests]
    else:
        t_data = [[Paragraph("• All extracted parameters were within the report's printed biological reference intervals.", item_s)]]
    
    t_table = Table(t_data, colWidths=[180*mm])
    t_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#f0fdfa')),
        ('BOX', (0,0), (-1,-1), 0.5, colors.HexColor('#ccfbf1')),
        ('TOPPADDING', (0,0), (-1,-1), 3),
        ('BOTTOMPADDING', (0,0), (-1,-1), 3),
    ]))
    story.append(t_table)
    story.append(Spacer(1, 8))

    # Section 2: Questions for Doctor
    story.append(Paragraph("2. Prioritized Questions to Ask Your Doctor", h2_s))
    q_data = [[Paragraph(f"<b>Q{idx}:</b> {safe_text(q)}", item_s)] for idx, q in enumerate(guide.get("prioritized_questions", []), start=1)]
    q_table = Table(q_data, colWidths=[180*mm])
    q_table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#ffffff')),
        ('BOX', (0,0), (-1,-1), 0.5, colors.HexColor('#cbd5e1')),
        ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor('#f1f5f9')),
        ('TOPPADDING', (0,0), (-1,-1), 4),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
    ]))
    story.append(q_table)
    story.append(Spacer(1, 8))

    # Section 3: Notes space for patient
    story.append(Paragraph("3. Personal Notes & Doctor's Recommendations", h2_s))
    notes_data = [
        [Paragraph("<b>Current Symptoms / Reason for Testing:</b>", item_s)],
        [Spacer(1, 14)],
        [Paragraph("<b>Doctor's Advised Next Steps / Follow-up:</b>", item_s)],
        [Spacer(1, 14)]
    ]
    n_table = Table(notes_data, colWidths=[180*mm])
    n_table.setStyle(TableStyle([
        ('BOX', (0,0), (-1,-1), 0.5, colors.HexColor('#cbd5e1')),
        ('TOPPADDING', (0,0), (-1,-1), 2),
        ('BOTTOMPADDING', (0,0), (-1,-1), 2),
    ]))
    story.append(n_table)
    story.append(Spacer(1, 10))

    # Disclaimer
    story.append(Paragraph(
        "<b>CLINICAL DISCLAIMER:</b> This preparation sheet was generated for patient-physician dialogue and health literacy. "
        "It is NOT a medical diagnosis or treatment directive. Always rely on the clinical evaluation of your licensed healthcare provider.",
        disc_s
    ))

    doc.build(story)
    return out.getvalue()
