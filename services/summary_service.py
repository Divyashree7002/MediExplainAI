import os
import re
import pandas as pd
from typing import Dict, Any, List, Tuple
from services.rag_service import retrieve_context
from services.multilingual_service import get_language_directive, get_language_native_name, LANGUAGE_REGISTRY
from services.gemini_vision_service import get_gemini_api_key

# Plain language clinical glossary
GLOSSARY = {
    "hemoglobin": "Protein in red blood cells that transports oxygen from your lungs throughout your body.",
    "wbc": "White blood cells that help your immune system defend against infections.",
    "rbc": "Red blood cells that carry oxygen to organs and remove carbon dioxide.",
    "platelet": "Cell fragments that clump together to help blood clot and prevent bleeding.",
    "glucose": "Primary sugar in your bloodstream providing energy for cells, regulated by insulin.",
    "cholesterol": "Waxy, fat-like substance needed to build cells, but excess can accumulate in blood vessels.",
    "hdl": "High-Density Lipoprotein ('good cholesterol') that carries cholesterol back to the liver to be cleared.",
    "ldl": "Low-Density Lipoprotein ('bad cholesterol') that can build up in arterial walls.",
    "triglyceride": "Most common type of fat in your body, storing unused calories for future energy.",
    "creatinine": "Chemical waste product from muscle breakdown, filtered out by healthy kidneys.",
    "tsh": "Thyroid Stimulating Hormone released by the pituitary gland to control metabolic activity."
}

def generate_report_summary(df: pd.DataFrame, language: str) -> Dict[str, Any]:
    """
    Generates a high-level educational summary of all extracted tests, separating normal
    and abnormal results, explaining medical terms in simple language, and grounding with RAG.
    Supports all 24+ languages with exact test names and numerical value preservation.
    """
    if df is None or df.empty:
        return {
            "summary_text": "No laboratory data available to summarize.",
            "within_count": 0,
            "outside_count": 0,
            "terms_explained": []
        }

    target_lang = language or "English"
    if target_lang == "Auto" or target_lang.startswith("Auto"):
        target_lang = "English"

    native_name = get_language_native_name(target_lang)

    within_df = df[df["status"] == "Within Report Range"]
    outside_df = df[df["status"].isin(["Below Report Range", "Above Report Range"])]
    unknown_df = df[df["status"] == "Unable to Determine"]

    # Match glossary terms
    explained_terms = []
    for _, r in df.iterrows():
        t_name = str(r.get("test_name", "")).lower()
        for term, definition in GLOSSARY.items():
            if term in t_name and term not in [x["term"] for x in explained_terms]:
                explained_terms.append({
                    "term": r.get("test_name"),
                    "definition": definition
                })

    # Retrieve grounded RAG context
    rag_context, sources = retrieve_context(df, top_k=3)

    # 1. Attempt Gemini-powered Multilingual Summary for all 24+ languages
    api_key = get_gemini_api_key()
    if api_key and (target_lang != "English" or os.getenv("USE_AI_FOR_SUMMARY", "1") == "1"):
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

            # Build data string for prompt
            test_rows_str = []
            for _, r in df.iterrows():
                test_rows_str.append(
                    f"- {r.get('test_name')}: {r.get('value')} {r.get('unit','')} (Reference: {r.get('reference_range')}, Status: {r.get('status')})"
                )
            tests_summary_str = "\n".join(test_rows_str)

            lang_directive = get_language_directive(target_lang)
            prompt = f"""You are MediExplain AI's clinical summarizer.
Synthesize a comprehensive, patient-friendly, and educational laboratory report summary.

{lang_directive}

LABORATORY PARAMETERS EXTRACTED:
Total Tests: {len(df)}
Normal / In Range: {len(within_df)}
Abnormal / Outside Range: {len(outside_df)}
Undetermined: {len(unknown_df)}

Test Details:
{tests_summary_str}

MEDICAL CONTEXT NOTES (RAG):
{rag_context}

CRITICAL RULES:
1. STRICT NUMERICAL PRESERVATION: Preserve exact test names (e.g. Hemoglobin, Total Cholesterol), measured numbers, units (e.g. g/dL, mg/dL), and reference intervals unchanged.
2. Structure the summary cleanly with:
   - High-level overview
   - Tests requiring clinical dialogue (abnormal parameters)
   - Tests within expected range
   - Educational health guardrail statement (NOT a diagnosis, consult clinician).
3. Write entirely in {native_name} ({target_lang}).
"""

            for model_name in model_list:
                try:
                    resp = client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                        config=types.GenerateContentConfig(temperature=0.2)
                    )
                    if resp and resp.text:
                        summary_txt = resp.text.strip()
                        badge = f"> 🌐 **Language / மொழி:** `{native_name} ({target_lang})` · *Synthesized via Google Gemini ({model_name})*\n\n"
                        return {
                            "summary_text": badge + summary_txt,
                            "within_count": len(within_df),
                            "outside_count": len(outside_df),
                            "terms_explained": explained_terms,
                            "sources": sources,
                            "language_used": target_lang,
                            "ai_generated": True
                        }
                except Exception:
                    continue
        except Exception:
            pass

    # 2. Local Fallback logic if Gemini is unavailable
    is_tamil = target_lang == "Tamil" or target_lang.startswith("Tamil")
    is_hindi = target_lang == "Hindi" or target_lang.startswith("Hindi")

    if is_tamil:
        lines = [
            f"> 🌐 **மொழி:** `{native_name} ({target_lang})` · *உள்ளமைக்கப்பட்ட மருத்துவ வார்ப்புரு*\n",
            "### 📋 விரிவான ஆய்வக அறிக்கை சுருக்கம் (கல்வி நோக்கம்)",
            f"இந்த ஆய்வக அறிக்கையில் மொத்தம் **{len(df)}** சோதனைகள் பகுப்பாய்வு செய்யப்பட்டன.\n",
            f"• 🟢 **அறிக்கையின் வரம்பிற்குள் உள்ளவை:** **{len(within_df)}** பரிசோதனைகள்",
            f"• 🔴/🟡 **வரம்பிற்கு வெளியே உள்ளவை:** **{len(outside_df)}** பரிசோதனைகள் (மருத்துவரிடம் கலந்துரையாட வேண்டியவை)",
            f"• ⚪ **வரம்பு குறிப்பிடப்படாதவை:** **{len(unknown_df)}** பரிசோதனைகள்\n"
        ]

        if not outside_df.empty:
            lines.append("#### ⚠️ மருத்துவரிடம் விவாதிக்க வேண்டிய முடிவுகள்:")
            for _, r in outside_df.iterrows():
                lines.append(f"- **{r.get('test_name')}**: {r.get('value')} {r.get('unit','')} (வரம்பு: `{r.get('reference_range')}`) — நிலை: **{r.get('status')}**")
            lines.append("")

        lines.extend([
            "#### 🛡️ மருத்துவ பாதுகாப்பு வழிகாட்டல்:",
            "இந்த சுருக்கம் உங்கள் அறிக்கையை எளிதில் புரிந்துகொள்ள உதவும் ஒரு கல்வி விளக்கமே தவிர **நோயறிதல் அல்ல**.",
            "உடல் நீர்ச்சத்து, சமீபத்திய உணவு அல்லது ஆய்வக பரிசோதனை முறையைப் பொறுத்து சிறிய மாறுபாடுகள் ஏற்படுவது இயல்பானதே.",
            "எந்தவொரு மருந்தையோ சிகிச்சையையோ மாற்றுவதற்கு முன் உங்கள் மருத்துவரிடம் ஆலோசனை பெறவும்."
        ])
    elif is_hindi:
        lines = [
            f"> 🌐 **भाषा:** `{native_name} ({target_lang})` · *स्थानीय चिकित्सीय टेम्पलेट*\n",
            "### 📋 व्यापक प्रयोगशाला रिपोर्ट सारांश (शैक्षणिक स्वास्थ्य साक्षरता)",
            f"इस प्रयोगशाला रिपोर्ट में कुल **{len(df)}** परीक्षणों का विश्लेषण किया गया है।\n",
            f"• 🟢 **मानक सीमा के भीतर:** **{len(within_df)}** परीक्षण (सामान्य शारीरिक सीमा)",
            f"• 🔴/🟡 **मानक सीमा से बाहर:** **{len(outside_df)}** परीक्षण (डॉक्टर से परामर्श हेतु)",
            f"• ⚪ **अनिर्धारित सीमा:** **{len(unknown_df)}** परीक्षण\n"
        ]

        if not outside_df.empty:
            lines.append("#### ⚠️ जिन परीक्षणों पर चिकित्सक से चर्चा आवश्यक है:")
            for _, r in outside_df.iterrows():
                lines.append(f"- **{r.get('test_name')}**: मापा गया `{r.get('value')} {r.get('unit','')}` | मानक संदर्भ: `{r.get('reference_range')}` — स्थिति: **{r.get('status')}**")
            lines.append("")

        lines.extend([
            "#### 🛡️ नैदानिक सुरक्षा दिशानिर्देश:",
            "यह सारांश केवल रोगी की समझ के लिए है और यह कोई **चिकित्सीय निदान नहीं है**।",
            "किसी भी दवा या उपचार में बदलाव करने से पहले अपने योग्य चिकित्सक से परामर्श अवश्य लें।"
        ])
    else:
        lines = [
            f"> 🌐 **Language:** `{native_name} ({target_lang})`\n" if target_lang != "English" else "",
            "### 📋 Executive Laboratory Report Summary (Educational Health Literacy)",
            f"A total of **{len(df)} laboratory parameters** were extracted and validated against the document's biological reference intervals.\n",
            f"• 🟢 **Within Stated Reference Interval:** **{len(within_df)}** parameters (Normal physiological range)",
            f"• 🔴/🟡 **Outside Reference Interval:** **{len(outside_df)}** parameters (Flagged for clinician dialogue)",
            f"• ⚪ **Reference Interval Undetermined:** **{len(unknown_df)}** parameters\n"
        ]

        if not outside_df.empty:
            lines.append("#### ⚠️ Parameters Requiring Clinical Dialogue:")
            for _, r in outside_df.iterrows():
                lines.append(f"- **{r.get('test_name')}**: Measured `{r.get('value')} {r.get('unit','')}` | Reported Reference Interval: `{r.get('reference_range')}` — **{r.get('status')}**")
            lines.append("")

        if not within_df.empty:
            lines.append("#### 🟢 Parameters Within Standard Laboratory Intervals:")
            for _, r in within_df.iterrows():
                lines.append(f"- **{r.get('test_name')}**: `{r.get('value')} {r.get('unit','')}` (`{r.get('reference_range')}`)")
            lines.append("")

        lines.extend([
            "#### 🛡️ Clinical Guardrail Statement:",
            "This summary synthesizes observed metrics solely against the report's printed boundaries. Biological reference intervals represent the 95% range of a reference population. Variations can occur due to hydration, diet, exercise, or circadian rhythm.",
            "**This is strictly an educational tool and does NOT constitute a medical diagnosis or treatment plan.**"
        ])

    return {
        "summary_text": "\n".join(lines).strip(),
        "within_count": len(within_df),
        "outside_count": len(outside_df),
        "terms_explained": explained_terms,
        "sources": sources,
        "language_used": target_lang,
        "ai_generated": False
    }
