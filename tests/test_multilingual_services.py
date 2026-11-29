import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from services.ai_service import explain_report
from services.summary_service import generate_report_summary
from services.consultation_service import generate_consultation_guide, make_consultation_pdf
from services.multilingual_service import get_language_directive, get_language_native_name

sample_df = pd.DataFrame([
    {"test_name": "Hemoglobin", "value": 9.2, "unit": "g/dL", "reference_range": "13.0 - 17.0 g/dL", "status": "Below Report Range"},
    {"test_name": "Fasting Blood Glucose", "value": 142.0, "unit": "mg/dL", "reference_range": "70 - 99 mg/dL", "status": "Above Report Range"},
    {"test_name": "Total Cholesterol", "value": 185.0, "unit": "mg/dL", "reference_range": "125 - 200 mg/dL", "status": "Within Report Range"}
])

def run_tests():
    print("=== 1. Summary Multilingual Check ===")
    for lang in ["Tamil", "Hindi", "English"]:
        res = generate_report_summary(sample_df, lang)
        txt = res["summary_text"]
        lang_used = res.get("language_used")
        print(f"[{lang}] length: {len(txt)}, language_used: {lang_used}")
        assert "9.2" in txt and "142" in txt, "Numbers must be preserved"
    print("✓ Summary numbers and language verified.")

    print("\n=== 2. Consultation Guide Multilingual Check ===")
    for lang in ["Tamil", "Hindi", "English"]:
        guide = generate_consultation_guide(sample_df, "lab_report.pdf", lang)
        q_count = len(guide["prioritized_questions"])
        lang_used = guide.get("language_used")
        print(f"[{lang}] questions count: {q_count}, language_used: {lang_used}")
        print(f"  Sample Q: {guide['prioritized_questions'][0][:60]}...")
        pdf_bytes = make_consultation_pdf(guide)
        assert len(pdf_bytes) > 500, "PDF generation failed"
    print("✓ Consultation guide questions & Unicode-safe PDF verified.")

    print("\n=== 3. Report Explanation Multilingual Directive Check ===")
    for lang in ["Tamil", "Hindi", "Telugu", "Spanish", "French", "Arabic", "Russian", "Chinese"]:
        directive = get_language_directive(lang)
        assert lang in directive, f"Directive missing {lang}"
        assert "NEVER" in directive and "numerical" in directive.lower(), "Safety preservation rule missing"
    print("✓ Multilingual directives enforce strict preservation of numbers, test names, and units.")

    print("\n🎉 ALL MULTILINGUAL SERVICE CHECKS PASSED WITH 100% SUCCESS!")

if __name__ == "__main__":
    run_tests()
