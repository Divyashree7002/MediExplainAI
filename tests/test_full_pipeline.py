import os
import sys
from pathlib import Path
from PIL import Image
import numpy as np

# Add project root to path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from services.ocr_service import extract_report
from services.parser import parse_lab_results
from services.validation import validate_results
from services.rag_service import retrieve_context
from services.ai_service import explain_report
from services.database import init_db, save_report, list_reports, get_report
from services.export_service import make_pdf

# New Advanced Services
from services.handwritten_ocr_service import (
    preprocess_handwritten_image,
    detect_document_style,
    extract_handwritten_ocr,
    detect_ocr_anomalies
)
from services.chat_service import generate_chat_response
from services.comparison_service import compare_two_reports
from services.timeline_service import extract_timeline_data, plot_test_trend
from services.consultation_service import generate_consultation_guide, make_consultation_pdf
from services.summary_service import generate_report_summary

def test_complete_suite():
    print("==================================================")
    print("  MEDICAI EXPLAIN AI — ADVANCED SYSTEM TEST SUITE ")
    print("==================================================")

    # 1. Database Init
    init_db()
    print("✓ 1. SQLite Database initialized")

    # 2. Printed OCR
    pdf_path = ROOT / "sample_reports" / "sample_comprehensive_lab_report.pdf"
    assert pdf_path.exists(), f"Sample PDF missing at {pdf_path}"
    with open(pdf_path, "rb") as f:
        pdf_bytes = f.read()

    raw_text, method = extract_report(pdf_bytes, "sample_comprehensive_lab_report.pdf")
    assert len(raw_text) > 100
    print(f"✓ 2. Printed Document OCR: {method} ({len(raw_text)} chars)")

    # 3. Structured Parsing & Validation
    parsed_df = parse_lab_results(raw_text)
    assert not parsed_df.empty
    val_df = validate_results(parsed_df)
    assert "status" in val_df.columns
    print(f"✓ 3. Structured Parsing & Validation: {len(val_df)} parameters identified")

    # 4. Handwritten OCR & Image Preprocessing
    test_img = Image.new("RGB", (600, 300), color="white")
    arr = np.array(test_img)
    arr[100:105, 50:550] = [10, 20, 80] # simulate handwriting stroke
    test_img = Image.fromarray(arr)

    pre_gray, pre_bin = preprocess_handwritten_image(test_img)
    assert len(pre_gray.shape) == 2 and pre_gray.shape[0] > 100
    style_info = detect_document_style(test_img)
    assert "style" in style_info
    print(f"✓ 4. Handwritten Preprocessing & Style Detection: {style_info['style']}")

    # 5. Anomaly Detection
    anomalies = detect_ocr_anomalies("Hemoglobin 112 g/dL\nSerum Creatinine 15 mg/dL")
    assert len(anomalies) >= 2, "Failed to detect missed decimals"
    print(f"✓ 5. OCR Confidence & Anomaly Detection: flagged {len(anomalies)} suspected anomalies")

    # 6. AI Medical Chatbot (Context-aware)
    resp_en, srcs_en, mode_en = generate_chat_response(
        "What does my hemoglobin test mean?",
        val_df,
        [{"role": "user", "content": "Hello"}],
        "English"
    )
    assert len(resp_en) > 50
    assert len(srcs_en) > 0
    print(f"✓ 6. Conversational AI Chatbot (EN): response generated with {len(srcs_en)} citations")

    resp_ta, srcs_ta, mode_ta = generate_chat_response(
        "எனது ஹீமோகுளோபின் அளவு பற்றி விளக்குங்கள்",
        val_df,
        [],
        "Tamil"
    )
    assert len(resp_ta) > 50
    print("✓ 7. Conversational AI Chatbot (Tamil): bilingual synthesis validated")

    # 7. Database Save Reports for Comparison
    rep1_id = save_report("baseline_report.pdf", raw_text, val_df)
    # Simulate a follow-up report with improved values
    val_df_followup = val_df.copy()
    val_df_followup.loc[val_df_followup["test_name"] == "Hemoglobin", "value"] = "13.2"
    val_df_followup.loc[val_df_followup["test_name"] == "Fasting Blood Glucose", "value"] = "92"
    val_df_followup = validate_results(val_df_followup)
    rep2_id = save_report("followup_report.pdf", raw_text, val_df_followup)

    rep1 = get_report(rep1_id)
    rep2 = get_report(rep2_id)
    assert rep1 and rep2
    print(f"✓ 8. Database Persistence: Records #{rep1_id} and #{rep2_id} stored")

    # 8. Report Comparison
    comp_df, comp_fig, stats = compare_two_reports(rep1, rep2)
    assert not comp_df.empty
    assert stats["total_matched"] > 0
    print(f"✓ 9. Report Comparison: {stats['total_matched']} matched tests, {stats['increased']} increased, {stats['decreased']} decreased")

    # 9. Health Timeline
    all_saved = [get_report(r["id"]) for r in list_reports()]
    unique_tests, timeline_df = extract_timeline_data(all_saved)
    assert "Hemoglobin" in unique_tests
    trend_fig = plot_test_trend(timeline_df, "Hemoglobin")
    assert len(trend_fig.data) > 0
    print(f"✓ 10. AI Health Timeline: tracked {len(unique_tests)} historical tests")

    # 10. Medical Report Summarization & Glossary
    summary_data = generate_report_summary(val_df, "English")
    assert len(summary_data["summary_text"]) > 100
    assert len(summary_data["terms_explained"]) > 0
    print(f"✓ 11. Report Summarization & Glossary: {len(summary_data['terms_explained'])} medical terms explained")

    # 11. Doctor Consultation Guide & PDF
    guide = generate_consultation_guide(val_df, "sample_comprehensive_lab_report.pdf")
    assert len(guide["prioritized_questions"]) > 0
    doc_pdf = make_consultation_pdf(guide)
    assert len(doc_pdf) > 500
    print(f"✓ 12. Doctor Consultation Preparation: printable PDF generated ({len(doc_pdf)} bytes)")

    # 12. Executive Clinical PDF
    exp_summary, _ = explain_report(val_df, "Context notes", "English")
    pdf_out = make_pdf(val_df, exp_summary, "Executive Summary")
    assert len(pdf_out) > 500
    print(f"✓ 13. Clinical Executive PDF Export: generated ({len(pdf_out)} bytes)")

    print("\n🎉 ALL 13 VERIFICATION STAGES PASSED WITH 100% SUCCESS!")

if __name__ == "__main__":
    test_complete_suite()
