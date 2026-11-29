import os
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path

# Add project root
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from services.image_preprocessor import (
    correct_rotation_and_skew,
    detect_and_crop_document,
    remove_shadows_and_noise,
    enhance_contrast_and_sharpness,
    segment_handwritten_lines,
    preprocess_medical_image
)
from services.medical_corrector import (
    correct_medical_terminology,
    levenshtein_distance,
    MEDICAL_LEXICON
)
from services.handwritten_ocr_service import extract_handwritten_ocr, detect_document_style
from services.parser import parse_lab_results
from services.validation import validate_results

def test_handwritten_system():
    print("==================================================")
    print("  TESTING UPGRADED HANDWRITTEN MEDICAL OCR SYSTEM  ")
    print("==================================================")

    # 1. Test Medical Lexicon & Fuzzy Matcher
    print("\n[1] Testing Clinical Lexicon & Fuzzy Corrections...")
    assert "hemoglobin" in MEDICAL_LEXICON
    assert "creatinine" in MEDICAL_LEXICON
    assert levenshtein_distance("Hemoglobin", "Hernoglobin") <= 2
    assert levenshtein_distance("Creatinine", "Creatnine") == 1
    print("✓ Levenshtein distance & lexicon verified")

    # Test correction of realistic noisy OCR output
    noisy_ocr_text = (
        "Patient Lab Note:\n"
        "Hb 13.l g/dL (12.0 - 15.5)\n"
        "FBS 9O mg/dL (70 - 99)\n"
        "Creatnine S.4 mg/dL (0.6 - 1.2)\n"
        "TSH 3.15 uIU/mL (0.45 - 4.50)"
    )

    corr_res = correct_medical_terminology(noisy_ocr_text)
    print(f"✓ Detected {corr_res['suggestion_count']} suggestions:")
    for s in corr_res["suggestions"]:
        print(f"   • {s['original']} -> {s['suggested']} ({s['reason']})")

    assert corr_res["suggestion_count"] >= 3, "Expected at least 3 medical corrections"
    # Check that '13.l' was corrected to '13.1' and '9O' to '90'
    assert "13.1" in corr_res["corrected_text"]
    assert "90" in corr_res["corrected_text"]
    print("✓ Letter-number and medical abbreviation sanitization passed")

    # 2. Test Image Preprocessing & Deskewing
    print("\n[2] Testing Image Deskewing & Preprocessing...")
    base_img = Image.new("RGB", (700, 350), color="white")
    draw = ImageDraw.Draw(base_img)
    draw.text((50, 40), "Hemoglobin 13.5 g/dL 12.0 - 15.5", fill="black")
    draw.text((50, 100), "Fasting Glucose 95 mg/dL 70 - 99", fill="black")
    draw.text((50, 160), "Serum Creatinine 1.05 mg/dL 0.60 - 1.20", fill="black")
    draw.text((50, 220), "Total Cholesterol 185 mg/dL 125 - 200", fill="black")

    # Rotate base image by 3 degrees to simulate skewed camera scan
    rotated_img = base_img.rotate(3.5, expand=True, fillcolor="white")
    arr_rot = np.array(rotated_img)

    deskewed, detected_angle = correct_rotation_and_skew(arr_rot)
    print(f"✓ Skew correction detected angle: {detected_angle}°")

    prep_data = preprocess_medical_image(rotated_img)
    assert prep_data["processed_gray"] is not None
    assert prep_data["binary"] is not None
    assert prep_data["line_count"] >= 1
    print(f"✓ Preprocessing pipeline generated {prep_data['line_count']} line strips with CLAHE contrast")

    # 3. Test Full Handwritten OCR Extraction
    print("\n[3] Testing Multi-Tier OCR Pipeline...")
    ocr_result = extract_handwritten_ocr(base_img)
    print(f"✓ Engine used: {ocr_result['engine']}")
    print(f"✓ Average confidence: {ocr_result['average_confidence']}%")
    print(f"✓ Raw OCR Text:\n{ocr_result['raw_text']}")
    print(f"✓ Corrected Text:\n{ocr_result['corrected_text']}")

    assert "Hemoglobin" in ocr_result["raw_text"] or "Glucose" in ocr_result["raw_text"]
    assert len(ocr_result["word_confidences"]) > 0

    # 4. Test Conversion into Validated Laboratory Results
    print("\n[4] Testing Conversion to Structured Parameters...")
    parsed_df = parse_lab_results(ocr_result["corrected_text"])
    assert not parsed_df.empty, "Failed to parse structured laboratory results from corrected text"
    val_df = validate_results(parsed_df)
    assert "status" in val_df.columns
    print(f"✓ Successfully structured and validated {len(val_df)} test parameters:")
    for _, r in val_df.iterrows():
        print(f"   • {r['test_name']}: {r['value']} {r['unit']} [{r['status']}]")

    print("\n🎉 ALL HANDWRITTEN RECOGNITION & PREPROCESSING TESTS PASSED WITH 100% SUCCESS!")

if __name__ == "__main__":
    test_handwritten_system()
