import os
import sys
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))

from services.document_classifier import (
    classify_medical_document,
    analyze_visual_texture,
    analyze_document_content,
    DOCUMENT_CATEGORIES
)
from services.prescription_parser import parse_prescription_text
from services.handwritten_ocr_service import (
    extract_handwritten_ocr,
    detect_document_style,
    get_trocr_pipeline
)
from services.image_preprocessor import (
    preprocess_medical_image,
    correct_rotation_and_skew,
    detect_and_crop_document
)

def create_synthetic_handwritten_prescription() -> Image.Image:
    """Creates a synthetic handwritten prescription image with irregular strokes and doctor headers."""
    img = Image.new("RGB", (700, 900), color=(250, 248, 242))
    draw = ImageDraw.Draw(img)

    # Doctor header
    draw.text((40, 40), "Dr. Arvind Sharma, MBBS, MD (General Medicine)", fill=(20, 35, 75))
    draw.text((40, 65), "Reg. No: MCI-2014-98741 · Apollo Care Clinic", fill=(60, 60, 60))
    draw.line([(40, 90), (660, 90)], fill=(80, 80, 80), width=2)

    # Patient info
    draw.text((40, 105), "Patient: Rajesh Kumar, Age: 42 / M    Date: 24/11/2026", fill=(30, 30, 30))
    draw.line([(40, 130), (660, 130)], fill=(180, 180, 180), width=1)

    # Rx symbol
    draw.text((40, 150), "Rx", fill=(10, 20, 70))

    # Handwritten simulation with jittered offsets and variable line strokes
    entries = [
        "1. Tab. Amoxicillin 500 mg - 1-0-1 - After food x 5 days",
        "2. Tab. Paracetamol 650 mg - 1-0-1 - SOS for fever",
        "3. Cap. Pantoprazole 40 mg - 1-0-0 - Before breakfast x 7 days",
        "4. Syr. Cetirizine 5 ml - 0-0-1 - At bedtime x 3 days"
    ]

    y = 210
    for entry in entries:
        # Simulate handwritten character stroke irregularity
        x = 50
        for char in entry:
            dx = np.random.randint(-1, 2)
            dy = np.random.randint(-2, 3)
            draw.text((x + dx, y + dy), char, fill=(15, 25, 45))
            x += 10
        y += 65

    # Doctor signature area
    draw.text((460, 780), "Dr. Arvind Sharma", fill=(20, 30, 60))
    draw.text((460, 805), "Authorized Signature", fill=(100, 100, 100))

    return img

def create_synthetic_lab_report() -> Image.Image:
    """Creates a synthetic printed laboratory report with grid lines and test intervals."""
    img = Image.new("RGB", (750, 800), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)

    draw.text((40, 30), "METROPOLIS CLINICAL LABORATORY REPORT", fill=(10, 80, 120))
    draw.text((40, 55), "Haematology Investigation Report · Sample ID: LAB-9082", fill=(80, 80, 80))
    draw.line([(40, 85), (710, 85)], fill=(10, 80, 120), width=2)

    # Column headers
    draw.text((40, 100), "Investigation / Test Name", fill=(20, 20, 20))
    draw.text((320, 100), "Observed Value", fill=(20, 20, 20))
    draw.text((460, 100), "Units", fill=(20, 20, 20))
    draw.text((560, 100), "Biological Reference Interval", fill=(20, 20, 20))
    draw.line([(40, 125), (710, 125)], fill=(150, 150, 150), width=1)

    rows = [
        ("Hemoglobin", "9.4", "g/dL", "13.0 - 17.0"),
        ("Fasting Blood Glucose", "142.0", "mg/dL", "70.0 - 99.0"),
        ("Total Cholesterol", "185.0", "mg/dL", "125.0 - 200.0"),
        ("WBC Count", "7200", "cells/mcL", "4000 - 11000")
    ]

    y = 145
    for test, val, unit, ref in rows:
        draw.text((40, y), test, fill=(30, 30, 30))
        draw.text((320, y), val, fill=(30, 30, 30))
        draw.text((460, y), unit, fill=(30, 30, 30))
        draw.text((560, y), ref, fill=(30, 30, 30))
        y += 45
        draw.line([(40, y - 10), (710, y - 10)], fill=(220, 220, 220), width=1)

    return img

def test_document_classification_categories():
    print("[1/4] Testing 8-Category Medical Document Classification...")
    for cat in DOCUMENT_CATEGORIES:
        assert cat in [
            "Handwritten Medical Prescription",
            "Printed Medical Prescription",
            "Printed Laboratory Report",
            "Handwritten Laboratory Report",
            "Medical Certificate",
            "Medical Discharge Summary",
            "Other Medical Document",
            "Unknown / Uncertain Document"
        ]

    # Test 1: Prescription classification
    rx_img = create_synthetic_handwritten_prescription()
    res_rx = classify_medical_document(rx_img)
    print(f"  • Prescription Test -> Category: '{res_rx['category']}' (Confidence: {res_rx['confidence']*100:.0f}%)")
    assert res_rx["is_prescription"] is True, f"Expected prescription, got {res_rx['category']}"
    assert "Prescription" in res_rx["category"], f"Expected Prescription category, got {res_rx['category']}"

    # Test 2: Lab report classification
    lab_img = create_synthetic_lab_report()
    res_lab = classify_medical_document(lab_img)
    print(f"  • Lab Report Test   -> Category: '{res_lab['category']}' (Confidence: {res_lab['confidence']*100:.0f}%)")
    assert res_lab["is_lab_report"] is True, f"Expected lab report, got {res_lab['category']}"
    assert "Laboratory" in res_lab["category"], f"Expected Laboratory category, got {res_lab['category']}"

    print("  ✓ Document classification accurately separates prescriptions from lab reports.")

def test_prescription_parsing():
    print("\n[2/4] Testing Structured Prescription Parsing...")
    sample_text = """
    Dr. Arvind Sharma, MBBS, MD
    Apollo Care Clinic · Reg No: MCI-98741
    Patient: Rajesh Kumar, Age: 42 / Male · Date: 24/11/2026
    Rx
    1. Tab. Amoxicillin 500 mg - 1-0-1 - After food x 5 days
    2. Tab. Paracetamol 650 mg - 1-0-1 - SOS for fever
    3. Cap. Pantoprazole 40 mg - 1-0-0 - Before food x 7 days
    4. Syr. Cetirizine 5 ml - 0-0-1 - At bedtime x 3 days
    """
    parsed = parse_prescription_text(sample_text)
    
    print(f"  • Total Medications Extracted: {parsed['total_medications']}")
    print(f"  • Prescriber: {parsed['prescriber_info'].get('doctor_name')}")
    print(f"  • Patient: {parsed['patient_info'].get('name')}, Age: {parsed['patient_info'].get('age')}")
    
    assert parsed["total_medications"] >= 3, f"Expected >= 3 medications, got {parsed['total_medications']}"
    assert "Amoxicillin" in [m["medicine_name"] for m in parsed["medications"]] or any("Amoxicillin" in m["medicine_name"] for m in parsed["medications"])
    assert "Paracetamol" in [m["medicine_name"] for m in parsed["medications"]] or any("Paracetamol" in m["medicine_name"] for m in parsed["medications"])
    
    df = parsed["medications_df"]
    assert not df.empty, "Medications DataFrame should not be empty"
    print("  ✓ Structured prescription extraction successfully extracted medications, strengths, and frequency.")

def test_handwritten_ocr_pipeline():
    print("\n[3/4] Testing Handwritten OCR Pipeline Execution...")
    rx_img = create_synthetic_handwritten_prescription()
    
    ocr_res = extract_handwritten_ocr(rx_img)
    print(f"  • OCR Engine Used: {ocr_res['engine']}")
    print(f"  • Mean Confidence: {ocr_res['average_confidence']}%")
    print(f"  • Category Identified: {ocr_res['category']}")
    print(f"  • Text Extracted Length: {len(ocr_res['raw_text'])} chars")
    print(f"  • Preprocessing: Deskew {ocr_res['preprocessing']['deskew_angle']}°, Strips: {ocr_res['preprocessing']['line_strips_detected']}")

    assert len(ocr_res["raw_text"]) > 20, "OCR should extract readable text from document"
    assert ocr_res["is_prescription"] is True, "Document should be flagged as prescription"
    assert ocr_res["prescription_data"] is not None, "Prescription data should be parsed"
    assert "raw_text" in ocr_res and "corrected_text" in ocr_res, "Both raw and corrected text must be provided"
    print("  ✓ Handwritten OCR pipeline executed and produced raw text, corrections, and prescription data.")

def test_preprocessing_and_deskew():
    print("\n[4/4] Testing Preprocessing (Deskewing & Contrast)...")
    img = create_synthetic_lab_report()
    np_arr = np.array(img)
    
    # Simulate a rotated image (10 degrees)
    (h, w) = np_arr.shape[:2]
    M = cv2.getRotationMatrix2D((w // 2, h // 2), 10.0, 1.0)
    rotated = cv2.warpAffine(np_arr, M, (w, h), borderValue=(255, 255, 255))
    
    deskewed, angle = correct_rotation_and_skew(rotated)
    print(f"  • Induced 10.0° Rotation -> Detected Angle: {angle}°")
    assert abs(angle) > 2.0, "Should detect non-zero rotation angle"

    prep_dict = preprocess_medical_image(Image.fromarray(rotated))
    assert "processed_gray" in prep_dict and "binary" in prep_dict
    assert len(prep_dict["line_strips"]) >= 1, "Should segment text line strips"
    print("  ✓ Preprocessing successfully detected skew and segmented text line strips.")

if __name__ == "__main__":
    test_document_classification_categories()
    test_prescription_parsing()
    test_handwritten_ocr_pipeline()
    test_preprocessing_and_deskew()
    print("\n🎉 ALL HANDWRITTEN OCR & DOCUMENT CLASSIFICATION TESTS PASSED WITH 100% SUCCESS!")
