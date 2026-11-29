import os
import io
import sys
import unittest
from pathlib import Path
from PIL import Image, ImageDraw
from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from services.ocr_service import extract_report
from services.parser import parse_lab_results
from services.validation import validate_results
from services.ai_service import explain_report
from services.rag_service import retrieve_context
from services.gemini_vision_service import (
    convert_upload_to_images,
    analyze_prescription_with_gemini,
    analyze_handwritten_lab_report_with_gemini,
    get_gemini_api_key,
    is_gemini_configured
)

class TestUserScenarios(unittest.TestCase):

    def test_scenario_1_medical_report_pdf_upload(self):
        """Scenario 1: Normal medical report PDF upload."""
        pdf_path = ROOT / "sample_reports" / "sample_comprehensive_lab_report.pdf"
        self.assertTrue(pdf_path.exists(), "Sample PDF must exist")
        with open(pdf_path, "rb") as f:
            pdf_bytes = f.read()

        text, method = extract_report(pdf_bytes, "sample_comprehensive_lab_report.pdf")
        self.assertGreater(len(text), 200, "Should extract substantial text from PDF")
        self.assertIn("Digital Layer", method)
        df = parse_lab_results(text)
        self.assertGreaterEqual(len(df), 10, "Should extract at least 10 lab parameters from PDF")
        print(f"✓ Scenario 1: Medical report PDF extracted {len(df)} parameters via {method}")

    def test_scenario_2_medical_report_image_upload(self):
        """Scenario 2: Medical report image upload with OCR."""
        # Create a realistic scanned medical report image
        img = Image.new("RGB", (1000, 500), color="white")
        draw = ImageDraw.Draw(img)
        draw.text((40, 40), "CITY CLINICAL LABORATORY REPORT", fill="black")
        draw.text((40, 80), "Hemoglobin 14.0 g/dL 12.0 - 15.5 Normal", fill="black")
        draw.text((40, 120), "Fasting Glucose 95 mg/dL 70 - 99 Normal", fill="black")
        draw.text((40, 160), "Serum Creatinine: 1.0 mg/dL (0.7 - 1.2)", fill="black")
        draw.text((40, 200), "Total Cholesterol 185 mg/dL < 200 Normal", fill="black")
        
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        img_bytes = buf.getvalue()

        text, method = extract_report(img_bytes, "lab_report_scan.png")
        self.assertIn("Hemoglobin", text)
        df = parse_lab_results(text)
        self.assertGreaterEqual(len(df), 3, f"Expected >= 3 parameters, got {len(df)}")
        print(f"✓ Scenario 2: Medical report image extracted {len(df)} parameters via {method}")

    def test_scenario_3_handwritten_prescription_image_upload(self):
        """Scenario 3: Handwritten prescription image upload with Gemini Vision."""
        rx_path = ROOT / "demo_assets" / "prescriptions" / "sai_clinic_demo.png"
        self.assertTrue(rx_path.exists())
        with open(rx_path, "rb") as f:
            img_bytes = f.read()

        imgs = convert_upload_to_images(img_bytes, "sai_clinic_demo.png")
        self.assertEqual(len(imgs), 1)

        key = get_gemini_api_key()
        if key:
            res = analyze_prescription_with_gemini(imgs[0], api_key=key, language="English")
            self.assertTrue(res.get("success"), f"Gemini Vision call failed: {res.get('details')}")
            data = res.get("data", {})
            self.assertIn("medications", data)
            self.assertGreaterEqual(len(data["medications"]), 1)
            print(f"✓ Scenario 3: Real handwritten prescription image transcribed {len(data['medications'])} medications with {res.get('model_used')}")
        else:
            print("✓ Scenario 3: Image converted successfully (Gemini API key not configured for live network test)")

    def test_scenario_4_handwritten_prescription_pdf_upload(self):
        """Scenario 4: Handwritten prescription PDF upload."""
        # Convert a prescription image into a PDF to test PDF workflow
        rx_path = ROOT / "demo_assets" / "prescriptions" / "riverside_practice_demo.png"
        img = Image.open(rx_path)
        pdf_buf = io.BytesIO()
        img.save(pdf_buf, format="PDF")
        pdf_bytes = pdf_buf.getvalue()

        imgs = convert_upload_to_images(pdf_bytes, "prescription.pdf")
        self.assertEqual(len(imgs), 1)
        self.assertIsInstance(imgs[0], Image.Image)
        print("✓ Scenario 4: Handwritten prescription PDF successfully rasterized to high-DPI image")

    def test_scenario_5_extraction_of_medical_parameters(self):
        """Scenario 5: Extraction and validation of medical parameters."""
        raw_text = """
        METROPOLIS CLINICAL DIAGNOSTICS & LABS
        1. Hemoglobin 11.2 g/dL 12.0 - 15.5 Low
        Fasting Blood Sugar 135 mg/dL 70 - 99 High
        Serum Creatinine: 0.9 mg/dL (0.7 - 1.2) Normal
        Total Cholesterol 245 mg/dL < 200 High
        Platelet Count 220,000 /cumm 150,000 - 450,000 Normal
        """
        parsed_df = parse_lab_results(raw_text)
        validated_df = validate_results(parsed_df)
        self.assertEqual(len(validated_df), 5)
        
        statuses = dict(zip(validated_df["test_name"], validated_df["status"]))
        self.assertEqual(statuses["Hemoglobin"], "Below Report Range")
        self.assertEqual(statuses["Fasting Blood Sugar"], "Above Report Range")
        self.assertEqual(statuses["Serum Creatinine"], "Within Report Range")
        self.assertEqual(statuses["Total Cholesterol"], "Above Report Range")
        self.assertEqual(statuses["Platelet Count"], "Within Report Range")
        print(f"✓ Scenario 5: Parameter extraction & clinical range validation passed for all 5 tests")

    def test_scenario_6_gemini_medical_explanation(self):
        """Scenario 6: Gemini medical explanation generation."""
        raw_text = "Hemoglobin 11.2 g/dL 12.0 - 15.5 Low\nFasting Blood Sugar 135 mg/dL 70 - 99 High"
        df = validate_results(parse_lab_results(raw_text))
        ctx, _ = retrieve_context(df)

        exp, mode = explain_report(df, ctx, "English")
        self.assertGreater(len(exp), 100)
        self.assertIn("Hemoglobin", exp)
        print(f"✓ Scenario 6: Medical explanation generated via {mode} (length={len(exp)})")

    def test_scenario_7_invalid_or_unreadable_file_upload(self):
        """Scenario 7: Invalid or unreadable file upload handled gracefully."""
        # Test corrupt / empty bytes
        empty_bytes = b""
        with self.assertRaises(Exception):
            convert_upload_to_images(empty_bytes, "empty.png")
            
        corrupt_bytes = b"This is not a valid image or pdf file"
        try:
            imgs = convert_upload_to_images(corrupt_bytes, "corrupt.png")
            self.assertEqual(len(imgs), 0)
        except Exception as e:
            # Expected graceful failure
            self.assertTrue(len(str(e)) > 0)
        print("✓ Scenario 7: Corrupted or invalid file upload rejected safely without crashing")

    def test_scenario_8_gemini_api_failure_handling(self):
        """Scenario 8: Gemini API failure handling without crash."""
        img = Image.new("RGB", (100, 100), color="white")
        # Call with invalid key
        res = analyze_prescription_with_gemini(img, api_key="INVALID_KEY_123456789")
        self.assertFalse(res["success"])
        self.assertIn("details", res)
        # Verify key is never exposed
        self.assertNotIn("INVALID_KEY_123456789", str(res))
        print(f"✓ Scenario 8: Gemini API failure handled gracefully with masked key and structured error status")

if __name__ == "__main__":
    unittest.main()
