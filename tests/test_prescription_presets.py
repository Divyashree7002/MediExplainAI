import os
import sys
import unittest
import json
from pathlib import Path
from PIL import Image
from unittest.mock import patch, MagicMock

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from services.gemini_vision_service import (
    convert_upload_to_images,
    analyze_prescription_with_gemini,
    analyze_medical_document_with_gemini
)
from services.document_classifier import classify_medical_document


class TestPrescriptionPresets(unittest.TestCase):

    def setUp(self):
        self.presets = {
            "sai": {
                "name": "Sai Health Clinic (Synthetic Demo)",
                "filename": "sai_clinic_demo.png",
                "path": PROJECT_ROOT / "demo_assets" / "prescriptions" / "sai_clinic_demo.png"
            },
            "riverside": {
                "name": "Riverside Family Practice (Synthetic Demo)",
                "filename": "riverside_practice_demo.png",
                "path": PROJECT_ROOT / "demo_assets" / "prescriptions" / "riverside_practice_demo.png"
            },
            "amox": {
                "name": "Amoxicillin Clinical Note (Synthetic Demo)",
                "filename": "amoxicillin_note_demo.png",
                "path": PROJECT_ROOT / "demo_assets" / "prescriptions" / "amoxicillin_note_demo.png"
            }
        }

    # -------------------------------------------------------------------------
    # TEST 1: Assets Existence and Validity
    # -------------------------------------------------------------------------
    def test_01_synthetic_demo_assets_exist(self):
        for key, p in self.presets.items():
            self.assertTrue(p["path"].exists(), f"Synthetic preset {key} missing at {p['path']}")
            file_size = p["path"].stat().st_size
            self.assertGreater(file_size, 10000, f"File {p['filename']} is suspiciously small ({file_size} bytes)")

            with Image.open(p["path"]) as img:
                self.assertGreaterEqual(img.width, 800)
                self.assertGreaterEqual(img.height, 1000)
                self.assertEqual(img.format, "PNG")

    # -------------------------------------------------------------------------
    # TEST 2: Convert Preset Document Bytes
    # -------------------------------------------------------------------------
    def test_02_convert_preset_bytes_to_images(self):
        for key, p in self.presets.items():
            with open(p["path"], "rb") as f:
                b = f.read()

            imgs = convert_upload_to_images(b, p["filename"])
            self.assertIsInstance(imgs, list)
            self.assertEqual(len(imgs), 1)
            self.assertIsInstance(imgs[0], Image.Image)
            self.assertEqual(imgs[0].width, 1200)
            self.assertEqual(imgs[0].height, 1600)

    # -------------------------------------------------------------------------
    # TEST 3: Classification of Synthetic Demo Prescriptions
    # -------------------------------------------------------------------------
    def test_03_classification_of_presets(self):
        for key, p in self.presets.items():
            with Image.open(p["path"]) as img:
                cls_res = classify_medical_document(img)
                self.assertIn("category", cls_res)
                self.assertIn("confidence", cls_res)
                self.assertIn("explanation", cls_res)
                self.assertTrue("Prescription" in cls_res["category"] or "Medical" in cls_res["category"])

    # -------------------------------------------------------------------------
    # TEST 4: Gemini Vision Pipeline with Mocked Responses
    # -------------------------------------------------------------------------
    def test_04_gemini_vision_analysis_for_each_preset(self):
        mock_extractions = {
            "sai": {
                "document_type": "Handwritten Medical Prescription",
                "extracted_text": "Tab. Paracetamol 500 mg 1-0-1 x 3d\nTab. Cetirizine 10 mg 0-0-1 x 5d",
                "doctor_information": {"name": "Dr. A. K. Sharma", "qualification": "MD", "registration_number": "MCI-DEMO-5521"},
                "patient_information": {"name": "Alex Mercer", "age": "38", "gender": "Male"},
                "medications": [
                    {"medicine_name": "Paracetamol", "strength": "500 mg", "frequency": "1-0-1", "duration": "3 Days", "quantity": "6 Tablets"},
                    {"medicine_name": "Cetirizine", "strength": "10 mg", "frequency": "0-0-1", "duration": "5 Days", "quantity": "5 Tablets"}
                ]
            },
            "riverside": {
                "document_type": "Printed Medical Prescription",
                "extracted_text": "Amoxicillin 500 mg capsules TDS x 7d\nIbuprofen 400 mg tablets PRN",
                "doctor_information": {"name": "Dr. Eleanor Vance", "qualification": "MRCGP", "registration_number": "7492104-DEMO"},
                "patient_information": {"name": "Jordan Lee", "age": "42", "gender": "Non-Binary"},
                "medications": [
                    {"medicine_name": "Amoxicillin", "strength": "500 mg", "frequency": "Three times daily (every 8 hours)", "duration": "7 Days", "quantity": "21 Capsules"},
                    {"medicine_name": "Ibuprofen", "strength": "400 mg", "frequency": "PRN with food", "duration": "5 Days", "quantity": "15 Tablets"}
                ]
            },
            "amox": {
                "document_type": "Handwritten Medical Prescription",
                "extracted_text": "Amoxicillin 250 mg / 5 mL Oral Suspension TDS x 10d",
                "doctor_information": {"name": "Dr. Marcus Chen", "qualification": "MD", "registration_number": "MD-DEMO-3041"},
                "patient_information": {"name": "Taylor Smith", "age": "29", "gender": "Female"},
                "medications": [
                    {"medicine_name": "Amoxicillin Oral Suspension", "strength": "250 mg / 5 mL", "frequency": "TDS (8-hourly)", "duration": "10 Days", "quantity": "1 Bottle (100 mL)"}
                ]
            }
        }

        for key, p in self.presets.items():
            expected = mock_extractions[key]
            with Image.open(p["path"]) as img:
                with patch("google.genai.Client") as mock_client_cls:
                    mock_client = MagicMock()
                    mock_resp = MagicMock()
                    mock_resp.text = json.dumps(expected)
                    mock_client.models.generate_content.return_value = mock_resp
                    mock_client_cls.return_value = mock_client

                    res = analyze_medical_document_with_gemini(
                        img,
                        doc_type="Handwritten Medical Prescription",
                        api_key="test_dummy_key",
                        language="English"
                    )

                    self.assertTrue(res["success"])
                    self.assertEqual(res["image_attached"], True)
                    self.assertEqual(res["request_executed"], True)
                    self.assertEqual(res["diagnostics"]["image_dimensions"], "1200x1600")

                    data = res["data"]
                    self.assertEqual(data["doctor_information"]["name"], expected["doctor_information"]["name"])
                    self.assertEqual(len(data["medications"]), len(expected["medications"]))
                    self.assertEqual(data["medications"][0]["medicine_name"], expected["medications"][0]["medicine_name"])

    # -------------------------------------------------------------------------
    # TEST 5: Manual Document Upload (JPG, PNG, PDF) Still Works
    # -------------------------------------------------------------------------
    def test_05_manual_upload_compatibility(self):
        # 1. Test PNG image
        png_img = Image.new("RGB", (300, 300), color=(240, 240, 240))
        from io import BytesIO
        buf = BytesIO()
        png_img.save(buf, format="PNG")
        res_imgs = convert_upload_to_images(buf.getvalue(), "manual_test.png")
        self.assertEqual(len(res_imgs), 1)

        # 2. Test PDF upload
        sample_pdf = PROJECT_ROOT / "sample_reports" / "sample_comprehensive_lab_report.pdf"
        if sample_pdf.exists():
            with open(sample_pdf, "rb") as f:
                pdf_b = f.read()
            pdf_imgs = convert_upload_to_images(pdf_b, "lab_report.pdf")
            self.assertGreaterEqual(len(pdf_imgs), 1)
            self.assertIsInstance(pdf_imgs[0], Image.Image)


if __name__ == "__main__":
    unittest.main()
