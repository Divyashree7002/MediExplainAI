import os
import sys
import unittest
import json
import pandas as pd
from pathlib import Path
from PIL import Image
from unittest.mock import patch, MagicMock

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from services.tesseract_config import configure_tesseract, find_tesseract_binary, is_tesseract_available
from services.ocr_service import extract_report
from services.parser import parse_lab_results, detect_category, is_lab_value, is_lab_range
from services.gemini_vision_service import (
    get_gemini_api_key,
    is_gemini_configured,
    convert_upload_to_images,
    analyze_prescription_with_gemini,
    analyze_handwritten_lab_report_with_gemini,
    analyze_medical_document_with_gemini,
    PRESCRIPTION_VISION_SYSTEM_PROMPT,
    HANDWRITTEN_LAB_REPORT_SYSTEM_PROMPT
)
from services.multilingual_service import LANGUAGE_REGISTRY, get_language_native_name, get_language_directive
from services.database import init_db, save_report, list_reports, get_report, connect
from services.export_service import make_pdf
from services.validation import validate_results


class TestCloudDeploymentReadiness(unittest.TestCase):

    def setUp(self):
        init_db()

    # -------------------------------------------------------------------------
    # TEST 1: Cross-Platform Tesseract Configuration
    # -------------------------------------------------------------------------
    def test_01_cross_platform_tesseract_detection(self):
        # Current platform detection
        ready, status = configure_tesseract()
        self.assertIsInstance(ready, bool)
        self.assertIsInstance(status, str)
        self.assertTrue(len(status) > 0)

        # Simulated Linux environment (/usr/bin/tesseract)
        with patch("sys.platform", "linux"):
            with patch("os.path.exists", side_effect=lambda p: p in ["/usr/bin/tesseract"]):
                with patch("os.path.isfile", side_effect=lambda p: p in ["/usr/bin/tesseract"]):
                    with patch("shutil.which", return_value="/usr/bin/tesseract"):
                        bin_path = find_tesseract_binary()
                        self.assertEqual(bin_path, "/usr/bin/tesseract")

        # Simulated Windows environment
        with patch("sys.platform", "win32"):
            with patch("os.path.exists", side_effect=lambda p: "Tesseract-OCR" in p):
                with patch("os.path.isfile", side_effect=lambda p: "Tesseract-OCR" in p):
                    with patch("shutil.which", return_value=None):
                        bin_path = find_tesseract_binary()
                        self.assertIsNotNone(bin_path)
                        self.assertIn("tesseract.exe", bin_path.lower())

    # -------------------------------------------------------------------------
    # TEST 2: Printed Lab Report OCR & Parsing with Sample Report
    # -------------------------------------------------------------------------
    def test_02_sample_pdf_extraction_and_parsing(self):
        sample_pdf = PROJECT_ROOT / "sample_reports" / "sample_comprehensive_lab_report.pdf"
        self.assertTrue(sample_pdf.exists(), f"Sample PDF missing at {sample_pdf}")

        with open(sample_pdf, "rb") as f:
            pdf_bytes = f.read()

        raw_text, method = extract_report(pdf_bytes, "sample_comprehensive_lab_report.pdf")
        self.assertTrue(len(raw_text) > 50, "Extracted raw text should not be empty")
        self.assertIn("PDF", method)

        df = parse_lab_results(raw_text)
        self.assertIsInstance(df, pd.DataFrame)
        self.assertGreaterEqual(len(df), 5, f"Should parse at least 5 lab results from synthetic PDF, found {len(df)}")
        self.assertIn("test_name", df.columns)
        self.assertIn("value", df.columns)
        self.assertIn("category", df.columns)

    # -------------------------------------------------------------------------
    # TEST 3: Parser Resilience on Diverse Layouts
    # -------------------------------------------------------------------------
    def test_03_parser_diverse_formats(self):
        test_cases_text = """
        PATIENT INVESTIGATION REPORT
        Investigation               Observed Value   Units    Biological Reference
        Hemoglobin                  14.2             g/dL     12.0 - 15.5
        WBC Count                   : 7,500          /cumm    (4000 - 11000)
        Total Cholesterol           215              mg/dL    < 200
        eGFR                        > 60             mL/min   > 60
        Serum Creatinine            0.9              mg/dL    0.6 - 1.2
        Fasting Blood Sugar         110              mg/dL    70 - 99
        HbA1c                       : 6.8            %        [Normal: < 5.7]
        HIV 1&2 Antibody            Non-Reactive              Non-Reactive
        Serum Albumin               4.2              g/dL
        """

        df = parse_lab_results(test_cases_text)
        self.assertGreaterEqual(len(df), 7, f"Parser should handle tabular, colon, inequality, qualitative, and partial lines. Found: {len(df)}")

        test_names = df["test_name"].str.lower().tolist()
        self.assertTrue(any("hemoglobin" in t for t in test_names))
        self.assertTrue(any("cholesterol" in t for t in test_names))
        self.assertTrue(any("egfr" in t for t in test_names))
        self.assertTrue(any("creatinine" in t for t in test_names))
        self.assertTrue(any("glucose" in t or "sugar" in t for t in test_names))
        self.assertTrue(any("albumin" in t for t in test_names))

        # Check values
        egfr_row = df[df["test_name"].str.contains("eGFR", case=False)]
        self.assertFalse(egfr_row.empty)
        self.assertIn(">60", egfr_row.iloc[0]["value"])

    # -------------------------------------------------------------------------
    # TEST 4: Handwritten Prescription Gemini Vision Schema Validation
    # -------------------------------------------------------------------------
    def test_04_handwritten_prescription_schema(self):
        mock_rx_json = json.dumps({
            "document_type": "Handwritten Medical Prescription",
            "extracted_text": "Rx: Amoxicillin 500 mg 1-0-1 5 days after food",
            "doctor_information": {
                "name": "Dr. Sarah Jenkins",
                "qualification": "MBBS, MD",
                "registration_number": "MED-88492",
                "clinic_or_hospital": "St. Jude Clinic",
                "date": "14/11/2026",
                "contact": "+1-555-0199"
            },
            "patient_information": {
                "name": "John Doe",
                "age": "45",
                "gender": "Male"
            },
            "medications": [
                {
                    "medicine_name": "Amoxicillin",
                    "strength": "500 mg",
                    "dosage_form": "Capsule",
                    "frequency": "1-0-1 Twice daily",
                    "instructions": "After meals",
                    "duration": "5 days",
                    "quantity": "10 capsules",
                    "original_transcription": "Amoxicillin 500mg 1-0-1 x 5d p.c.",
                    "uncertainty": "Low",
                    "uncertainty_reason": "Clear print"
                }
            ],
            "uncertain_fields": [],
            "unreadable_content": []
        })

        test_img = Image.new("RGB", (200, 200), color=(255, 255, 255))

        with patch("google.genai.Client") as mock_client_cls:
            mock_client = MagicMock()
            mock_resp = MagicMock()
            mock_resp.text = mock_rx_json
            mock_client.models.generate_content.return_value = mock_resp
            mock_client_cls.return_value = mock_client

            result = analyze_prescription_with_gemini(test_img, api_key="test_dummy_key", language="English")

            self.assertTrue(result["success"])
            self.assertEqual(result["request_executed"], True)
            self.assertEqual(result["image_attached"], True)
            data = result["data"]
            self.assertIn("medications", data)
            self.assertEqual(len(data["medications"]), 1)
            self.assertEqual(data["medications"][0]["medicine_name"], "Amoxicillin")
            self.assertEqual(data["doctor_information"]["name"], "Dr. Sarah Jenkins")

    # -------------------------------------------------------------------------
    # TEST 5: Handwritten Laboratory Report Gemini Vision Schema Validation
    # -------------------------------------------------------------------------
    def test_05_handwritten_lab_report_schema(self):
        mock_lab_json = json.dumps({
            "document_type": "Handwritten Laboratory Report",
            "extracted_text": "Hb: 10.5 g/dL (12-16) Low\nWBC: 8200 /cumm Normal",
            "patient_information": {
                "name": "Mary Smith",
                "age": "32",
                "gender": "Female",
                "specimen_date": "20/11/2026"
            },
            "laboratory_parameters": [
                {
                    "test_name": "Hemoglobin",
                    "value": "10.5",
                    "unit": "g/dL",
                    "reference_range": "12.0 - 16.0",
                    "category": "Hematology",
                    "status": "Low",
                    "uncertainty": "Low",
                    "uncertainty_reason": "Legible script",
                    "original_transcription": "Hb: 10.5 g/dL (12-16) Low"
                },
                {
                    "test_name": "WBC Count",
                    "value": "8200",
                    "unit": "/cumm",
                    "reference_range": "4000 - 11000",
                    "category": "Hematology",
                    "status": "Normal",
                    "uncertainty": "Low",
                    "uncertainty_reason": "Legible script",
                    "original_transcription": "WBC: 8200 /cumm Normal"
                }
            ],
            "uncertain_fields": [],
            "unreadable_content": []
        })

        test_img = Image.new("RGB", (200, 200), color=(255, 255, 255))

        with patch("google.genai.Client") as mock_client_cls:
            mock_client = MagicMock()
            mock_resp = MagicMock()
            mock_resp.text = mock_lab_json
            mock_client.models.generate_content.return_value = mock_resp
            mock_client_cls.return_value = mock_client

            result = analyze_medical_document_with_gemini(
                test_img,
                doc_type="Handwritten Laboratory Report",
                api_key="test_dummy_key",
                language="English"
            )

            self.assertTrue(result["success"])
            self.assertEqual(result["mode_used"], "Handwritten Laboratory Report")
            data = result["data"]
            self.assertIn("laboratory_parameters", data)
            self.assertEqual(len(data["laboratory_parameters"]), 2)
            self.assertEqual(data["laboratory_parameters"][0]["test_name"], "Hemoglobin")
            self.assertEqual(data["laboratory_parameters"][0]["status"], "Low")

    # -------------------------------------------------------------------------
    # TEST 6: PDF to Image Conversion for Multi-page Documents
    # -------------------------------------------------------------------------
    def test_06_pdf_to_image_conversion(self):
        sample_pdf = PROJECT_ROOT / "sample_reports" / "sample_comprehensive_lab_report.pdf"
        with open(sample_pdf, "rb") as f:
            pdf_bytes = f.read()

        images = convert_upload_to_images(pdf_bytes, "sample.pdf")
        self.assertIsInstance(images, list)
        self.assertGreaterEqual(len(images), 1)
        self.assertIsInstance(images[0], Image.Image)
        self.assertGreater(images[0].width, 400)
        self.assertGreater(images[0].height, 400)

    # -------------------------------------------------------------------------
    # TEST 7: Cross-Platform Path Handling (SQLite & ReportLab PDF Export)
    # -------------------------------------------------------------------------
    def test_07_cross_platform_database_and_export(self):
        # Database persistence
        sample_df = pd.DataFrame([
            {"test_name": "Hemoglobin", "value": "14.2", "unit": "g/dL", "reference_range": "12-16", "status": "Within Report Range", "category": "Hematology", "confidence": "High"},
            {"test_name": "Glucose", "value": "115", "unit": "mg/dL", "reference_range": "70-99", "status": "Above Report Range", "category": "Metabolic", "confidence": "High"}
        ])

        rid = save_report("test_report.pdf", "Raw test text", sample_df)
        self.assertIsInstance(rid, int)
        self.assertGreater(rid, 0)

        record = get_report(rid)
        self.assertIsNotNone(record)
        self.assertEqual(record["filename"], "test_report.pdf")
        self.assertEqual(len(record["results"]), 2)

        # PDF Export cross-platform font check
        pdf_bytes = make_pdf(sample_df, "Educational health literacy summary.", "Test Clinical Report")
        self.assertIsInstance(pdf_bytes, bytes)
        self.assertGreater(len(pdf_bytes), 1000)
        self.assertTrue(pdf_bytes.startswith(b"%PDF"))

    # -------------------------------------------------------------------------
    # TEST 8: Multilingual Coverage Across 24+ Languages
    # -------------------------------------------------------------------------
    def test_08_multilingual_registry_coverage(self):
        self.assertGreaterEqual(len(LANGUAGE_REGISTRY), 24)

        expected_languages = [
            "English", "Tamil", "Hindi", "Telugu", "Malayalam", "Kannada",
            "Bengali", "Marathi", "Gujarati", "Punjabi", "Urdu", "Odia",
            "Assamese", "Spanish", "French", "German", "Arabic", "Chinese",
            "Japanese", "Korean", "Russian", "Portuguese", "Italian", "Turkish"
        ]

        for lang in expected_languages:
            self.assertIn(lang, LANGUAGE_REGISTRY, f"Language {lang} must be in LANGUAGE_REGISTRY")
            native = get_language_native_name(lang)
            self.assertIsNotNone(native)
            self.assertTrue(len(native) > 0)
            directive = get_language_directive(lang)
            self.assertIn(LANGUAGE_REGISTRY[lang]["native"], directive)


if __name__ == "__main__":
    unittest.main()
