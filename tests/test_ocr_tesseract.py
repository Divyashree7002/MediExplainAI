import os
import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

# Add project root
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from services.tesseract_config import configure_tesseract, is_ready, tesseract_status
from services.ocr_service import _ocr_image
from services.handwritten_ocr_service import extract_handwritten_ocr

def test_tesseract():
    print("=== Testing Tesseract OCR Configuration ===")
    
    # 1. Verify Configuration
    ok, status = configure_tesseract()
    print(f"Status: {status}")
    assert ok, f"Tesseract configuration failed: {status}"

    # 2. Create test image with clear text
    img = Image.new("RGB", (500, 150), color="white")
    draw = ImageDraw.Draw(img)
    draw.text((20, 30), "Hemoglobin 13.5 g/dL 12.0 - 15.5", fill="black")
    draw.text((20, 70), "Fasting Glucose 95 mg/dL 70 - 99", fill="black")

    # 3. Test _ocr_image in ocr_service
    text, method = _ocr_image(img)
    print(f"✓ Standard OCR Output ({method}):\n{text}")
    assert "Hemoglobin" in text or "Glucose" in text, f"Failed to extract text: {text}"
    assert method == "Tesseract OCR", f"Expected Tesseract OCR, got {method}"

    # 4. Test extract_handwritten_ocr in handwritten_ocr_service
    hw_res = extract_handwritten_ocr(img)
    print(f"✓ Handwritten OCR Output ({hw_res['engine']}):\n{hw_res['text']}")
    assert "Hemoglobin" in hw_res['text'] or "Glucose" in hw_res['text']
    assert not hw_res['text'].startswith("OCR Error: tesseract is not installed")

    print("\n🎉 TESSERACT OCR INTEGRATION TEST PASSED WITH 100% SUCCESS!")

if __name__ == "__main__":
    test_tesseract()
