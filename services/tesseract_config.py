import os
import shutil
from pathlib import Path
from typing import Tuple

DEFAULT_WINDOWS_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

def configure_tesseract() -> Tuple[bool, str]:
    """
    Configures pytesseract with the verified Tesseract OCR binary path on Windows.
    Applies the path directly to pytesseract.pytesseract.tesseract_cmd before any OCR operation.
    Returns: (is_configured, status_message)
    """
    try:
        import pytesseract
    except ImportError:
        return False, "pytesseract Python package is not installed."

    candidate_paths = [
        DEFAULT_WINDOWS_PATH,
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        os.environ.get("TESSERACT_PATH", ""),
        shutil.which("tesseract") or ""
    ]

    selected_path = None
    for p in candidate_paths:
        if p and os.path.exists(p) and os.path.isfile(p):
            selected_path = p
            break

    if selected_path:
        pytesseract.pytesseract.tesseract_cmd = selected_path

        # Also add directory to PATH for any sub-processes
        tess_dir = os.path.dirname(selected_path)
        if tess_dir not in os.environ.get("PATH", ""):
            os.environ["PATH"] = tess_dir + os.pathsep + os.environ.get("PATH", "")

        # Set TESSDATA_PREFIX if tessdata folder exists
        tessdata = os.path.join(tess_dir, "tessdata")
        if os.path.exists(tessdata) and "TESSDATA_PREFIX" not in os.environ:
            os.environ["TESSDATA_PREFIX"] = tessdata

        try:
            ver = pytesseract.get_tesseract_version()
            return True, f"Tesseract OCR v{ver} ({selected_path})"
        except Exception as e:
            return False, f"Tesseract binary found at {selected_path} but failed to respond: {e}"

    return False, "Tesseract executable not found. Please install Tesseract OCR to 'C:\\Program Files\\Tesseract-OCR\\tesseract.exe'."

# Run configuration at module import
is_ready, tesseract_status = configure_tesseract()
