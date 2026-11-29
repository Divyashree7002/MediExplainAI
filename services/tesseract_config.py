import os
import shutil
import sys
from pathlib import Path
from typing import Tuple, Optional

# Standard default Windows installation path
DEFAULT_WINDOWS_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

_cached_ready: Optional[bool] = None
_cached_status: Optional[str] = None

def find_tesseract_binary() -> Optional[str]:
    """
    Discovers the Tesseract OCR binary across Linux, macOS, and Windows.
    Checks environment variables, system PATH, standard Linux locations,
    macOS Homebrew directories, and standard Windows directories.
    """
    # 1. Environment variable override
    env_path = os.environ.get("TESSERACT_PATH") or os.environ.get("TESSERACT_CMD")
    if env_path and os.path.isfile(env_path):
        return env_path

    # 2. System PATH via shutil.which (standard on Linux / Streamlit Cloud & added Windows PATH)
    which_path = shutil.which("tesseract")
    if which_path and os.path.isfile(which_path):
        return which_path

    # 3. Platform-specific standard locations
    candidate_paths = []

    if sys.platform.startswith("win"):
        candidate_paths.extend([
            DEFAULT_WINDOWS_PATH,
            r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        ])
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            candidate_paths.append(str(Path(local_app_data) / "Programs" / "Tesseract-OCR" / "tesseract.exe"))
        user_profile = os.environ.get("USERPROFILE")
        if user_profile:
            candidate_paths.append(str(Path(user_profile) / "AppData" / "Local" / "Programs" / "Tesseract-OCR" / "tesseract.exe"))
    elif sys.platform == "darwin":
        candidate_paths.extend([
            "/opt/homebrew/bin/tesseract",
            "/usr/local/bin/tesseract",
            "/usr/bin/tesseract",
        ])
    else:
        # Linux (Debian, Ubuntu, Streamlit Cloud Debian container)
        candidate_paths.extend([
            "/usr/bin/tesseract",
            "/usr/local/bin/tesseract",
            "/usr/bin/tesseract-ocr",
            "/bin/tesseract",
        ])

    for p in candidate_paths:
        if p and os.path.exists(p) and os.path.isfile(p):
            return p

    return None


def configure_tesseract(force_refresh: bool = False) -> Tuple[bool, str]:
    """
    Configures pytesseract with verified cross-platform binary paths.
    Applies the path directly to pytesseract.pytesseract.tesseract_cmd.
    Returns: (is_configured, status_message)
    """
    global _cached_ready, _cached_status
    if not force_refresh and _cached_ready is not None:
        return _cached_ready, _cached_status or ""

    try:
        import pytesseract
    except ImportError:
        _cached_ready = False
        _cached_status = "pytesseract Python package is not installed."
        return _cached_ready, _cached_status

    selected_path = find_tesseract_binary()

    if selected_path:
        pytesseract.pytesseract.tesseract_cmd = selected_path

        # Add directory containing tesseract binary to PATH if needed
        tess_dir = os.path.dirname(selected_path)
        current_path = os.environ.get("PATH", "")
        if tess_dir and tess_dir not in current_path:
            os.environ["PATH"] = tess_dir + os.pathsep + current_path

        # Configure TESSDATA_PREFIX if not already set
        if "TESSDATA_PREFIX" not in os.environ:
            possible_tessdata = [
                os.path.join(tess_dir, "tessdata"),
                "/usr/share/tesseract-ocr/5/tessdata",
                "/usr/share/tesseract-ocr/4.00/tessdata",
                "/usr/share/tessdata",
                "/usr/local/share/tessdata",
            ]
            for td in possible_tessdata:
                if os.path.isdir(td):
                    os.environ["TESSDATA_PREFIX"] = td
                    break

        _cached_ready = True
        _cached_status = f"Tesseract OCR Ready ({selected_path})"
        return _cached_ready, _cached_status

    if sys.platform.startswith("win"):
        msg = (
            "Tesseract executable not found. On Windows, please install Tesseract OCR "
            "(e.g., to 'C:\\Program Files\\Tesseract-OCR\\tesseract.exe') or set the TESSERACT_PATH environment variable."
        )
    else:
        msg = (
            "Tesseract executable not found. On Linux / Streamlit Community Cloud, please ensure 'packages.txt' "
            "at repository root includes 'tesseract-ocr' and 'tesseract-ocr-eng'."
        )

    _cached_ready = False
    _cached_status = msg
    return _cached_ready, _cached_status


def is_tesseract_available() -> bool:
    """Convenience checker for UI badges and diagnostics."""
    ready, _ = configure_tesseract()
    return ready


# Run configuration once on module load
is_ready, tesseract_status = configure_tesseract()
