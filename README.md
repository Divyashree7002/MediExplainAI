# 🧬 MediExplain AI · Multimodal Medical Lab Report & Prescription Explainer

> **Clinical-Grade Medical Intelligence with Multi-Stage OCR, Gemini Multimodal Vision, Medical Knowledge Retrieval (RAG), 26-Language Translation, and Non-Diagnostic Safety Guardrails.**

Designed with a modern health-tech startup aesthetic, **MediExplain AI** translates complex medical laboratory reports and handwritten doctor prescriptions into clear, empathetic, and strictly guardrailed educational summaries across **26 languages** (English, Tamil, Hindi, Telugu, Malayalam, Kannada, Bengali, Marathi, Gujarati, Punjabi, Urdu, Spanish, French, German, and more).

Deployed on Streamlit Community Cloud: [https://mediexplainai-yss24pny3grgcckzpyq74.streamlit.app](https://mediexplainai-yss24pny3grgcckzpyq74.streamlit.app)

---

## 🌟 Key Innovations & Features

### 1. 🔬 Robust Multi-Stage OCR Pipeline & PyTorch DLL Isolation
- **Cross-Platform OCR Architecture**: Runs seamlessly on Windows 11, macOS, and Linux (Streamlit Community Cloud).
- **Tesseract OCR (Primary)**: Automatically discovers and configures Tesseract binaries (`/usr/bin/tesseract` on Linux or `C:\Program Files\Tesseract-OCR\tesseract.exe` on Windows).
- **Multi-Strategy Image Preprocessing**:
  - CLAHE (Contrast Limited Adaptive Histogram Equalization) and unsharp masking for faint text and low-contrast thermal paper.
  - Adaptive Gaussian and Otsu binarization for photocopied or faxed records.
  - Automatic document deskew and boundary cropping.
  - Multi-mode PSM evaluation (`--psm 6`, `--psm 3`, `--psm 11`) scored by clinical keyword density.
- **PyTorch DLL Isolation**: Safely catches `OSError` (such as `c10.dll` WinError 1114 initialization issues on Windows 11) with non-blocking graceful fallback so the application never crashes.
- **Dual Ingestion Paths on Page 2 ("Upload & OCR")**:
  - `⚡ Extract with Local OCR`: Instant on-device OCR using Tesseract.
  - `🤖 Extract with Gemini AI Vision`: Direct multimodal AI analysis for difficult, low-contrast, or handwritten reports.

### 2. ✍️ Handwritten Prescription & Clinical Note Recognition (Gemini Vision)
- **Authentic Cursive Prescriptions**: Includes three synthetic, privacy-safe demo prescriptions (`demo_assets/prescriptions/`):
  1. *Sai Clinic*: Metformin, Glimepiride, and Atorvastatin diabetes regimen with Indian clinical layout.
  2. *Riverside Practice*: Amoxicillin capsules and Ibuprofen acute infection prescription.
  3. *Amoxicillin Note*: Augmentin (Amoxicillin/Clavulanate) and Paracetamol urgent care note.
- **Gemini Multimodal Vision**: Transcribes cursive handwriting, detects medication names, strengths, dosages, Sig directions, and clinician signatures.
- **Qualitative Uncertainty Flagging**: Visual indicators flag faint or ambiguous handwriting for mandatory pharmacist verification.

### 3. 🌐 Complete 26-Language Multilingual Support
- Supports 26 languages including English, Tamil (தமிழ்), Hindi (हिन्दी), Telugu (తెలుగు), Malayalam (മലയാളം), Kannada (ಕನ್ನಡ), Bengali (বাংলা), Marathi (मराठी), Gujarati (ગુજરાતી), Punjabi (ਪੰਜਾਬੀ), Urdu (اردو), Spanish (Español), French (Français), German (Deutsch), Arabic (العربية), Chinese (中文), Japanese (日本語), and more.
- **Number & Parameter Preservation**: Never alters clinical test names, numerical values, units, or reference intervals.
- Full support across Report Explanations, Conversational Chatbot, Glossary, and Doctor Consultation Question Guides.

### 4. 🛡️ Clinical Safety Guardrails & Biological Range Engine
- Deterministic reference interval validation classifying metrics into:
  - 🟢 **Within Stated Range**
  - 🟡 **Below Report Range**
  - 🔴 **Above Report Range**
  - ⚪ **Range Not Detected / Indeterminate**
- **Core Safety Guardrails**:
  1. **Strict Prohibition of Diagnosis:** Never assigns diagnostic disease labels.
  2. **No Unsolicited Pharmaceutical Prescriptions:** Strictly prevents therapy alterations.
  3. **No Hallucinated Citations:** Explanations cite verified medical literature (WHO, MedlinePlus, NIH, LOINC).
  4. **Mandatory Clinician Consultation:** Prepares customized doctor-facing questions for patient visits.

---

## 🚀 Quick Start Guide

### 1. Prerequisites
- Python 3.10 or 3.11 installed.
- (Optional for local OCR) [Tesseract OCR for Windows](https://github.com/UB-Mannheim/tesseract/wiki) installed to `C:\Program Files\Tesseract-OCR\`.

### 2. Installation
```powershell
# Navigate to project directory
cd MediExplainAI

# Install Python dependencies
pip install -r requirements.txt
```

### 3. Configure Gemini API Key
Create or edit `.env` in the project root:
```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-2.5-flash
```

### 4. Run the Application
```powershell
streamlit run app.py
```
Open your browser to `http://localhost:8501`.

---

## 🧪 Automated Test Verification Suites

Run the complete test suite:
```powershell
# 1. Prescription presets verification
python tests/test_prescription_presets.py

# 2. Tesseract OCR integration test
python tests/test_ocr_tesseract.py

# 3. Streamlit Cloud deployment readiness check
python tests/test_cloud_deployment_readiness.py

# 4. Multilingual chatbot & emergency symptom interceptor
python tests/test_multilingual_chatbot.py

# 5. Multilingual services verification
python tests/test_multilingual_services.py

# 6. Full end-to-end clinical pipeline verification
python tests/test_full_pipeline.py
```
All 6 verification test suites pass with 100% success.
