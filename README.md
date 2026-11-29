# 🧬 MediExplain AI · Multimodal Medical Lab Report Explainer

> **Clinical-Grade Laboratory Intelligence with Multimodal OCR, Medical Knowledge Retrieval (RAG), and Non-Diagnostic Safety Guardrails.**

Designed with a modern health-tech startup aesthetic, **MediExplain AI** translates complex medical laboratory reports into clear, empathetic, and strictly guardrailed educational summaries in **English** and **தமிழ் (Tamil)**.

---

## 🌟 Key Innovations & Features

### 1. 🔬 Multimodal Document Ingestion & High-Fidelity OCR
- Accepts clinical reports in **PDF (digital or scanned)**, **PNG**, **JPG**, and **JPEG** formats.
- Dual-engine architecture:
  - **PyMuPDF (fitz)**: Instant vector stream extraction for born-digital clinical PDFs.
  - **OpenCV + EasyOCR**: Image enhancement (contrast adjustment, bilateral denoising, adaptive thresholding) for photographed/scanned records.
- Conservative pattern parser capturing:
  - **Parameter Name** (e.g., Hemoglobin, Fasting Glucose, TSH)
  - **Measured Value & Units** (e.g., `11.2 g/dL`, `118 mg/dL`)
  - **Biological Reference Interval** (e.g., `12.0 - 15.5`)
- Full interactive **parameter review & manual calibration editor**.

### 2. 🛡️ Clinical Safety Guardrails & Biological Range Engine
- Deterministic reference interval validation classifying metrics into:
  - 🟢 **Within Stated Range**
  - 🟡 **Below Report Range**
  - 🔴 **Above Report Range**
  - ⚪ **Range Not Detected / Indeterminate**
- **Five Core Safety Guardrails**:
  1. **Strict Prohibition of Diagnosis:** Never assigns disease labels or diagnostics.
  2. **No Pharmaceutical Prescriptions or Dosages:** Strictly prevents therapy instructions.
  3. **No Hallucinated Citations:** Explanations cite only verified medical literature.
  4. **Biological Context Awareness:** Reminds patients that normal physiological fluctuations occur (diet, hydration, sleep, assay variance).
  5. **Mandatory Clinician Consultation:** Generates constructive, doctor-facing questions for patient-physician dialogue.

### 3. 📚 Semantic RAG Medical Knowledge Base
- Curated reference documentation from trusted clinical authorities (**WHO**, **MedlinePlus**, **NIH**, **LOINC**).
- Dynamic keyword & semantic retrieval surfacing contextual physiological notes for:
  - Complete Blood Count (CBC) & Hematology
  - Comprehensive Metabolic Panel (CMP/BMP)
  - Lipid Profile & Cardiovascular Risk Factors
  - Kidney & Renal Function Tests (Creatinine, BUN, eGFR)
  - Liver Function Tests (Bilirubin, SGOT, SGPT, ALP)
  - Thyroid Profile (TSH, FT3, FT4)
  - Essential Vitamins & Inflammatory Biomarkers

### 4. 🌐 Multilingual AI Synthesis (English & தமிழ்)
- Integrated with **Google Gemini Generative AI** (Gemini 2.5 Flash / 1.5 Flash).
- Generates structured, patient-friendly explanations in **English** or **தமிழ் (Tamil)**.
- **Graceful Degradation:** If `GEMINI_API_KEY` is not configured, the system synthesizes grounded educational summaries directly from the local RAG knowledge base without hallucinating or producing fake explanations.

### 5. 📊 Interactive Visual Analytics & Professional Exports
- **Plotly Interactive Charts**: Donut charts for range distributions and parameter deviation bar charts.
- **Persistent SQLite Database**: Stores historical reports with full audit trails.
- **Professional Clinical PDF Export**: ReportLab-powered executive summary complete with clinical styling, status tables, and medical disclaimer banners.
- **CSV Data Export**: One-click spreadsheet export.

---

## 🎨 Modern Health-Tech Design System
- **Palette**: Clinical mint green (`#10B981`), ocean teal (`#0D9488`), sky blue (`#0284C7`), crisp white (`#FFFFFF`), and dark slate (`#0F172A`).
- **Typography**: Google Fonts *Plus Jakarta Sans* and *Outfit*.
- **Components**: Glassmorphism cards, glowing status pills, and micro-interactions.

---

## 🚀 Quick Start Guide

### 1. Prerequisites
- Python 3.10 or 3.11 installed.

### 2. Installation
```bash
# Navigate to project directory
cd MediExplainAI

# Install dependencies
pip install -r requirements.txt
```

### 3. Configure Gemini API Key (Optional)
Create or edit `.env` in the project root:
```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-2.5-flash
```
*(Note: If no API key is provided, MediExplain AI operates using its local RAG knowledge engine).*

### 4. Run MediExplain AI
```bash
streamlit run app.py
```
Open your browser to `http://localhost:8501`.

---

## 🧪 Running Automated Tests
To run the automated end-to-end verification suite:
```bash
python tests/test_full_pipeline.py
```
This tests OCR extraction, rule-based parsing, biological range validation, RAG retrieval, bilingual explanation generation, SQLite persistence, and PDF creation with 100% pass verification.
