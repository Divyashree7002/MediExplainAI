import os
import io
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image

from services.ocr_service import extract_report
from services.parser import parse_lab_results
from services.validation import validate_results
from services.rag_service import retrieve_context
from services.ai_service import explain_report
from services.database import init_db, save_report, list_reports, get_report, delete_report
from services.export_service import make_pdf
from services.handwritten_ocr_service import (
    preprocess_handwritten_image,
    detect_document_style,
    extract_handwritten_ocr,
    get_trocr_pipeline
)
from services.image_preprocessor import preprocess_medical_image
from services.medical_corrector import correct_medical_terminology
from services.chat_service import generate_chat_response
from services.comparison_service import compare_two_reports
from services.timeline_service import extract_timeline_data, plot_test_trend
from services.consultation_service import generate_consultation_guide, make_consultation_pdf
from services.summary_service import generate_report_summary
from services.gemini_vision_service import (
    get_gemini_api_key,
    is_gemini_configured,
    convert_upload_to_images,
    analyze_prescription_with_gemini,
    analyze_handwritten_lab_report_with_gemini,
    analyze_medical_document_with_gemini
)
from services.document_classifier import classify_medical_document, DOCUMENT_CATEGORIES
from services.prescription_parser import parse_prescription_text
from services.tesseract_config import configure_tesseract, tesseract_status, is_tesseract_available
from services.multilingual_service import (
    LANGUAGE_REGISTRY,
    detect_language,
    get_voice_code,
    get_language_list,
    get_language_native_name,
    get_language_directive
)
from services.translations import t

# Initialize application configuration & Tesseract binary
configure_tesseract()
ROOT = Path(__file__).parent
st.set_page_config(
    page_title="MediExplain AI · Clinical Lab Report Explainer",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize database schema
init_db()

# Premium Health-Tech UI Design System & Styling
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=Outfit:wght@500;600;700;800&display=swap');

:root {
    --primary-teal: #0d9488;
    --primary-teal-dark: #0f766e;
    --mint-500: #10b981;
    --soft-blue: #0284c7;
    --bg-main: #f8fafc;
    --card-bg: #ffffff;
    --text-dark: #0f172a;
    --text-muted: #64748b;
    --border-subtle: #e2e8f0;
}

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    color: #0f172a;
}

.stApp {
    background: radial-gradient(circle at 10% 0%, #ecfdf5 0%, #f8fafc 40%, #f0f9ff 100%);
}

[data-testid="stSidebar"] {
    background: #ffffff !important;
    border-right: 1px solid #e2e8f0;
}

/* Sidebar Branding Header */
.sidebar-brand {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 12px 0 20px 0;
    border-bottom: 1px solid #f1f5f9;
    margin-bottom: 16px;
}
.sidebar-logo {
    width: 42px;
    height: 42px;
    background: linear-gradient(135deg, #0d9488, #10b981);
    border-radius: 12px;
    display: flex;
    align-items: center;
    justify-content: center;
    color: white;
    font-size: 22px;
    box-shadow: 0 4px 12px rgba(13, 148, 136, 0.25);
}
.sidebar-title {
    font-family: 'Outfit', sans-serif;
    font-size: 1.25rem;
    font-weight: 800;
    color: #0f172a;
    letter-spacing: -0.02em;
    line-height: 1.1;
}
.sidebar-subtitle {
    font-size: 0.75rem;
    font-weight: 600;
    color: #0d9488;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

/* Hero Section */
.hero-container {
    background: linear-gradient(135deg, #0f2942 0%, #0f766e 55%, #10b981 100%);
    border-radius: 24px;
    padding: 34px 38px;
    color: white;
    margin-bottom: 24px;
    box-shadow: 0 20px 35px -10px rgba(13, 148, 136, 0.25);
    position: relative;
    overflow: hidden;
}
.hero-container::after {
    content: "";
    position: absolute;
    right: -30px;
    bottom: -40px;
    width: 240px;
    height: 240px;
    background: radial-gradient(circle, rgba(255,255,255,0.12) 0%, transparent 70%);
    border-radius: 50%;
}
.hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(255, 255, 255, 0.16);
    backdrop-filter: blur(8px);
    border: 1px solid rgba(255, 255, 255, 0.25);
    padding: 6px 14px;
    border-radius: 9999px;
    font-size: 0.8rem;
    font-weight: 700;
    color: #d1fae5;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-bottom: 12px;
}
.hero-title {
    font-family: 'Outfit', sans-serif;
    font-size: 2.2rem;
    font-weight: 800;
    line-height: 1.15;
    margin: 0 0 10px 0;
    color: #ffffff;
    letter-spacing: -0.02em;
}
.hero-desc {
    font-size: 1.05rem;
    line-height: 1.5;
    color: #e2e8f0;
    max-width: 820px;
    margin: 0 0 18px 0;
}
.hero-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
}
.hero-pill {
    background: rgba(255, 255, 255, 0.12);
    border: 1px solid rgba(255, 255, 255, 0.18);
    border-radius: 10px;
    padding: 5px 12px;
    font-size: 0.8rem;
    font-weight: 600;
    color: #f8fafc;
}

/* Stat & Feature Cards */
.stat-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 18px;
    padding: 20px 22px;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.03);
    transition: all 0.2s ease;
    height: 100%;
}
.stat-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 12px 24px -6px rgba(13, 148, 136, 0.12);
    border-color: #99f6e4;
}
.stat-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 12px;
}
.stat-icon {
    width: 38px;
    height: 38px;
    border-radius: 10px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 18px;
}
.stat-val {
    font-family: 'Outfit', sans-serif;
    font-size: 2rem;
    font-weight: 800;
    color: #0f172a;
    line-height: 1;
    margin-bottom: 4px;
}
.stat-label {
    font-size: 0.85rem;
    font-weight: 600;
    color: #64748b;
}

/* Section Containers */
.glass-panel {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 20px;
    padding: 24px;
    margin-bottom: 24px;
    box-shadow: 0 6px 20px -4px rgba(15, 23, 42, 0.04);
}
.section-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 18px;
    padding-bottom: 12px;
    border-bottom: 1px solid #f1f5f9;
}
.section-title {
    font-family: 'Outfit', sans-serif;
    font-size: 1.25rem;
    font-weight: 700;
    color: #0f172a;
    display: flex;
    align-items: center;
    gap: 8px;
}

/* Clinical Badges */
.badge-normal {
    background: #dcfce7;
    color: #15803d;
    padding: 4px 10px;
    border-radius: 6px;
    font-size: 0.78rem;
    font-weight: 700;
    display: inline-block;
}
.badge-high {
    background: #fee2e2;
    color: #b91c1c;
    padding: 4px 10px;
    border-radius: 6px;
    font-size: 0.78rem;
    font-weight: 700;
    display: inline-block;
}
.badge-low {
    background: #fef3c7;
    color: #b45309;
    padding: 4px 10px;
    border-radius: 6px;
    font-size: 0.78rem;
    font-weight: 700;
    display: inline-block;
}

/* Notice Box */
.safety-alert {
    background: #fef2f2;
    border: 1px solid #fecaca;
    border-left: 4px solid #ef4444;
    border-radius: 12px;
    padding: 14px 18px;
    color: #991b1b;
    font-size: 0.88rem;
    margin-bottom: 20px;
    line-height: 1.45;
}

.info-banner {
    background: #f0fdfa;
    border: 1px solid #ccfbf1;
    border-left: 4px solid #0d9488;
    border-radius: 12px;
    padding: 14px 18px;
    color: #0f766e;
    font-size: 0.88rem;
    margin-bottom: 20px;
    line-height: 1.45;
}

/* Citations Card */
.citation-box {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 12px 14px;
    margin-top: 8px;
    transition: all 0.2s;
}
.citation-box:hover {
    border-color: #0d9488;
    background: #ffffff;
}

/* Custom button styling */
.stButton>button {
    border-radius: 12px;
    font-weight: 700;
    padding: 8px 18px;
    transition: all 0.2s;
    border: none;
}
.stButton>button[kind="primary"] {
    background: linear-gradient(135deg, #0d9488, #10b981) !important;
    color: white !important;
    box-shadow: 0 4px 14px rgba(13, 148, 136, 0.25);
}
.stButton>button[kind="primary"]:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 20px rgba(13, 148, 136, 0.35);
}

/* Chat Bubbles */
.chat-user {
    background: #f0fdfa;
    border: 1px solid #ccfbf1;
    border-radius: 16px 16px 2px 16px;
    padding: 14px 18px;
    margin-bottom: 12px;
    color: #0f2942;
    align-self: flex-end;
}
.chat-assistant {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 16px 16px 16px 2px;
    padding: 16px 20px;
    margin-bottom: 14px;
    color: #0f172a;
    box-shadow: 0 2px 8px rgba(0,0,0,0.02);
}
</style>
""", unsafe_allow_html=True)

# Application Session State
if "results" not in st.session_state:
    st.session_state.results = None
if "raw_text" not in st.session_state:
    st.session_state.raw_text = ""
if "report_id" not in st.session_state:
    st.session_state.report_id = None
if "filename" not in st.session_state:
    st.session_state.filename = None
if "ocr_method" not in st.session_state:
    st.session_state.ocr_method = "Pending"
if "explanation" not in st.session_state:
    st.session_state.explanation = ""
if "sources" not in st.session_state:
    st.session_state.sources = []
if "ai_mode" not in st.session_state:
    st.session_state.ai_mode = ""
if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []
if "handwritten_img" not in st.session_state:
    st.session_state.handwritten_img = None
if "voice_transcript" not in st.session_state:
    st.session_state.voice_transcript = ""
if "prescription_data" not in st.session_state:
    st.session_state.prescription_data = None
if "doc_classification" not in st.session_state:
    st.session_state.doc_classification = None
if "gemini_prescription_result" not in st.session_state:
    st.session_state.gemini_prescription_result = None
if "custom_gemini_api_key" not in st.session_state:
    st.session_state.custom_gemini_api_key = ""
if "selected_preset_name" not in st.session_state:
    st.session_state.selected_preset_name = None

# Sidebar Navigation & System Health
with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
        <div class="sidebar-logo">🧬</div>
        <div>
            <div class="sidebar-title">MediExplain AI</div>
            <div class="sidebar-subtitle">Clinical Intelligence</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Core Navigation
    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Upload & OCR",
            "Handwritten OCR",
            "Medical AI Chatbot",
            "Safety & Analytics",
            "AI Explanation & Summary",
            "Report Comparison",
            "Health Timeline",
            "Doctor Consultation",
            "Report History",
            "About & Guardrails"
        ],
        label_visibility="collapsed"
    )

    st.markdown("<hr style='margin: 12px 0; border: none; border-top: 1px solid #f1f5f9;'>", unsafe_allow_html=True)

    # Global Language Selector
    app_lang_options = list(LANGUAGE_REGISTRY.keys())
    saved_global_lang = st.session_state.get("app_language", "English")
    saved_global_idx = app_lang_options.index(saved_global_lang) if saved_global_lang in app_lang_options else 0

    app_lang = st.selectbox(
        "🌐 Global Language / மொழி",
        options=app_lang_options,
        index=saved_global_idx,
        format_func=lambda k: f"{LANGUAGE_REGISTRY[k]['native']} ({k})" if k != "Auto" and LANGUAGE_REGISTRY[k]['native'] != k else (LANGUAGE_REGISTRY[k]['native'] if k == "Auto" else k),
        key="app_language",
        help="Select preferred language applied across all AI reports, chatbot, summaries, and prescriptions."
    )

    st.markdown(f"""
    <div style="font-size:0.75rem; color:#0f766e; background:#f0fdfa; border:1px solid #ccfbf1; border-radius:8px; padding:4px 8px; margin-top:-6px; margin-bottom:8px;">
        🌐 Active Response Language: <b>{get_language_native_name(app_lang)}</b>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<hr style='margin: 12px 0; border: none; border-top: 1px solid #f1f5f9;'>", unsafe_allow_html=True)

    # System Status Widget
    history = list_reports()
    has_gemini = is_gemini_configured()
    tess_ready, tess_msg = configure_tesseract()

    st.markdown(f"""
    <div style="background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 14px; padding: 14px; margin-bottom: 14px;">
        <div style="font-size: 0.72rem; font-weight: 700; color: #64748b; text-transform: uppercase; margin-bottom: 8px;">System Status</div>
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
            <span style="font-size: 0.8rem; color: #334155;">Database:</span>
            <span style="font-size: 0.8rem; font-weight: 700; color: #0d9488;">● SQLite ({len(history)})</span>
        </div>
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
            <span style="font-size: 0.8rem; color: #334155;">Tesseract OCR:</span>
            <span style="font-size: 0.8rem; font-weight: 700; color: {'#10b981' if tess_ready else '#ef4444'};" title="{tess_msg}">
                {'● Online' if tess_ready else '○ Offline'}
            </span>
        </div>
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
            <span style="font-size: 0.8rem; color: #334155;">Gemini Vision:</span>
            <span style="font-size: 0.8rem; font-weight: 700; color: {'#10b981' if has_gemini else '#f59e0b'};">
                {'● Ready' if has_gemini else '○ Key Not Set'}
            </span>
        </div>
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
            <span style="font-size: 0.8rem; color: #334155;">RAG Engine:</span>
            <span style="font-size: 0.8rem; font-weight: 700; color: #10b981;">● Active</span>
        </div>
        <div style="display: flex; justify-content: space-between; align-items: center;">
            <span style="font-size: 0.8rem; color: #334155;">Prescription Engine:</span>
            <span style="font-size: 0.8rem; font-weight: 700; color: {'#0d9488' if has_gemini else '#d97706'};">● {'Gemini Vision (Ready)' if has_gemini else 'Gemini Vision (Key Needed)'}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if not has_gemini:
        with st.expander("🔑 Configure Gemini Key", expanded=False):
            st.caption("Paste API key from Google AI Studio:")
            side_key = st.text_input("Gemini API Key", type="password", key="side_gemini_input")
            if side_key:
                st.session_state.custom_gemini_api_key = side_key.strip()
                st.success("API Key updated!")
                st.rerun()

    # Active Report Widget
    if st.session_state.filename:
        st.markdown(f"""
        <div style="background: #f0fdfa; border: 1px solid #99f6e4; border-radius: 12px; padding: 10px 12px; margin-bottom: 12px;">
            <div style="font-size: 0.72rem; font-weight: 700; color: #0d9488; text-transform: uppercase;">Active Report</div>
            <div style="font-size: 0.85rem; font-weight: 700; color: #0f2942; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;">
                📄 {st.session_state.filename}
            </div>
            <div style="font-size: 0.75rem; color: #64748b;">
                {len(st.session_state.results) if st.session_state.results is not None else 0} parameters analyzed
            </div>
        </div>
        """, unsafe_allow_html=True)

    # Guardrail Certification Badge
    st.markdown("""
    <div style="background: #fef2f2; border: 1px solid #fecaca; border-radius: 12px; padding: 10px; font-size: 0.75rem; color: #991b1b; text-align: center;">
        🛡️ <b>Certified Non-Diagnostic</b><br/>Educational health literacy only.
    </div>
    """, unsafe_allow_html=True)


# Helper: Render Executive Metrics
def render_metrics_summary(df: pd.DataFrame):
    if df is None or df.empty:
        return
    total = len(df)
    within = int((df["status"] == "Within Report Range").sum())
    outside = int(df["status"].isin(["Below Report Range", "Above Report Range"]).sum())
    unknown = total - within - outside

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-header">
                <span class="stat-label">Total Extracted Tests</span>
                <div class="stat-icon" style="background:#e0f2fe; color:#0284c7;">🔬</div>
            </div>
            <div class="stat-val">{total}</div>
            <div style="font-size: 0.75rem; color: #64748b;">Parameters identified</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-header">
                <span class="stat-label">Within Reference Interval</span>
                <div class="stat-icon" style="background:#dcfce7; color:#15803d;">✓</div>
            </div>
            <div class="stat-val" style="color:#15803d;">{within}</div>
            <div style="font-size: 0.75rem; color: #15803d; font-weight:600;">{(within/total*100):.0f}% standard physiological range</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-header">
                <span class="stat-label">Outside Reference Interval</span>
                <div class="stat-icon" style="background:#fee2e2; color:#b91c1c;">⚠️</div>
            </div>
            <div class="stat-val" style="color:#b91c1c;">{outside}</div>
            <div style="font-size: 0.75rem; color: #b91c1c; font-weight:600;">Flagged for clinician dialogue</div>
        </div>
        """, unsafe_allow_html=True)
    with col4:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-header">
                <span class="stat-label">Range Not Detected</span>
                <div class="stat-icon" style="background:#f1f5f9; color:#64748b;">ℹ</div>
            </div>
            <div class="stat-val" style="color:#64748b;">{unknown}</div>
            <div style="font-size: 0.75rem; color: #64748b;">Requires manual interval check</div>
        </div>
        """, unsafe_allow_html=True)
    st.write("")


# ==============================================================================
# PAGE 1: DASHBOARD
# ==============================================================================
if page == "Dashboard":
    st.markdown("""
    <div class="hero-container">
        <div class="hero-badge">✦ Clinical Intelligence & Education Platform</div>
        <h1 class="hero-title">Multimodal Medical Lab Report Explainer</h1>
        <p class="hero-desc">
            Transform complex clinical laboratory reports and handwritten prescriptions into clear, empathetic, and strictly guardrailed explanations.
            Powered by high-accuracy image preprocessing, OCR, medical semantic RAG, and dual-language AI synthesis in English & தமிழ்.
        </p>
        <div class="hero-pills">
            <span class="hero-pill">✓ Optical Character Recognition</span>
            <span class="hero-pill">✓ Handwritten OCR (TrOCR)</span>
            <span class="hero-pill">✓ Conversational Medical Chatbot</span>
            <span class="hero-pill">✓ Historical Report Comparison</span>
            <span class="hero-pill">✓ Health Trend Timeline</span>
            <span class="hero-pill">✓ Bilingual English & தமிழ்</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Key Statistics Grid
    stat_col1, stat_col2, stat_col3, stat_col4 = st.columns(4)
    with stat_col1:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-header">
                <span class="stat-label">Reports Ingested</span>
                <div class="stat-icon" style="background:#ccfbf1; color:#0f766e;">📑</div>
            </div>
            <div class="stat-val">{len(history)}</div>
            <div style="font-size:0.75rem; color:#0d9488; font-weight:600;">Saved in local encrypted SQLite</div>
        </div>
        """, unsafe_allow_html=True)
    with stat_col2:
        st.markdown("""
        <div class="stat-card">
            <div class="stat-header">
                <span class="stat-label">Multimodal Ingestion</span>
                <div class="stat-icon" style="background:#e0f2fe; color:#0284c7;">📷</div>
            </div>
            <div class="stat-val">PDF + IMG</div>
            <div style="font-size:0.75rem; color:#0284c7; font-weight:600;">Printed & Handwritten (TrOCR)</div>
        </div>
        """, unsafe_allow_html=True)
    with stat_col3:
        st.markdown("""
        <div class="stat-card">
            <div class="stat-header">
                <span class="stat-label">Conversational AI</span>
                <div class="stat-icon" style="background:#dcfce7; color:#15803d;">💬</div>
            </div>
            <div class="stat-val">RAG Chat</div>
            <div style="font-size:0.75rem; color:#15803d; font-weight:600;">Context-Aware + Voice Assistant</div>
        </div>
        """, unsafe_allow_html=True)
    with stat_col4:
        st.markdown("""
        <div class="stat-card">
            <div class="stat-header">
                <span class="stat-label">Safety Compliance</span>
                <div class="stat-icon" style="background:#fef3c7; color:#b45309;">🛡️</div>
            </div>
            <div class="stat-val">100%</div>
            <div style="font-size:0.75rem; color:#b45309; font-weight:600;">Strict Non-Diagnostic Guardrails</div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    # Recent activity and Sandbox
    col_a, col_b = st.columns([1.2, 0.8], gap="large")

    with col_a:
        st.markdown("""
        <div class="glass-panel">
            <div class="section-header">
                <div class="section-title"><span>📂</span> Recent Processed Reports</div>
                <span style="font-size: 0.8rem; color:#64748b;">SQLite Persistent Ledger</span>
            </div>
        """, unsafe_allow_html=True)

        if history:
            h_df = pd.DataFrame(history)[["id", "filename", "created_at", "test_count"]]
            h_df.columns = ["Report ID", "File Name", "Timestamp", "Tests"]
            st.dataframe(h_df, use_container_width=True, hide_index=True)
        else:
            st.info("No laboratory reports processed yet. Use 'Upload & OCR' to begin or try our pre-packaged sample report below.")

        st.markdown("</div>", unsafe_allow_html=True)

    with col_b:
        st.markdown("""
        <div class="glass-panel">
            <div class="section-header">
                <div class="section-title"><span>🧪</span> Quick Demo Sandbox</div>
            </div>
            <p style="font-size:0.88rem; color:#475569; line-height:1.5;">
                Load our pre-built 13-parameter Comprehensive Hematology & Metabolic Profile instantly into your active workspace.
            </p>
        """, unsafe_allow_html=True)

        sample_pdf_path = ROOT / "sample_reports" / "sample_comprehensive_lab_report.pdf"
        if st.button("🚀 Load Pre-built Comprehensive Lab Report", type="primary", use_container_width=True):
            if sample_pdf_path.exists():
                with open(sample_pdf_path, "rb") as f:
                    pdf_bytes = f.read()
                with st.spinner("Extracting parameters and validating ranges..."):
                    raw_txt, method = extract_report(pdf_bytes, "sample_comprehensive_lab_report.pdf")
                    parsed = parse_lab_results(raw_txt)
                    validated = validate_results(parsed)
                    st.session_state.raw_text = raw_txt
                    st.session_state.filename = "sample_comprehensive_lab_report.pdf"
                    st.session_state.results = validated
                    st.session_state.ocr_method = method
                    st.session_state.report_id = None
                    st.success("Sample Report Loaded Successfully!")
                    st.rerun()

        st.markdown("</div>", unsafe_allow_html=True)


# ==============================================================================
# PAGE 2: UPLOAD & OCR
# ==============================================================================
elif page == "Upload & OCR":
    st.markdown("""
    <div class="hero-container" style="padding: 24px 30px; margin-bottom: 20px;">
        <div class="hero-badge">Module 1 · Printed Report OCR & Preprocessing</div>
        <h2 style="margin:0; font-family:'Outfit',sans-serif; color:white; font-size:1.8rem;">Upload Medical Laboratory Report</h2>
        <p style="margin:4px 0 0 0; color:#e2e8f0; font-size:0.95rem;">
            Upload clinical reports in PDF or image format. Review OCR extractions, check extraction confidence, and manually calibrate parameters.
        </p>
    </div>
    """, unsafe_allow_html=True)

    up_col1, up_col2 = st.columns([1.2, 0.8], gap="large")

    with up_col1:
        st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
        st.markdown('<div class="section-title"><span>📥</span> Document Ingestion Zone</div>', unsafe_allow_html=True)
        st.caption("Supported formats: PDF (digital or scanned), PNG, JPG, JPEG (Max: 25MB)")

        uploaded_file = st.file_uploader(
            "Upload lab report",
            type=["pdf", "png", "jpg", "jpeg"],
            label_visibility="collapsed"
        )

        if uploaded_file:
            st.markdown(f"""
            <div style="background: #f0fdfa; border: 1px solid #99f6e4; border-radius: 12px; padding: 12px 16px; margin: 12px 0; display:flex; justify-content:space-between; align-items:center;">
                <div>
                    <div style="font-weight: 700; color:#0f2942; font-size:0.92rem;">📄 {uploaded_file.name}</div>
                    <div style="color: #64748b; font-size: 0.8rem;">Size: {uploaded_file.size/1024:.1f} KB · Format: {uploaded_file.type}</div>
                </div>
                <span class="badge-normal">Ready for Extraction</span>
            </div>
            """, unsafe_allow_html=True)

            btn_col1, btn_col2 = st.columns(2)
            with btn_col1:
                run_ocr = st.button("⚡ Extract with Local OCR", type="primary", use_container_width=True)
            with btn_col2:
                run_gemini_vision = st.button("🤖 Extract with Gemini AI Vision", use_container_width=True)

            if run_ocr:
                with st.spinner("Executing document deskew, contrast filter, and text recognition..."):
                    try:
                        raw_content, method = extract_report(uploaded_file.getvalue(), uploaded_file.name)
                        st.session_state.raw_text = raw_content
                        st.session_state.filename = uploaded_file.name
                        st.session_state.ocr_method = method
                        parsed_df = parse_lab_results(raw_content)
                        validated_df = validate_results(parsed_df)
                        st.session_state.results = validated_df
                        st.session_state.report_id = None
                        st.session_state.explanation = None
                        if len(validated_df) > 0:
                            st.success(f"Successfully processed with {method}! Identified {len(validated_df)} parameters.")
                        else:
                            st.warning(f"OCR extracted {len(raw_content)} characters with {method}, but no standard tabular parameters were automatically matched. You can inspect the text below, or use 'Extract with Gemini AI Vision' for complex or handwritten reports.")
                        st.rerun()
                    except Exception as ex:
                        st.error(f"OCR Pipeline Error: {ex}")

            if run_gemini_vision:
                with st.spinner("Analyzing document with Gemini Multimodal Vision..."):
                    try:
                        imgs = convert_upload_to_images(uploaded_file.getvalue(), uploaded_file.name)
                        if not imgs:
                            st.error("Could not render image from the uploaded file.")
                        else:
                            curr_lang = st.session_state.get("selected_language", "English")
                            api_key = get_gemini_api_key()
                            res = analyze_handwritten_lab_report_with_gemini(imgs[0], api_key=api_key, language=curr_lang)
                            if not res.get("success"):
                                err_details = res.get("details") or res.get("message") or "Unknown error"
                                st.error(f"Gemini Vision Error: {err_details}")
                            else:
                                data_payload = res.get("data", {})
                                params = data_payload.get("laboratory_parameters", [])
                                rows = []
                                for p in params:
                                    rows.append({
                                        "test_name": p.get("test_name", ""),
                                        "category": p.get("category", "General"),
                                        "value": str(p.get("value", "")),
                                        "unit": p.get("unit", "") if p.get("unit") != "[None]" else "",
                                        "reference_range": p.get("reference_range", "") if p.get("reference_range") != "[None]" else "",
                                        "status": p.get("status", "Normal"),
                                        "confidence": "High (Gemini Vision)"
                                    })
                                df = pd.DataFrame(rows)
                                validated_df = validate_results(df)
                                st.session_state.results = validated_df
                                st.session_state.raw_text = data_payload.get("extracted_text", "")
                                st.session_state.filename = uploaded_file.name
                                st.session_state.ocr_method = res.get("model_used", "Google Gemini Vision")
                                st.session_state.report_id = None
                                st.session_state.explanation = None
                                if len(validated_df) > 0:
                                    st.success(f"Gemini Vision successfully extracted {len(validated_df)} laboratory parameters!")
                                else:
                                    st.info("Gemini Vision transcribed document text. You can review the raw text below and add parameters.")
                                st.rerun()
                    except Exception as ex_gem:
                        st.error(f"Gemini Vision Error: {ex_gem}")

        st.markdown('</div>', unsafe_allow_html=True)

    with up_col2:
        st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
        st.markdown('<div class="section-title"><span>🧪</span> Quick Test Presets</div>', unsafe_allow_html=True)
        sample_pdf_path = ROOT / "sample_reports" / "sample_comprehensive_lab_report.pdf"
        if st.button("📄 Load Synthetic 13-Test Sample Report", use_container_width=True):
            if sample_pdf_path.exists():
                with open(sample_pdf_path, "rb") as f:
                    pdf_bytes = f.read()
                raw_content, method = extract_report(pdf_bytes, "sample_comprehensive_lab_report.pdf")
                parsed_df = parse_lab_results(raw_content)
                validated_df = validate_results(parsed_df)
                st.session_state.raw_text = raw_content
                st.session_state.filename = "sample_comprehensive_lab_report.pdf"
                st.session_state.ocr_method = method
                st.session_state.results = validated_df
                st.session_state.report_id = None
                st.success("Sample Report loaded!")
                st.rerun()

        sample_hw_path = ROOT / "sample_reports" / "Hand written report.jpg"
        if sample_hw_path.exists() and st.button("✍️ Load Sample Handwritten Lab Report", use_container_width=True):
            with open(sample_hw_path, "rb") as f:
                img_bytes = f.read()
            raw_content, method = extract_report(img_bytes, "Hand written report.jpg")
            parsed_df = parse_lab_results(raw_content)
            validated_df = validate_results(parsed_df)
            st.session_state.raw_text = raw_content
            st.session_state.filename = "Hand written report.jpg"
            st.session_state.ocr_method = method
            st.session_state.results = validated_df
            st.session_state.report_id = None
            st.success("Handwritten Report loaded!")
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)

    # Show Raw Extracted Text Expander
    if st.session_state.get("raw_text"):
        with st.expander("📄 View Raw OCR Extracted Text", expanded=st.session_state.results is not None and st.session_state.results.empty):
            st.text_area("Extracted OCR Text:", value=st.session_state.raw_text, height=180, disabled=True, key="raw_ocr_viewer")

    # Active Results Review & Data Editor
    if st.session_state.results is not None:
        st.markdown("""
        <div class="glass-panel">
            <div class="section-header">
                <div class="section-title"><span>✏️</span> Review & Calibrate Extracted Parameters</div>
                <span class="badge-normal">Verification Assistant</span>
            </div>
            <p style="font-size:0.85rem; color:#64748b;">
                Medical OCR extractions should always be inspected. Verify each parameter, value, and reference range before proceeding to AI explanations.
            </p>
        """, unsafe_allow_html=True)

        results_df = st.session_state.results
        if results_df.empty:
            st.info("ℹ️ No parameters were extracted automatically. Use the table below to add parameters or adjust existing rows.")
            results_df = pd.DataFrame(columns=["test_name", "category", "value", "unit", "reference_range", "status", "confidence"])

        edited_df = st.data_editor(
            results_df,
            num_rows="dynamic",
            use_container_width=True,
            key="clinical_data_editor"
        )

        if not edited_df.empty and any(edited_df["test_name"].astype(str).str.strip()):
            validated_edited = validate_results(edited_df.copy())
            st.session_state.results = validated_edited
            render_metrics_summary(validated_edited)

            confirm_check = st.checkbox("✅ I have confirmed that these extracted values accurately represent the laboratory report.")
            if confirm_check:
                if st.button("💾 Save Verified Report to Database", type="primary", use_container_width=True):
                    rep_id = save_report(
                        st.session_state.filename or "verified_clinical_report",
                        st.session_state.raw_text,
                        validated_edited
                    )
                    st.session_state.report_id = rep_id
                    st.success(f"Report saved to SQLite database as Record #{rep_id}!")

        st.markdown('</div>', unsafe_allow_html=True)


# ==============================================================================
# ==============================================================================
# PAGE 3: HANDWRITTEN OCR & PRESCRIPTION RECOGNITION (GEMINI VISION)
# ==============================================================================
elif page == "Handwritten OCR":
    st.markdown("""
    <div class="hero-container" style="padding: 24px 30px; margin-bottom: 20px;">
        <div class="hero-badge">Multimodal AI Vision · Gemini 1.5/2.0 Flash & Pro</div>
        <h2 style="margin:0; font-family:'Outfit',sans-serif; color:white; font-size:1.8rem;">Handwritten Prescription & Medical Document Recognition</h2>
        <p style="margin:4px 0 0 0; color:#e2e8f0; font-size:0.95rem;">
            Direct multimodal visual transcription and clinical extraction using Google Gemini Vision API. Accurately transcribes cursive doctor handwriting, dosages, regimens, and clinician signatures without unreliable local OCR dependencies.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="safety-alert">
        <b>⚠️ STRICT MEDICAL & PHARMACOLOGICAL SAFETY MANDATE:</b> Handwritten prescriptions carry clinical risk.
        MediExplain AI extracts text directly as written and flags ambiguous or unreadable handwriting with qualitative uncertainty indicators.
        It <b>never invents medications, suggests changes, or alters dosages</b>. Prescriptions must be reviewed and verified by a licensed pharmacist or physician before clinical use.
    </div>
    """, unsafe_allow_html=True)

    hw_col1, hw_col2 = st.columns([1, 1], gap="large")

    with hw_col1:
        st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
        st.markdown('<div class="section-title"><span>✍️</span> Prescription Ingestion & Visual Inspection</div>', unsafe_allow_html=True)

        hw_file = st.file_uploader(
            "Upload handwritten prescription or medical note (JPG, JPEG, PNG, WEBP, PDF)",
            type=["jpg", "jpeg", "png", "webp", "pdf"],
            key="hw_file_uploader"
        )

        active_img = None
        doc_source_name = None
        preset_name = st.session_state.get("selected_preset_name")

        if hw_file:
            doc_source_name = hw_file.name
            # If user uploaded a new manual file, clear preset selection
            if st.session_state.get("last_hw_filename") != hw_file.name or st.session_state.get("selected_preset_name") is not None:
                st.session_state.last_hw_filename = hw_file.name
                st.session_state.selected_preset_name = None
                st.session_state.gemini_prescription_result = None
                st.session_state.prescription_data = None
                st.session_state.hw_extracted = None

            try:
                images = convert_upload_to_images(hw_file.getvalue(), hw_file.name)
            except Exception as cvt_err:
                images = []
                st.error(f"Error processing uploaded document: {cvt_err}")

            if images:
                if len(images) > 1:
                    page_num = st.slider(f"📄 Document Pages ({len(images)} pages detected)", 1, len(images), 1)
                    active_img = images[page_num - 1]
                else:
                    active_img = images[0]

                st.session_state.handwritten_img = active_img

        # Quick preset buttons to test with synthetic demo documents (cloud-safe & private)
        st.markdown("<div style='margin-top:10px; font-size:0.78rem; font-weight:700; color:#64748b;'>⚡ Or Test with Synthetic Demo Prescriptions:</div>", unsafe_allow_html=True)
        qp_col1, qp_col2, qp_col3 = st.columns(3)
        demo_presets = {
            "sai": {
                "label": "Sai Clinic (Demo)",
                "filename": "sai_clinic_demo.png",
                "preset_name": "Sai Health Clinic (Synthetic Demo)",
                "path": ROOT / "demo_assets" / "prescriptions" / "sai_clinic_demo.png"
            },
            "riverside": {
                "label": "Riverside Practice (Demo)",
                "filename": "riverside_practice_demo.png",
                "preset_name": "Riverside Family Practice (Synthetic Demo)",
                "path": ROOT / "demo_assets" / "prescriptions" / "riverside_practice_demo.png"
            },
            "amox": {
                "label": "Amoxicillin Note (Demo)",
                "filename": "amoxicillin_note_demo.png",
                "preset_name": "Amoxicillin Clinical Note (Synthetic Demo)",
                "path": ROOT / "demo_assets" / "prescriptions" / "amoxicillin_note_demo.png"
            }
        }

        with qp_col1:
            if st.button("Sai Clinic", use_container_width=True, key="btn_sai_sample", help="Load synthetic demo prescription: Sai Health Clinic"):
                info = demo_presets["sai"]
                if info["path"].exists():
                    with open(info["path"], "rb") as f:
                        file_bytes = f.read()
                    imgs = convert_upload_to_images(file_bytes, info["filename"])
                    if imgs:
                        st.session_state.handwritten_img = imgs[0]
                        st.session_state.last_hw_filename = info["filename"]
                        st.session_state.selected_preset_name = info["preset_name"]
                        st.session_state.gemini_prescription_result = None
                        st.session_state.prescription_data = None
                        st.session_state.hw_extracted = None
                        st.rerun()
                else:
                    st.error(f"Demo file not found at {info['path']}")

        with qp_col2:
            if st.button("Riverside Practice", use_container_width=True, key="btn_riverside_sample", help="Load synthetic demo prescription: Riverside Family Practice"):
                info = demo_presets["riverside"]
                if info["path"].exists():
                    with open(info["path"], "rb") as f:
                        file_bytes = f.read()
                    imgs = convert_upload_to_images(file_bytes, info["filename"])
                    if imgs:
                        st.session_state.handwritten_img = imgs[0]
                        st.session_state.last_hw_filename = info["filename"]
                        st.session_state.selected_preset_name = info["preset_name"]
                        st.session_state.gemini_prescription_result = None
                        st.session_state.prescription_data = None
                        st.session_state.hw_extracted = None
                        st.rerun()
                else:
                    st.error(f"Demo file not found at {info['path']}")

        with qp_col3:
            if st.button("Amoxicillin Note", use_container_width=True, key="btn_amox_sample", help="Load synthetic demo prescription: Amoxicillin Clinical Note"):
                info = demo_presets["amox"]
                if info["path"].exists():
                    with open(info["path"], "rb") as f:
                        file_bytes = f.read()
                    imgs = convert_upload_to_images(file_bytes, info["filename"])
                    if imgs:
                        st.session_state.handwritten_img = imgs[0]
                        st.session_state.last_hw_filename = info["filename"]
                        st.session_state.selected_preset_name = info["preset_name"]
                        st.session_state.gemini_prescription_result = None
                        st.session_state.prescription_data = None
                        st.session_state.hw_extracted = None
                        st.rerun()
                else:
                    st.error(f"Demo file not found at {info['path']}")

        # If image is loaded from file uploader or preset
        if active_img is None and st.session_state.get("handwritten_img") is not None:
            active_img = st.session_state.handwritten_img
            doc_source_name = st.session_state.get("last_hw_filename", "Prescription Document")
            preset_name = st.session_state.get("selected_preset_name")

        if active_img is not None:
            # Metadata badge identifying document source and preset name
            preset_badge = (
                f'<span style="background:#e0f2fe; color:#0369a1; padding:3px 10px; border-radius:6px; font-weight:700; font-size:0.75rem;">Preset: {preset_name}</span>'
                if preset_name
                else '<span style="background:#f1f5f9; color:#475569; padding:3px 10px; border-radius:6px; font-weight:700; font-size:0.75rem;">Source: Uploaded Document</span>'
            )
            st.markdown(f"""
            <div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:10px; padding:8px 12px; margin-top:12px; margin-bottom:8px; display:flex; justify-content:space-between; align-items:center;">
                <span style="font-size:0.82rem; color:#1e293b; font-weight:700;">📄 {doc_source_name or 'Prescription Document'}</span>
                {preset_badge}
            </div>
            """, unsafe_allow_html=True)

            # Visual preview (pure original image)
            st.image(active_img, caption=f"Document Preview: {doc_source_name or 'Prescription Image'}", use_container_width=True)

            # Document taxonomy classification
            doc_class = classify_medical_document(active_img)
            cat_name = doc_class.get("category", "Unknown / Uncertain Document")
            cat_conf = doc_class.get("confidence", 0.5)
            cat_expl = doc_class.get("explanation", "")
            st.session_state.doc_classification = doc_class

            badge_color = "#166534" if "Prescription" in cat_name else ("#1e40af" if "Laboratory" in cat_name else "#92400e")
            badge_bg = "#f0fdf4" if "Prescription" in cat_name else ("#eff6ff" if "Laboratory" in cat_name else "#fffbeb")
            badge_border = "#bbf7d0" if "Prescription" in cat_name else ("#bfdbfe" if "Laboratory" in cat_name else "#fde68a")

            st.markdown(f"""
            <div style="background:{badge_bg}; border:1px solid {badge_border}; border-radius:12px; padding:12px 16px; margin-top:12px; font-size:0.86rem;">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <b style="color:{badge_color};">📋 Document Classification:</b>
                    <span style="font-weight:700; color:{badge_color}; font-size:0.8rem;">{cat_conf*100:.0f}% Confidence</span>
                </div>
                <div style="font-size:1.05rem; font-weight:800; color:{badge_color}; margin:4px 0;">{cat_name}</div>
                <div style="font-size:0.78rem; color:#475569; line-height:1.4;">{cat_expl}</div>
            </div>
            """, unsafe_allow_html=True)

            # API Key readiness check & inline configuration card
            gemini_ready = is_gemini_configured()
            if not gemini_ready:
                st.markdown("""
                <div style="background:#fffbeb; border:1px solid #fde68a; border-radius:12px; padding:14px; margin-top:14px; font-size:0.85rem; color:#92400e;">
                    <b>🔑 Gemini Vision API Configuration Required:</b><br/>
                    To transcribe handwritten prescriptions with multimodal AI understanding:
                    <ul style="margin:6px 0 6px 18px; padding:0;">
                        <li>Enter your API key below for an instant session, OR</li>
                        <li>Set <code>GEMINI_API_KEY=your_key</code> in your project <code>.env</code> file, OR</li>
                        <li>Add <code>GEMINI_API_KEY = "your_key"</code> in <code>.streamlit/secrets.toml</code></li>
                    </ul>
                </div>
                """, unsafe_allow_html=True)
                inline_key = st.text_input(
                    "Enter Gemini API Key (instant session):",
                    value=st.session_state.custom_gemini_api_key,
                    type="password",
                    placeholder="AIzaSy...",
                    key="hw_inline_api_key_input"
                )
                if inline_key and inline_key != st.session_state.custom_gemini_api_key:
                    st.session_state.custom_gemini_api_key = inline_key
                    st.rerun()
            else:
                st.markdown("""
                <div style="background:#f0fdf4; border:1px solid #bbf7d0; border-radius:10px; padding:8px 12px; margin-top:12px; font-size:0.8rem; color:#166534; display:flex; align-items:center; gap:8px;">
                    <span>✅</span> <b>Gemini Vision Engine Ready:</b> Multimodal image understanding active.
                </div>
                """, unsafe_allow_html=True)

            st.markdown("<div style='margin-top:10px;'></div>", unsafe_allow_html=True)
            hw_mode = st.radio(
                "📋 Target Document Recognition Mode:",
                ["Auto-Detect", "Handwritten Medical Prescription", "Handwritten Laboratory Report"],
                horizontal=True,
                help="Select target clinical document type or let AI auto-detect.",
                key="hw_recognition_mode"
            )

            st.write("")
            if st.button("🚀 Analyze Document with Gemini Vision", type="primary", use_container_width=True):
                with st.spinner("Executing direct Gemini Multimodal Vision API call on attached image..."):
                    # Wipe any old Tesseract or cached extraction
                    st.session_state.hw_extracted = None
                    st.session_state.raw_text = ""
                    
                    # Direct Multimodal Gemini Vision call with active language & mode
                    active_rx_lang = st.session_state.get("app_language", "English")
                    doc_result = analyze_medical_document_with_gemini(active_img, doc_type=hw_mode, language=active_rx_lang)
                    st.session_state.gemini_prescription_result = doc_result
                    st.session_state.filename = doc_source_name or "handwritten_document"
                    if doc_result.get("success"):
                        data_res = doc_result.get("data", {})
                        st.session_state.raw_text = data_res.get("extracted_text", "")
                        st.session_state.ocr_method = doc_result.get("model_used", "Google Gemini Vision")
                        if "medications" in data_res:
                            st.session_state.prescription_data = data_res
                    st.rerun()

        st.markdown('</div>', unsafe_allow_html=True)

    with hw_col2:
        st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
        st.markdown('<div class="section-title"><span>🔬</span> Multimodal Transcription & Clinical Parameters</div>', unsafe_allow_html=True)

        if st.session_state.gemini_prescription_result:
            res = st.session_state.gemini_prescription_result
            diag = res.get("diagnostics", {})
            model_disp = diag.get("selected_model", res.get("model_used", "Unknown"))
            req_exec = "✅ Yes (Executed)" if diag.get("request_executed", res.get("request_executed", False)) else "❌ No"
            img_attached = "✅ Yes (Attached)" if diag.get("image_attached", res.get("image_attached", False)) else "❌ No"
            img_dims = diag.get("image_dimensions", "Unknown")
            api_status = diag.get("api_status", res.get("api_status", "Unknown"))
            err_val = diag.get("error") or res.get("details") or res.get("message")
            raw_gemini_resp = diag.get("raw_response") or res.get("raw_response") or res.get("raw_json", "")

            # 1. Visible Diagnostic Information Panel
            st.markdown(f"""
            <div style="background:#f8fafc; border:1px solid #cbd5e1; border-radius:12px; padding:14px 18px; margin-bottom:16px; font-size:0.83rem;">
                <div style="font-weight:800; color:#0f2942; font-size:0.92rem; margin-bottom:8px; display:flex; justify-content:space-between; align-items:center;">
                    <span>🔍 Gemini Vision Execution Diagnostics</span>
                    <span style="font-size:0.75rem; color:{'#15803d' if res.get('success') else '#b91c1c'}; font-weight:700;">
                        ● {res.get('api_status', 'Status')}
                    </span>
                </div>
                <div style="display:grid; grid-template-columns:1fr 1fr; gap:6px 16px; color:#334155;">
                    <div>• <b>Selected Model:</b> <code>{model_disp}</code></div>
                    <div>• <b>API Request Executed:</b> <b>{req_exec}</b></div>
                    <div>• <b>Image Attached:</b> <b>{img_attached}</b> <span style="font-size:0.75rem; color:#64748b;">({img_dims})</span></div>
                    <div>• <b>API Response Status:</b> <b>{api_status}</b></div>
                    <div>• <b>Response Language:</b> <b>{get_language_native_name(res.get('language_applied', st.session_state.get('app_language', 'English')))}</b></div>
                    <div>• <b>Document Mode:</b> <b>{res.get('mode_used', 'Medical Document')}</b></div>
                </div>
                {f'<div style="margin-top:8px; color:#b91c1c; font-size:0.78rem;">• <b>API Error:</b> <code>{err_val}</code></div>' if not res.get("success") else ''}
            </div>
            """, unsafe_allow_html=True)

            with st.expander("👁️ View Actual Raw Gemini API Response", expanded=not res.get("success")):
                if raw_gemini_resp:
                    st.code(raw_gemini_resp, language="json" if "{" in str(raw_gemini_resp) else "text")
                elif err_val:
                    st.error(f"No response generated. Error details: {err_val}")
                else:
                    st.caption("No raw response returned yet.")

            # Case 1: Unsuccessful API call / Missing Key
            if not res.get("success"):
                err_type = res.get("error_type", "UNKNOWN_ERROR")
                err_msg = res.get("message", "An error occurred during vision processing.")
                help_text = res.get("help_instructions", "")
                details = res.get("details", "")

                st.markdown(f"""
                <div style="background:#fef2f2; border:1px solid #fecaca; border-radius:12px; padding:16px; margin-bottom:16px; font-size:0.86rem; color:#991b1b;">
                    <div style="display:flex; align-items:center; gap:8px; font-weight:800; font-size:0.95rem; margin-bottom:6px;">
                        <span>⚠️</span> {err_msg}
                    </div>
                    <div style="font-size:0.8rem; color:#7f1d1d; white-space:pre-line;">{help_text or details}</div>
                </div>
                """, unsafe_allow_html=True)

            # Case 2: Successful Multimodal Extraction
            else:
                data = res.get("data", {})
                model_used = res.get("model_used", "Google Gemini Vision")
                doc_type = data.get("document_type", "Medical Document")
                raw_extracted_text = data.get("extracted_text", "")
                patient_info = data.get("patient_information", {})
                uncertain_fields = data.get("uncertain_fields", [])
                unreadable_content = data.get("unreadable_content", [])
                active_rx_display = get_language_native_name(res.get('language_applied', st.session_state.get('app_language', 'English')))

                is_lab_doc = (
                    res.get("mode_used") == "Handwritten Laboratory Report"
                    or bool(data.get("laboratory_parameters"))
                    or "laboratory" in str(doc_type).lower()
                )

                # Header Badges
                st.markdown(f"""
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px;">
                    <span class="badge-normal" style="background:#e0f2fe; color:#0369a1; border:1px solid #bae6fd;">{model_used}</span>
                    <span class="badge-normal" style="background:#f0fdfa; color:#0f766e; border:1px solid #ccfbf1;">🌐 Language: {active_rx_display}</span>
                    <span style="font-size:0.82rem; font-weight:700; color:#0f766e;">Classification: {doc_type}</span>
                </div>
                """, unsafe_allow_html=True)

                pt_guidance = res.get("patient_guidance") or data.get("patient_guidance_translated")
                if pt_guidance:
                    st.markdown(f"""
                    <div style="background:#eff6ff; border:1px solid #bfdbfe; border-radius:10px; padding:12px 16px; margin-bottom:14px; font-size:0.86rem; color:#1e40af;">
                        <b>📋 Patient Guidance ({active_rx_display}):</b><br/>
                        {pt_guidance}
                    </div>
                    """, unsafe_allow_html=True)

                # Patient & Clinician Metadata
                if is_lab_doc:
                    st.markdown(f"""
                    <div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:10px; padding:10px 14px; font-size:0.82rem; line-height:1.5; margin-bottom:12px;">
                        <b>👤 Patient / Sample Information:</b><br/>
                        • Name: <b>{patient_info.get('name', 'Not specified')}</b> &nbsp;|&nbsp;
                        Age: {patient_info.get('age', '-')} &nbsp;|&nbsp;
                        Gender: {patient_info.get('gender', '-')} &nbsp;|&nbsp;
                        Specimen Date: {patient_info.get('specimen_date', '-')}
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    doc_info = data.get("doctor_information", {})
                    c_doc, c_pt = st.columns(2)
                    with c_doc:
                        st.markdown(f"""
                        <div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:10px; padding:10px 14px; font-size:0.82rem; line-height:1.5;">
                            <b>👨‍⚕️ Prescriber Info:</b><br/>
                            • Doctor: <b>{doc_info.get('name', 'Not specified')}</b><br/>
                            • Qualification: {doc_info.get('qualification', '-')}<br/>
                            • Reg No: {doc_info.get('registration_number', '-')}<br/>
                            • Clinic / Hospital: {doc_info.get('clinic_or_hospital', '-')}<br/>
                            • Date: {doc_info.get('date', '-')}
                        </div>
                        """, unsafe_allow_html=True)
                    with c_pt:
                        st.markdown(f"""
                        <div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:10px; padding:10px 14px; font-size:0.82rem; line-height:1.5;">
                            <b>👤 Patient Info:</b><br/>
                            • Name: <b>{patient_info.get('name', 'Not specified')}</b><br/>
                            • Age: {patient_info.get('age', '-')}<br/>
                            • Gender: {patient_info.get('gender', '-')}<br/>
                            • Contact: {doc_info.get('contact', '-')}
                        </div>
                        """, unsafe_allow_html=True)

                # Uncertain Fields & Unreadable Content Callouts
                if uncertain_fields or unreadable_content:
                    st.markdown("""
                    <div style="background:#fffbeb; border:1px solid #fde68a; border-radius:10px; padding:10px 14px; margin-top:12px; margin-bottom:12px; font-size:0.82rem; color:#92400e;">
                        <b>⚠️ Unclear / Ambiguous Handwriting Detected:</b><br/>
                        Strict safety rule: Ambiguous text has been preserved without automated guessing. Manual verification is required.
                    </div>
                    """, unsafe_allow_html=True)

                    if uncertain_fields:
                        for uf in uncertain_fields:
                            field_name = uf.get("field", "Field")
                            raw_t = uf.get("raw_text", "")
                            reason = uf.get("reason", "")
                            st.markdown(f"""
                            <div style="background:#fef2f2; border:1px solid #fecaca; border-radius:8px; padding:6px 12px; margin-bottom:6px; font-size:0.78rem; color:#991b1b;">
                                🔍 <b>{field_name}</b>: Visible stroke <code>{raw_t}</code> — <i>{reason}</i>
                            </div>
                            """, unsafe_allow_html=True)

                    if unreadable_content:
                        unreadable_str = ", ".join(unreadable_content)
                        st.markdown(f"""
                        <div style="background:#fef2f2; border:1px solid #fecaca; border-radius:8px; padding:6px 12px; margin-bottom:6px; font-size:0.78rem; color:#991b1b;">
                            🚫 <b>Illegible Content:</b> {unreadable_str}
                        </div>
                        """, unsafe_allow_html=True)

                # =============================================================
                # VIEW A: LABORATORY REPORT PARAMETERS
                # =============================================================
                if is_lab_doc:
                    tab_lab_params, tab_fulltext, tab_json = st.tabs([
                        "🧪 Structured Laboratory Tests",
                        "📝 AI-Extracted Full Text",
                        "{ } Raw JSON Response"
                    ])

                    with tab_lab_params:
                        st.caption("Inspect and calibrate extracted laboratory tests. You can edit cells directly in the table below:")
                        lab_params = data.get("laboratory_parameters", [])
                        if lab_params:
                            lab_records = []
                            for lp in lab_params:
                                lab_records.append({
                                    "test_name": lp.get("test_name", ""),
                                    "category": lp.get("category", "General"),
                                    "value": str(lp.get("value", "")),
                                    "unit": lp.get("unit", ""),
                                    "reference_range": lp.get("reference_range", ""),
                                    "status": lp.get("status", "Unable to Determine"),
                                    "uncertainty": lp.get("uncertainty", "Low"),
                                    "original_transcription": lp.get("original_transcription", "")
                                })
                            lab_df = pd.DataFrame(lab_records)
                        else:
                            lab_df = pd.DataFrame(columns=[
                                "test_name", "category", "value", "unit", "reference_range",
                                "status", "uncertainty", "original_transcription"
                            ])

                        edited_lab_df = st.data_editor(
                            lab_df,
                            num_rows="dynamic",
                            use_container_width=True,
                            key="gemini_lab_editor"
                        )

                        st.write("")
                        col_lb1, col_lb2 = st.columns(2)
                        with col_lb1:
                            if st.button("✅ Confirm Lab Extraction & Commit to Workspace", type="primary", use_container_width=True):
                                validated_lab = validate_results(edited_lab_df.copy())
                                st.session_state.raw_text = raw_extracted_text
                                st.session_state.ocr_method = f"Gemini Vision ({model_used})"
                                st.session_state.results = validated_lab
                                st.session_state.filename = doc_source_name or "handwritten_lab_report"
                                st.session_state.report_id = None
                                st.success(f"Confirmed! {len(validated_lab)} laboratory parameters verified and committed to active workspace.")

                        with col_lb2:
                            if st.button("💾 Save Verified Lab Report to Database", use_container_width=True):
                                validated_lab = validate_results(edited_lab_df.copy())
                                rid = save_report(
                                    st.session_state.filename or "handwritten_lab_report",
                                    raw_extracted_text,
                                    validated_lab
                                )
                                st.session_state.report_id = rid
                                st.success(f"Lab Report successfully saved to database as Record #{rid}!")

                    with tab_fulltext:
                        st.caption("Complete transcription extracted by Gemini Multimodal Vision API:")
                        st.text_area("Extracted Document Text:", value=raw_extracted_text, height=220, key="gemini_text_editor")

                    with tab_json:
                        st.caption("Standardized JSON payload returned by Gemini Multimodal Vision:")
                        st.json(data)

                # =============================================================
                # VIEW B: MEDICAL PRESCRIPTION REGIMEN
                # =============================================================
                else:
                    tab_regimen, tab_fulltext, tab_json = st.tabs([
                        "💊 Structured Medication Regimen",
                        "📝 AI-Extracted Full Text",
                        "{ } Raw JSON Response"
                    ])

                    with tab_regimen:
                        st.caption("Inspect and calibrate extracted medications. You can edit cells directly in the table below:")
                        medications = data.get("medications", [])
                        if medications:
                            med_records = []
                            for m in medications:
                                med_records.append({
                                    "Medicine Name": m.get("medicine_name", ""),
                                    "Strength": m.get("strength", ""),
                                    "Dosage Form": m.get("dosage_form", ""),
                                    "Frequency": m.get("frequency", ""),
                                    "Instructions": m.get("instructions", ""),
                                    "Duration": m.get("duration", ""),
                                    "Quantity": m.get("quantity", ""),
                                    "Uncertainty": m.get("uncertainty", "Low"),
                                    "Original Transcription": m.get("original_transcription", "")
                                })
                            med_df = pd.DataFrame(med_records)
                        else:
                            med_df = pd.DataFrame(columns=[
                                "Medicine Name", "Strength", "Dosage Form", "Frequency",
                                "Instructions", "Duration", "Quantity", "Uncertainty", "Original Transcription"
                            ])

                        edited_med_df = st.data_editor(
                            med_df,
                            num_rows="dynamic",
                            use_container_width=True,
                            key="gemini_med_editor"
                        )

                        st.write("")
                        col_b1, col_b2 = st.columns(2)
                        with col_b1:
                            if st.button("✅ Confirm Extraction & Commit to Workspace", type="primary", use_container_width=True):
                                st.session_state.raw_text = raw_extracted_text
                                st.session_state.ocr_method = f"Gemini Vision ({model_used})"
                                st.session_state.prescription_data = {
                                    "doc_data": data,
                                    "confirmed_medications": edited_med_df.to_dict(orient="records")
                                }
                                st.session_state.results = edited_med_df
                                st.success(f"Confirmed! {len(edited_med_df)} medication rows verified and committed to active workspace.")

                        with col_b2:
                            if st.button("💾 Save Confirmed Prescription to Database", use_container_width=True):
                                save_df = edited_med_df if not edited_med_df.empty else pd.DataFrame([{"Prescription": doc_type}])
                                rid = save_report(
                                    st.session_state.filename or "handwritten_prescription",
                                    raw_extracted_text,
                                    save_df
                                )
                                st.session_state.report_id = rid
                                st.success(f"Prescription successfully saved to database as Record #{rid}!")

                    with tab_fulltext:
                        st.caption("Complete transcription extracted by Gemini Multimodal Vision API:")
                        st.text_area("Extracted Document Text:", value=raw_extracted_text, height=220, key="gemini_text_editor")

                    with tab_json:
                        st.caption("Standardized JSON payload returned by Gemini Multimodal Vision:")
                        st.json(data)

        else:
            st.markdown("""
            <div style="background:#f8fafc; border:2px dashed #cbd5e1; border-radius:12px; padding:36px 20px; text-align:center; color:#64748b;">
                <div style="font-size:2.2rem; margin-bottom:8px;">✍️ ➔ 🧬</div>
                <div style="font-size:1.05rem; font-weight:700; color:#334155; margin-bottom:4px;">No Prescription Analyzed Yet</div>
                <div style="font-size:0.84rem; max-width:420px; margin:0 auto; line-height:1.5;">
                    Upload a handwritten or printed prescription, doctor note, or clinical slip on the left and click <b>Analyze Prescription with Gemini Vision</b> to extract medications, dosages, and clinician details.
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)


# ==============================================================================
# PAGE 4: MEDICAL AI CHATBOT (FEATURE 1 & 5)
# ==============================================================================
elif page == "Medical AI Chatbot":
    st.markdown("""
    <div class="hero-container" style="padding: 24px 30px; margin-bottom: 20px;">
        <div class="hero-badge">Interactive Module · Multilingual Conversational Intelligence</div>
        <h2 style="margin:0; font-family:'Outfit',sans-serif; color:white; font-size:1.8rem;">Medical AI Conversational Assistant</h2>
        <p style="margin:4px 0 0 0; color:#e2e8f0; font-size:0.95rem;">
            Ask questions about laboratory parameters, reference intervals, physiological significance, and clinical questions for your physician across 24+ languages.
        </p>
    </div>
    """, unsafe_allow_html=True)

    chat_ctrl_col1, chat_ctrl_col2 = st.columns([1.25, 0.75], gap="large")

    prompt_to_process = None

    with chat_ctrl_col1:
        st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
        
        # Report Context Status Badge
        if st.session_state.results is not None and not st.session_state.results.empty:
            num_params = len(st.session_state.results)
            abnormal_count = 0
            if "status" in st.session_state.results.columns:
                abnormal_count = len(st.session_state.results[st.session_state.results["status"].isin(["High", "Low"])])
            st.markdown(f"""
            <div style="background:#f0fdfa; border:1px solid #99f6e4; border-radius:12px; padding:12px 16px; margin-bottom:16px; font-size:0.86rem; color:#0f766e; display:flex; justify-content:space-between; align-items:center;">
                <div>
                    📄 <b>Active Lab Context:</b> <b>{st.session_state.filename or 'Active Report'}</b> ({num_params} tests loaded)
                </div>
                <div style="font-weight:700; color:{'#b91c1c' if abnormal_count > 0 else '#15803d'};">
                    {f'⚠️ {abnormal_count} Abnormal' if abnormal_count > 0 else '✓ All Within Range'}
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:12px; padding:12px 16px; margin-bottom:16px; font-size:0.86rem; color:#64748b;">
                ℹ️ <b>General Medical Mode:</b> No report currently loaded. The assistant is ready to explain any medical test, range, or biological definition. (Upload a report in <b>'Upload & OCR'</b> for personalized context).
            </div>
            """, unsafe_allow_html=True)

        # Chat Messages History
        chat_box = st.container()
        with chat_box:
            if not st.session_state.chat_messages:
                st.markdown("""
                <div style="text-align:center; padding:36px 20px; color:#64748b; background:#f8fafc; border:1px dashed #cbd5e1; border-radius:16px; margin-bottom:18px;">
                    <div style="font-size:42px; margin-bottom:8px;">🧬</div>
                    <div style="font-weight:800; font-size:1.15rem; color:#0f172a;">How can I help explain your lab results today?</div>
                    <div style="font-size:0.88rem; margin-top:6px; color:#64748b;">
                        Type your question below in any language (English, தமிழ், हिन्दी, తెలుగు, Español, etc.) or click a suggested prompt.
                    </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                for idx, msg in enumerate(st.session_state.chat_messages):
                    if msg["role"] == "user":
                        st.markdown(f'<div class="chat-user"><b>You:</b><br/>{msg["content"]}</div>', unsafe_allow_html=True)
                    else:
                        mode_badge = ""
                        if msg.get("mode"):
                            mode_badge = f'<span style="float:right; font-size:0.72rem; padding:2px 8px; border-radius:6px; background:#ecfdf5; color:#065f46; font-weight:700;">{msg["mode"]}</span>'
                        st.markdown(f'<div class="chat-assistant">{mode_badge}<b>🧬 MediExplain Assistant:</b><br/>{msg["content"]}</div>', unsafe_allow_html=True)
                        if msg.get("sources"):
                            with st.expander(f"📚 Citations & Medical Reference Notes ({len(msg['sources'])})"):
                                for s in msg["sources"]:
                                    st.markdown(f"- **[{s['title']}]({s['url']})**: {s['snippet']}")

        # Quick Suggested Prompts
        st.markdown("<div style='font-size:0.82rem; font-weight:700; color:#475569; margin:14px 0 8px 0;'>💡 Quick Suggested Questions:</div>", unsafe_allow_html=True)
        sug_col1, sug_col2 = st.columns(2)
        with sug_col1:
            if st.button("🩸 What does my hemoglobin measure?", key="sug_hemo", use_container_width=True):
                prompt_to_process = "What does my hemoglobin test measure and what are normal levels?"
            if st.button("⚠️ Explain my abnormal results", key="sug_abnorm", use_container_width=True):
                prompt_to_process = "Explain my abnormal results and what factors influence them."
            if st.button("🩺 Questions I should ask my doctor", key="sug_doc", use_container_width=True):
                prompt_to_process = "What constructive questions should I ask my doctor about these test results?"
        with sug_col2:
            if st.button("🥑 What is the purpose of a lipid profile?", key="sug_lipid", use_container_width=True):
                prompt_to_process = "What is the purpose of a lipid profile and how do HDL/LDL differ?"
            if st.button("🗣️ Explain my report in simple language", key="sug_simple", use_container_width=True):
                prompt_to_process = "Explain my lab report in simple, reassuring language."
            if st.button("🧪 What is fasting blood glucose?", key="sug_glu", use_container_width=True):
                prompt_to_process = "What is fasting blood glucose and how does the body regulate it?"

        # Modern Chat Input
        user_typed_query = st.chat_input("Ask any question about your medical lab report (in any language)...")
        if user_typed_query and user_typed_query.strip():
            prompt_to_process = user_typed_query.strip()

        st.markdown('</div>', unsafe_allow_html=True)

    with chat_ctrl_col2:
        st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
        st.markdown('<div class="section-title"><span>🌐</span> Multilingual & Voice Controls</div>', unsafe_allow_html=True)

        chat_lang_options = list(LANGUAGE_REGISTRY.keys())
        global_choice = st.session_state.get("app_language", "English")
        curr_chat_choice = st.session_state.get("chat_lang_selector", global_choice)
        if "prev_app_language" not in st.session_state or st.session_state.prev_app_language != global_choice:
            curr_chat_choice = global_choice
            st.session_state.prev_app_language = global_choice
            st.session_state.chat_lang_selector = global_choice

        chat_idx = chat_lang_options.index(curr_chat_choice) if curr_chat_choice in chat_lang_options else 0

        selected_chat_lang = st.selectbox(
            "Conversation Language",
            options=chat_lang_options,
            format_func=lambda k: f"{LANGUAGE_REGISTRY[k]['native']} ({k})" if k != "Auto" and LANGUAGE_REGISTRY[k]['native'] != k else (LANGUAGE_REGISTRY[k]['native'] if k == "Auto" else k),
            index=chat_idx,
            key="chat_lang_selector",
            help="Select preferred language or keep Auto-Detect to dynamically adapt to user queries."
        )

        st.markdown(f"""
        <div style="font-size:0.75rem; color:#0f766e; background:#f0fdfa; border:1px solid #ccfbf1; border-radius:8px; padding:4px 8px; margin-top:-6px; margin-bottom:12px;">
            🌐 Active Chatbot Language: <b>{get_language_native_name(selected_chat_lang)}</b>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<hr style='margin:14px 0; border:none; border-top:1px solid #f1f5f9;'>", unsafe_allow_html=True)

        # Multilingual Text-to-Speech Engine
        st.markdown("<b>🎙️ Text-to-Speech Audio Playback:</b>", unsafe_allow_html=True)
        st.caption("Listen to the assistant's latest response read aloud in its native pronunciation.")

        if st.session_state.chat_messages:
            last_resp = next((m["content"] for m in reversed(st.session_state.chat_messages) if m["role"] == "assistant"), "")
            if last_resp:
                effective_lang = selected_chat_lang
                if effective_lang == "Auto" or effective_lang.startswith("Auto"):
                    last_user_query = next((m["content"] for m in reversed(st.session_state.chat_messages) if m["role"] == "user"), "")
                    effective_lang = detect_language(last_user_query)
                voice_bcp47 = get_voice_code(effective_lang)
                native_display = LANGUAGE_REGISTRY.get(effective_lang, {}).get("native", effective_lang)

                clean_speech = last_resp.replace("'", "\\'").replace('"', '\\"').replace("\n", " ").replace("*", "").replace("#", "").replace("`", "")[:600]

                tts_html = f"""
                <div style="margin-top:8px;">
                    <button onclick="speakResponse()" style="background: linear-gradient(135deg, #0d9488, #10b981); color:white; border:none; padding:10px 14px; border-radius:10px; font-weight:700; cursor:pointer; width:100%; box-shadow:0 2px 8px rgba(13,148,136,0.25);">
                        🔊 Listen in {native_display} ({voice_bcp47})
                    </button>
                    <button onclick="window.speechSynthesis.cancel()" style="background:#f1f5f9; color:#475569; border:1px solid #cbd5e1; padding:7px 12px; border-radius:8px; font-size:0.75rem; margin-top:6px; cursor:pointer; width:100%;">
                        ⏹ Stop Audio Playback
                    </button>
                </div>
                <script>
                function speakResponse() {{
                    if ('speechSynthesis' in window) {{
                        window.speechSynthesis.cancel();
                        var utterance = new SpeechSynthesisUtterance("{clean_speech}");
                        utterance.lang = "{voice_bcp47}";
                        utterance.rate = 0.95;
                        utterance.pitch = 1.0;
                        window.speechSynthesis.speak(utterance);
                    }} else {{
                        alert("Speech synthesis is not supported in this browser.");
                    }}
                }}
                </script>
                """
                st.components.v1.html(tts_html, height=100)
        else:
            st.info("Start a chat conversation to enable speech playback.")

        st.markdown("<hr style='margin:14px 0; border:none; border-top:1px solid #f1f5f9;'>", unsafe_allow_html=True)

        # Conversation Management Actions
        st.markdown("<b>⚙️ Conversation Actions:</b>", unsafe_allow_html=True)
        col_act1, col_act2 = st.columns(2)
        with col_act1:
            if st.button("🔄 Retry Query", use_container_width=True, help="Re-runs your last submitted question"):
                last_user = [m["content"] for m in st.session_state.chat_messages if m["role"] == "user"]
                if last_user:
                    prompt_to_process = last_user[-1]
                    while st.session_state.chat_messages and st.session_state.chat_messages[-1]["role"] == "assistant":
                        st.session_state.chat_messages.pop()
                    if st.session_state.chat_messages and st.session_state.chat_messages[-1]["role"] == "user":
                        st.session_state.chat_messages.pop()
        with col_act2:
            if st.button("🗑️ Clear Chat", use_container_width=True, help="Clears conversation history"):
                st.session_state.chat_messages = []
                st.rerun()

        # Export Conversation Expander
        if st.session_state.chat_messages:
            with st.expander("📋 View / Copy Chat Transcript"):
                transcript_text = "\n\n".join([
                    f"**{'User' if m['role'] == 'user' else 'MediExplain Assistant'}**: {m['content']}"
                    for m in st.session_state.chat_messages
                ])
                st.text_area("Transcript (Markdown)", transcript_text, height=120)

        # Guardrails Notice
        st.markdown("""
        <div style="margin-top:16px; background:#f8fafc; border:1px solid #e2e8f0; border-radius:12px; padding:12px 14px; font-size:0.78rem; color:#475569; line-height:1.5;">
            <b>🛡️ Strict Medical AI Guardrails:</b><br/>
            • <b>Zero Diagnostic Labels</b>: Explains physiology without diagnosing disease.<br/>
            • <b>Zero Medication Directives</b>: Never prescribes or modifies treatments.<br/>
            • <b>Grounded Context</b>: Cites verified clinical laboratory reference documentation.<br/>
            • <b>Emergency Protocol</b>: Immediate escalation if acute symptoms are flagged.
        </div>
        """, unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

    # Process prompt submission if any
    if prompt_to_process:
        st.session_state.chat_messages.append({"role": "user", "content": prompt_to_process})
        
        with st.spinner("Synthesizing clinical response with RAG citations..."):
            effective_chat_lang = selected_chat_lang
            if (effective_chat_lang == "Auto" or effective_chat_lang.startswith("Auto")) and st.session_state.get("app_language", "Auto") != "Auto":
                effective_chat_lang = st.session_state.get("app_language")

            ans_text, ans_sources, ans_mode = generate_chat_response(
                prompt_to_process,
                st.session_state.results,
                st.session_state.chat_messages,
                language=effective_chat_lang
            )
            st.session_state.chat_messages.append({
                "role": "assistant",
                "content": ans_text,
                "sources": ans_sources,
                "mode": ans_mode
            })
        st.rerun()

    st.markdown('</div>', unsafe_allow_html=True)


# ==============================================================================
# PAGE 5: SAFETY & ANALYTICS
# ==============================================================================
elif page == "Safety & Analytics":
    st.markdown("""
    <div class="hero-container" style="padding: 24px 30px; margin-bottom: 20px;">
        <div class="hero-badge">Module 3 · Safety Guardrails & Validation</div>
        <h2 style="margin:0; font-family:'Outfit',sans-serif; color:white; font-size:1.8rem;">Clinical Safety Validation & Analytics</h2>
        <p style="margin:4px 0 0 0; color:#e2e8f0; font-size:0.95rem;">
            Deterministic comparison against biological reference intervals with visual parameter distribution charts.
        </p>
    </div>
    """, unsafe_allow_html=True)

    df = st.session_state.results
    if df is None or df.empty:
        st.markdown("""
        <div class="glass-panel" style="text-align:center; padding:40px;">
            <div style="font-size:40px; margin-bottom:10px;">📊</div>
            <h3>No Active Report Loaded</h3>
            <p style="color:#64748b;">Please upload a report in 'Upload & OCR' or load the pre-built sample report.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        df = validate_results(df.copy())
        st.session_state.results = df
        render_metrics_summary(df)

        chart_col1, chart_col2 = st.columns([1, 1], gap="large")

        with chart_col1:
            st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
            st.markdown('<div class="section-title"><span>🍩</span> Biological Range Distribution</div>', unsafe_allow_html=True)

            status_counts = df["status"].value_counts().reset_index()
            status_counts.columns = ["Status", "Count"]

            color_map = {
                "Within Report Range": "#10b981",
                "Above Report Range": "#ef4444",
                "Below Report Range": "#f59e0b",
                "Unable to Determine": "#94a3b8"
            }

            fig_donut = px.pie(
                status_counts,
                names="Status",
                values="Count",
                hole=0.55,
                color="Status",
                color_discrete_map=color_map
            )
            fig_donut.update_traces(textposition='inside', textinfo='percent+label', marker=dict(line=dict(color='#ffffff', width=2)))
            fig_donut.update_layout(showlegend=True, margin=dict(t=20, b=20, l=20, r=20), height=320, legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5))
            st.plotly_chart(fig_donut, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

        with chart_col2:
            st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
            st.markdown('<div class="section-title"><span>📈</span> Parameter Deviation Breakdown</div>', unsafe_allow_html=True)

            plot_df = df.copy()
            plot_df["numeric_value"] = pd.to_numeric(plot_df["value"], errors="coerce")
            plot_df = plot_df.dropna(subset=["numeric_value"])

            if not plot_df.empty:
                fig_bar = px.bar(
                    plot_df,
                    x="test_name",
                    y="numeric_value",
                    color="status",
                    color_discrete_map=color_map,
                    title="Observed Parameter Values",
                    labels={"numeric_value": "Measured Value", "test_name": "Test"}
                )
                fig_bar.update_layout(margin=dict(t=30, b=40, l=20, r=20), height=320, xaxis_tickangle=-45, legend=dict(orientation="h", yanchor="bottom", y=-0.4, xanchor="center", x=0.5))
                st.plotly_chart(fig_bar, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

        # Tabular Status Details
        st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
        st.markdown('<div class="section-title"><span>📋</span> Comprehensive Parameter Flag Ledger</div>', unsafe_allow_html=True)
        display_cols = ["test_name", "category", "value", "unit", "reference_range", "status"]
        available_cols = [c for c in display_cols if c in df.columns]
        st.dataframe(df[available_cols], use_container_width=True, hide_index=True)
        st.markdown('</div>', unsafe_allow_html=True)


# ==============================================================================
# PAGE 6: AI EXPLANATION & SUMMARY (FEATURE 7)
# ==============================================================================
elif page == "AI Explanation & Summary":
    st.markdown("""
    <div class="hero-container" style="padding: 24px 30px; margin-bottom: 20px;">
        <div class="hero-badge">Module 2 · RAG Grounding & Medical Summarizer</div>
        <h2 style="margin:0; font-family:'Outfit',sans-serif; color:white; font-size:1.8rem;">Multilingual AI Medical Explanation & Summary</h2>
        <p style="margin:4px 0 0 0; color:#e2e8f0; font-size:0.95rem;">
            Plain-language explanations and high-level clinical summaries in English & தமிழ் with medical glossary.
        </p>
    </div>
    """, unsafe_allow_html=True)

    df = st.session_state.results
    if df is None or df.empty:
        st.markdown("""
        <div class="glass-panel" style="text-align:center; padding:40px;">
            <div style="font-size:40px; margin-bottom:10px;">🩺</div>
            <h3>No Report Data Available</h3>
            <p style="color:#64748b;">Please process a report in 'Upload & OCR' first.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        df = validate_results(df.copy())
        render_metrics_summary(df)

        view_mode = st.radio("Select View Mode", ["Executive Report Summary & Glossary", "Detailed Parameter-by-Parameter Breakdown"], horizontal=True)

        non_auto_langs = [k for k in LANGUAGE_REGISTRY.keys() if k != "Auto"]
        curr_global_pref = st.session_state.get("app_language", "English")
        if curr_global_pref == "Auto" or curr_global_pref.startswith("Auto"):
            curr_global_pref = "English"
        default_lang_idx = non_auto_langs.index(curr_global_pref) if curr_global_pref in non_auto_langs else 0

        if view_mode == "Executive Report Summary & Glossary":
            st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
            # Sync key if global changed
            if "prev_sum_global" not in st.session_state or st.session_state.prev_sum_global != curr_global_pref:
                st.session_state.prev_sum_global = curr_global_pref
                st.session_state.sum_lang = curr_global_pref

            sum_lang = st.selectbox(
                "Summary Language",
                options=non_auto_langs,
                index=default_lang_idx,
                format_func=lambda k: f"{LANGUAGE_REGISTRY[k]['native']} ({k})" if LANGUAGE_REGISTRY[k]['native'] != k else k,
                key="sum_lang"
            )

            st.markdown(f"""
            <div style="font-size:0.75rem; color:#0f766e; background:#f0fdfa; border:1px solid #ccfbf1; border-radius:8px; padding:4px 8px; margin-top:-6px; margin-bottom:12px; display:inline-block;">
                🌐 Summary Target Language: <b>{get_language_native_name(sum_lang)}</b>
            </div>
            """, unsafe_allow_html=True)
            
            with st.spinner("Synthesizing comprehensive summary with medical glossary..."):
                sum_data = generate_report_summary(df, sum_lang)

            st.markdown(sum_data["summary_text"])

            # Medical Terminology Glossary
            gloss = sum_data.get("terms_explained", [])
            if gloss:
                st.markdown("<hr style='margin:20px 0;'>", unsafe_allow_html=True)
                st.markdown('<div class="section-title"><span>📖</span> Plain-Language Medical Terminology Glossary</div>', unsafe_allow_html=True)
                for g in gloss:
                    st.markdown(f"• **{g['term']}**: {g['definition']}")

            # Citations
            if sum_data.get("sources"):
                st.markdown("<hr style='margin:20px 0;'>", unsafe_allow_html=True)
                st.markdown('<div class="section-title"><span>📚</span> Grounded Sources (RAG)</div>', unsafe_allow_html=True)
                for s in sum_data["sources"]:
                    st.markdown(f"- **[{s['title']}]({s['url']})**: {s['snippet']}")

            # Download buttons
            st.write("")
            pdf_bytes = make_pdf(df, sum_data["summary_text"], st.session_state.filename or "Report")
            st.download_button("📄 Download Executive Summary PDF", pdf_bytes, "mediexplain_summary.pdf", "application/pdf")
            st.markdown('</div>', unsafe_allow_html=True)

        else:
            # Parameter breakdown
            st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
            if "prev_exp_global" not in st.session_state or st.session_state.prev_exp_global != curr_global_pref:
                st.session_state.prev_exp_global = curr_global_pref
                st.session_state.exp_lang = curr_global_pref

            selected_lang = st.selectbox(
                "Explanation Language",
                options=non_auto_langs,
                index=default_lang_idx,
                format_func=lambda k: f"{LANGUAGE_REGISTRY[k]['native']} ({k})" if LANGUAGE_REGISTRY[k]['native'] != k else k,
                key="exp_lang"
            )

            st.markdown(f"""
            <div style="font-size:0.75rem; color:#0f766e; background:#f0fdfa; border:1px solid #ccfbf1; border-radius:8px; padding:4px 8px; margin-top:-6px; margin-bottom:12px; display:inline-block;">
                🌐 Parameter Explanation Language: <b>{get_language_native_name(selected_lang)}</b>
            </div>
            """, unsafe_allow_html=True)

            if st.button("🚀 Generate Detailed AI Explanation", type="primary", use_container_width=True):
                with st.spinner("Retrieving reference notes and synthesizing explanations..."):
                    context_text, source_list = retrieve_context(df)
                    explanation_txt, mode_label = explain_report(df, context_text, selected_lang)
                    st.session_state.explanation = explanation_txt
                    st.session_state.sources = source_list
                    st.session_state.ai_mode = mode_label
                    st.rerun()

            if st.session_state.explanation:
                st.markdown(st.session_state.explanation)
                pdf_data = make_pdf(df, st.session_state.explanation, st.session_state.filename or "Report")
                st.download_button("📄 Download PDF Clinical Report", pdf_data, "mediexplain_report.pdf", "application/pdf")

            st.markdown('</div>', unsafe_allow_html=True)


# ==============================================================================
# PAGE 7: REPORT COMPARISON (FEATURE 3)
# ==============================================================================
elif page == "Report Comparison":
    st.markdown("""
    <div class="hero-container" style="padding: 24px 30px; margin-bottom: 20px;">
        <div class="hero-badge">Longitudinal Analytics · Delta Comparison</div>
        <h2 style="margin:0; font-family:'Outfit',sans-serif; color:white; font-size:1.8rem;">Previous Laboratory Report Comparison</h2>
        <p style="margin:4px 0 0 0; color:#e2e8f0; font-size:0.95rem;">
            Compare test metrics between baseline and follow-up reports. Track numerical deltas and status evolution safely.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-banner">
        <b>💡 CLINICAL COMPARISON RULE:</b> Tests are matched strictly by compatible units and standardized nomenclature.
        An increase or decrease does not necessarily indicate improvement or deterioration; clinical significance must be evaluated by your physician.
    </div>
    """, unsafe_allow_html=True)

    saved_reports = list_reports()

    if len(saved_reports) < 2:
        st.markdown("""
        <div class="glass-panel" style="text-align:center; padding:35px;">
            <div style="font-size:36px; margin-bottom:8px;">⚖️</div>
            <h3>At Least 2 Saved Reports Required</h3>
            <p style="color:#64748b;">You currently have {len(saved_reports)} saved report(s). Save at least two reports in SQLite to perform longitudinal comparisons.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
        rep_options = {f"#{r['id']} · {r['filename']} ({r['created_at'][:10]})": r['id'] for r in saved_reports}

        c_col1, c_col2 = st.columns(2)
        with c_col1:
            base_choice = st.selectbox("Baseline Report (Older)", list(rep_options.keys()), index=len(rep_options)-1)
        with c_col2:
            comp_choice = st.selectbox("Comparison Report (Recent)", list(rep_options.keys()), index=0)

        base_id = rep_options[base_choice]
        comp_id = rep_options[comp_choice]

        if base_id == comp_id:
            st.warning("Please choose two different reports to perform a delta comparison.")
        else:
            base_rec = get_report(base_id)
            comp_rec = get_report(comp_id)

            comp_df, comp_fig, stats = compare_two_reports(base_rec, comp_rec)

            if not comp_df.empty:
                # Comparison Metrics
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Matched Parameters", stats["total_matched"])
                m2.metric("Increased Levels", stats["increased"])
                m3.metric("Decreased Levels", stats["decreased"])
                m4.metric("Unchanged", stats["unchanged"])

                st.plotly_chart(comp_fig, use_container_width=True)

                st.subheader("Parameter Delta & Status Transition Table")
                display_cols = ["test_name", "unit", "baseline_val", "comparison_val", "delta", "pct_change", "status_evolution"]
                st.dataframe(comp_df[display_cols], use_container_width=True, hide_index=True)
            else:
                st.info("No common parameters with compatible units were found between these two reports.")

        st.markdown('</div>', unsafe_allow_html=True)


# ==============================================================================
# PAGE 8: HEALTH TIMELINE (FEATURE 4)
# ==============================================================================
elif page == "Health Timeline":
    st.markdown("""
    <div class="hero-container" style="padding: 24px 30px; margin-bottom: 20px;">
        <div class="hero-badge">Longitudinal Analytics · Health Trajectory</div>
        <h2 style="margin:0; font-family:'Outfit',sans-serif; color:white; font-size:1.8rem;">AI Laboratory Health Timeline</h2>
        <p style="margin:4px 0 0 0; color:#e2e8f0; font-size:0.95rem;">
            Track historical laboratory test trends over time across all your stored medical reports.
        </p>
    </div>
    """, unsafe_allow_html=True)

    saved_reports = [get_report(r["id"]) for r in list_reports()]

    if not saved_reports:
        st.info("No saved reports found in SQLite database. Upload and save reports to explore health timelines.")
    else:
        unique_tests, full_timeline_df = extract_timeline_data(saved_reports)

        if not unique_tests:
            st.info("No numerical test records found across saved reports.")
        else:
            st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
            selected_test = st.selectbox("Select Laboratory Test to Track:", unique_tests)

            trend_fig = plot_test_trend(full_timeline_df, selected_test)
            st.plotly_chart(trend_fig, use_container_width=True)

            # Historical data summary table
            test_sub = full_timeline_df[full_timeline_df["test_name"] == selected_test]
            st.subheader(f"Historical Records: {selected_test}")
            st.dataframe(test_sub[["date", "report_name", "value", "unit", "reference_range", "status"]], use_container_width=True, hide_index=True)

            st.markdown("""
            <div style="background:#f0fdfa; border:1px solid #ccfbf1; border-radius:10px; padding:12px; font-size:0.85rem; color:#0f766e; margin-top:14px;">
                <b>🛡️ Educational Trajectory Note:</b> The green shaded region depicts the biological reference interval detected in the report.
                Gradual shifts in baseline values should be interpreted within your complete clinical context, diet, and physical lifestyle.
            </div>
            """, unsafe_allow_html=True)

            st.markdown('</div>', unsafe_allow_html=True)


# ==============================================================================
# PAGE 9: DOCTOR CONSULTATION (FEATURE 8)
# ==============================================================================
elif page == "Doctor Consultation":
    st.markdown("""
    <div class="hero-container" style="padding: 24px 30px; margin-bottom: 20px;">
        <div class="hero-badge">Patient Empowerment · Appointment Preparation</div>
        <h2 style="margin:0; font-family:'Outfit',sans-serif; color:white; font-size:1.8rem;">Doctor Consultation Preparation Sheet</h2>
        <p style="margin:4px 0 0 0; color:#e2e8f0; font-size:0.95rem;">
            Personalized appointment guide with tailored questions, flagged metrics, and printable discussion sheets.
        </p>
    </div>
    """, unsafe_allow_html=True)

    df = st.session_state.results
    if df is None or df.empty:
        st.info("Please load or process a laboratory report in 'Upload & OCR' to generate a consultation sheet.")
    else:
        active_consult_lang = st.session_state.get("app_language", "English")
        if active_consult_lang == "Auto" or active_consult_lang.startswith("Auto"):
            active_consult_lang = "English"

        guide = generate_consultation_guide(
            df,
            st.session_state.filename or "Laboratory Report",
            language=active_consult_lang
        )

        st.markdown(f"""
        <div style="font-size:0.75rem; color:#0f766e; background:#f0fdfa; border:1px solid #ccfbf1; border-radius:8px; padding:6px 12px; margin-bottom:14px; display:inline-block;">
            🌐 Consultation Discussion Language: <b>{get_language_native_name(active_consult_lang)}</b>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
        st.markdown('<div class="section-title"><span>📋</span> Tailored Questions to Ask Your Doctor</div>', unsafe_allow_html=True)

        for idx, q in enumerate(guide["prioritized_questions"], start=1):
            st.markdown(f"**Q{idx}:** {q}")

        st.markdown("<hr style='margin:18px 0;'>", unsafe_allow_html=True)
        st.markdown('<div class="section-title"><span>⚠️</span> Laboratory Parameters Flagged for Review</div>', unsafe_allow_html=True)
        if guide["discussion_tests"]:
            for t in guide["discussion_tests"]:
                st.markdown(f"• **{t}**")
        else:
            st.markdown("• All extracted parameters were within the printed biological reference intervals.")

        # PDF Download Button
        st.write("")
        doc_pdf = make_consultation_pdf(guide)
        st.download_button(
            "📄 Download Printable Doctor Discussion Sheet (PDF)",
            doc_pdf,
            file_name="doctor_consultation_sheet.pdf",
            mime="application/pdf",
            type="primary"
        )

        st.markdown('</div>', unsafe_allow_html=True)


# ==============================================================================
# PAGE 10: REPORT HISTORY
# ==============================================================================
elif page == "Report History":
    st.markdown("""
    <div class="hero-container" style="padding: 24px 30px; margin-bottom: 20px;">
        <div class="hero-badge">Medical Record Archives · SQLite Storage</div>
        <h2 style="margin:0; font-family:'Outfit',sans-serif; color:white; font-size:1.8rem;">Clinical Report Workspace & History</h2>
        <p style="margin:4px 0 0 0; color:#e2e8f0; font-size:0.95rem;">
            Inspect, reload, and manage historical laboratory analyses processed in MediExplain AI.
        </p>
    </div>
    """, unsafe_allow_html=True)

    saved_reports = list_reports()

    if not saved_reports:
        st.markdown("""
        <div class="glass-panel" style="text-align:center; padding:40px;">
            <div style="font-size:40px; margin-bottom:10px;">📂</div>
            <h3>No Saved Reports In Repository</h3>
            <p style="color:#64748b;">Process a lab report in 'Upload & OCR' and click 'Save Verified Report' to preserve it here.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
        st.markdown(f'<div class="section-title"><span>📑</span> Stored Reports Ledger ({len(saved_reports)} Total)</div>', unsafe_allow_html=True)

        history_df = pd.DataFrame(saved_reports)
        st.dataframe(history_df[["id", "filename", "created_at", "test_count"]], use_container_width=True, hide_index=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # Inspect and Load Actions
        st.markdown('<div class="glass-panel">', unsafe_allow_html=True)
        st.markdown('<div class="section-title"><span>🔍</span> Manage Record</div>', unsafe_allow_html=True)

        selected_id = st.number_input("Enter Report ID to Inspect / Load", min_value=1, step=1)
        action_col1, action_col2 = st.columns(2)

        with action_col1:
            if st.button("📂 Load Report into Active Workspace", type="primary", use_container_width=True):
                record = get_report(int(selected_id))
                if record:
                    st.session_state.raw_text = record["raw_text"]
                    st.session_state.filename = record["filename"]
                    st.session_state.results = pd.DataFrame(record["results"])
                    st.session_state.report_id = record["id"]
                    st.success(f"Report #{selected_id} loaded successfully into active session!")
                    st.rerun()
                else:
                    st.error(f"Report ID #{selected_id} not found in database.")

        with action_col2:
            if st.button("🗑️ Delete Selected Record", use_container_width=True):
                delete_report(int(selected_id))
                st.warning(f"Deleted report #{selected_id} from SQLite database.")
                st.rerun()

        st.markdown('</div>', unsafe_allow_html=True)


# ==============================================================================
# PAGE 11: ABOUT & GUARDRAILS
# ==============================================================================
else:
    st.markdown("""
    <div class="hero-container" style="padding: 24px 30px; margin-bottom: 20px;">
        <div class="hero-badge">Clinical Ethics & System Architecture</div>
        <h2 style="margin:0; font-family:'Outfit',sans-serif; color:white; font-size:1.8rem;">About MediExplain AI & Safety Guardrails</h2>
        <p style="margin:4px 0 0 0; color:#e2e8f0; font-size:0.95rem;">
            Multimodal Generative AI-Based Medical Lab Report Explainer Using OCR, RAG, and Safety Guardrails.
        </p>
    </div>
    """, unsafe_allow_html=True)

    g_col1, g_col2 = st.columns([1, 1], gap="large")

    with g_col1:
        st.markdown("""
        <div class="glass-panel">
            <div class="section-title"><span>🛡️</span> Five Core Safety Guardrails</div>
            <div style="font-size:0.88rem; color:#334155; line-height:1.6;">
                <p><b>1. Strict Prohibition of Medical Diagnosis:</b><br/>
                MediExplain AI never diagnoses diseases or assigns pathological labels (e.g. "You have Diabetes" or "This is Leukemia"). Values are framed purely as physiological observations relative to reference ranges.</p>

                <p><b>2. Zero Prescription or Dosage Recommendations:</b><br/>
                The system will never recommend initiating, stopping, or adjusting pharmaceutical medications, therapies, or dosages.</p>

                <p><b>3. Grounded Retrieval (No Fabrications):</b><br/>
                All medical context is anchored in peer-reviewed reference literature (WHO, MedlinePlus, LOINC). If reference context does not exist, the system explicitly disclaims certainty.</p>

                <p><b>4. Biological Reference Calibration:</b><br/>
                Results are checked only against the laboratory's specific printed reference interval, noting that mild fluctuations frequently arise from diet, hydration, circadian rhythm, or assay variations.</p>

                <p><b>5. Mandatory Physician Consultation:</b><br/>
                Every report synthesized provides constructive, doctor-facing questions designed to empower patient-physician dialogue rather than replace professional clinical judgment.</p>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with g_col2:
        st.markdown("""
        <div class="glass-panel">
            <div class="section-title"><span>🏗️</span> System Architecture & Stack</div>
            <div style="font-size:0.88rem; color:#334155; line-height:1.6;">
                <p><b>Frontend & User Interface:</b><br/>
                Streamlit with customized healthcare design system, Google Fonts typography, interactive Plotly visualizations, and dynamic responsive cards.</p>

                <p><b>OCR Preprocessing Engine:</b><br/>
                • PyMuPDF (fitz) for high-accuracy digital PDF stream extraction.<br/>
                • OpenCV (CLAHE contrast, bilateral filtering, adaptive binarization) + Microsoft TrOCR / Tesseract for printed and handwritten reports.</p>

                <p><b>Retrieval-Augmented Generation (RAG):</b><br/>
                Semantic search over curated clinical knowledge bases covering Hematology, Lipids, Renal, Hepatic, Metabolic, and Thyroid panels.</p>

                <p><b>Generative AI Synthesis:</b><br/>
                Google Gemini API (Gemini 2.5 Flash / 1.5 Flash) with fallback to deterministic local clinical synthesis if API key is absent.</p>

                <p><b>Data Persistence & Export:</b><br/>
                • SQLite relational database for local history storage.<br/>
                • ReportLab PDF generator producing formatted clinical executive summaries and doctor consultation sheets.</p>
            </div>
        </div>
        """, unsafe_allow_html=True)
