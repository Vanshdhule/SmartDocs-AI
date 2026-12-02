# frontend/app.py
"""
SmartDoc AI v5 — Workspace Edition
• Workspace management (create / switch / delete)
• Each workspace = isolated ChromaDB collection
• Combined multi-doc search within a workspace
• Dual LLM (Llama 3.3 70B + Nemotron 70B) with 3-tier fallback
• LangChain LCEL streaming
• All previous features preserved
"""

import json
import os
import sys
import time
import base64
import hashlib
import html as html_lib
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from utils.logging_config import setup_logging
setup_logging()

import streamlit as st
import streamlit.components.v1 as components

from backend.ingestion_pipeline import DocumentIngestion
from backend.batch_processor    import BatchProcessor
from backend.search_engine      import SearchEngine
from backend.session_manager    import SessionManager
from utils.error_handler        import (
    validate_uploaded_file, validate_query,
    classify_openai_error, check_system_health,
    validate_env_config,
)
import logging
logger = logging.getLogger("smartdocs.app")

# ── Early env validation ──────────────────────────────────────────────────────
env_ok, env_msg = validate_env_config()
if not env_ok:
    st.error(f"🔐 **Configuration Error**\n\n{env_msg}")
    st.info("💡 Copy `.env.example` to `.env` and add your NVIDIA API keys.")
    st.stop()

try:
    from config import (
        AVAILABLE_MODELS, PRIMARY_MODEL, DEFAULT_WORKSPACE_NAME,
        EMBEDDING_MODEL, EMBEDDING_DIMENSION,
        NVIDIA_CHAT_API_KEY, NVIDIA_EMBEDDING_API_KEY,
    )
except ImportError:
    PRIMARY_MODEL          = "nvidia/nemotron-3.5-lightning-30b-a3b"
    DEFAULT_WORKSPACE_NAME = "Default"
    EMBEDDING_MODEL = os.getenv("SMARTDOCS_EMBEDDING_MODEL", "nvidia/nemotron-3.5-embed-1b")
    EMBEDDING_DIMENSION = int(os.getenv("SMARTDOCS_EMBEDDING_DIMENSION", "2048"))
    NVIDIA_CHAT_API_KEY = os.getenv("NVIDIA_CHAT_API_KEY", "")
    NVIDIA_EMBEDDING_API_KEY = os.getenv("NVIDIA_EMBEDDING_API_KEY", "")
    AVAILABLE_MODELS = {
        "⚡ Nemotron 3.5 Lightning 30B A3B (Fast)": "nvidia/nemotron-3.5-lightning-30b-a3b",
        "🧠 Nemotron 3.5 Super VL 120B A12B (Higher Capacity)": "nvidia/nemotron-3.5-super-vl-120b-a12b",
    }

st.set_page_config(
    page_title="SmartDoc AI",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS — Professional dark workspace ────────────────────────────────────────
def inject_css():
    st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root {
  --app-bg: #f5f7fb;
  --surface: #ffffff;
  --surface-soft: #f8faff;
  --border: #e6eaf2;
  --border-strong: #d8deea;
  --text: #172033;
  --muted: #667085;
  --subtle: #98a2b3;
  --primary: #4f46e5;
  --primary-dark: #4338ca;
  --primary-soft: #eef2ff;
  --success: #16845b;
  --warning: #a5660a;
  --danger: #c43d4b;
  --shadow: 0 8px 24px rgba(16, 24, 40, .045);
  /* Compatibility aliases for existing card / status markup below. */
  --bg: var(--app-bg);
  --surf: var(--surface);
  --bord: var(--border);
  --t1: var(--text);
  --t2: var(--muted);
  --tm: var(--subtle);
  --ac: var(--primary);
  --ok: var(--success);
  --err: var(--danger);
  --warn: var(--warning);
}
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif !important; }
.stApp {
  background: var(--app-bg) !important;
  color: var(--text) !important;
}
[data-testid="stAppViewContainer"] { background: var(--app-bg) !important; }
[data-testid="stHeader"] { background: rgba(245,247,251,.88) !important; }
[data-testid="stToolbar"] { right: 1.5rem; }
[data-testid="stDecoration"] { display: none; }
footer { visibility: hidden; }
.block-container {
  max-width: 1540px !important;
  padding: 2.0rem 2.35rem 3.5rem !important;
}
#MainMenu { visibility: hidden; }

/* Sidebar */
section[data-testid="stSidebar"] {
  background: #fff !important;
  border-right: 1px solid var(--border) !important;
  box-shadow: 5px 0 24px rgba(16,24,40,.025);
}
section[data-testid="stSidebar"] > div { padding: 1.25rem 1rem 2rem !important; }
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
  color: var(--muted);
}
.brand-lockup { display:flex; align-items:center; gap:.72rem; padding:.2rem .15rem .2rem; }
.brand-mark {
  width:40px; height:40px; border-radius:13px; display:flex; align-items:center;
  justify-content:center; color:#fff; font:800 18px 'Manrope',sans-serif;
  background:linear-gradient(145deg,#6366f1,#4338ca);
  box-shadow:0 7px 16px rgba(79,70,229,.22);
}
.brand { font:800 18px 'Manrope',sans-serif; color:var(--text); letter-spacing:-.55px; line-height:1.2; }
.brand-tag { font-size:10px; color:var(--subtle); margin-top:3px; letter-spacing:.45px; text-transform:uppercase; }
.sidebar-section-label { color:#98a2b3; font-size:10px; font-weight:700; letter-spacing:1.15px; text-transform:uppercase; margin:1rem .25rem .45rem; }
section[data-testid="stSidebar"] hr { border-color:var(--border) !important; margin:.9rem 0 !important; }

/* Hero */
.app-hero {
  display:flex; justify-content:space-between; align-items:center; gap:1.5rem;
  padding:1.55rem 1.75rem; margin:0 0 1.25rem;
  border:1px solid #e3e8f5; border-radius:20px;
  background:linear-gradient(112deg,#fff 0%,#fff 56%,#f0f3ff 100%);
  box-shadow:var(--shadow); position:relative; overflow:hidden;
}
.app-hero:after {
  content:""; position:absolute; width:220px; height:220px; border-radius:50%;
  right:17%; top:-150px; background:rgba(99,102,241,.07); pointer-events:none;
}
.hero-eyebrow { color:var(--primary); font-size:10px; font-weight:700; letter-spacing:1.35px; margin-bottom:.45rem; }
.hero-title { color:var(--text); font:800 clamp(23px,2.6vw,31px) 'Manrope',sans-serif; letter-spacing:-1.1px; line-height:1.2; }
.hero-title span { color:var(--primary); }
.hero-subtitle { color:var(--muted); font-size:13px; margin-top:.55rem; line-height:1.55; }
.hero-meta { z-index:1; min-width:185px; text-align:right; }
.hero-status { display:inline-flex; align-items:center; gap:.45rem; padding:.42rem .7rem; border:1px solid #d8f0e4; border-radius:30px; background:#f0faf5; color:#16734f; font-size:11px; font-weight:700; }
.hero-dot { width:7px; height:7px; border-radius:50%; background:#20a36b; box-shadow:0 0 0 3px rgba(32,163,107,.12); }
.hero-workspace { color:var(--text); font:700 14px 'Manrope',sans-serif; margin-top:.55rem; }
.hero-workspace-label { color:var(--subtle); font-size:10px; letter-spacing:.7px; text-transform:uppercase; margin-top:.12rem; }

/* Metrics */
[data-testid="stMetric"] {
  background:var(--surface) !important; border:1px solid var(--border) !important;
  border-radius:15px !important; padding:1rem 1.05rem !important;
  box-shadow:var(--shadow); min-height:104px;
}
[data-testid="stMetricLabel"] p {
  color:var(--muted) !important; font-size:10px !important;
  font-weight:700 !important; letter-spacing:.8px !important; text-transform:uppercase;
}
[data-testid="stMetricValue"] { color:var(--text) !important; font:800 24px 'Manrope',sans-serif !important; }
[data-testid="stMetricDelta"] { font-size:11px !important; }

/* Navigation tabs */
.stTabs { margin-top:.2rem; }
.stTabs [data-baseweb="tab-list"] {
  gap:.35rem; background:#edf0f6; padding:.35rem; border:1px solid #e6eaf2;
  border-radius:13px; width:fit-content; max-width:100%;
}
.stTabs [data-baseweb="tab-highlight"] { display:none !important; }
.stTabs [data-baseweb="tab-border"] { display:none !important; }
.stTabs [data-baseweb="tab"] {
  height:40px; background:transparent; border:0 !important; border-radius:9px;
  color:#667085 !important; font-size:12px; font-weight:700; padding:0 1.15rem;
}
.stTabs [data-baseweb="tab"] p { font-size:12px; }
.stTabs [data-baseweb="tab"][aria-selected="true"] {
  background:#fff !important; color:var(--primary) !important;
  box-shadow:0 2px 8px rgba(16,24,40,.08);
}

/* Headings and copy */
h1, h2, h3, h4 { color:var(--text) !important; font-family:'Manrope',sans-serif !important; letter-spacing:-.45px; }
h2 { font-size:23px !important; font-weight:800 !important; margin-bottom:.25rem !important; }
h3 { font-size:18px !important; font-weight:750 !important; }
h4 { font-size:15px !important; font-weight:750 !important; }
p, li { color:var(--muted); }
[data-testid="stCaptionContainer"] { color:var(--muted) !important; }

/* Buttons */
.stButton > button, .stDownloadButton > button {
  min-height:39px; border-radius:10px !important; border:1px solid var(--border-strong) !important;
  background:#fff !important; color:#344054 !important; font-size:12px !important;
  font-weight:700 !important; padding:.48rem .9rem !important;
  box-shadow:0 1px 2px rgba(16,24,40,.035); transition:all .16s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
  border-color:#a5b4fc !important; color:var(--primary) !important;
  background:#f8f9ff !important; transform:translateY(-1px);
}
.stButton > button[kind="primary"],
.stButton > button[data-testid="baseButton-primary"],
.stDownloadButton > button[kind="primary"],
.stDownloadButton > button[data-testid="baseButton-primary"] {
  background:var(--primary) !important; color:#fff !important; border-color:var(--primary) !important;
  box-shadow:0 4px 10px rgba(79,70,229,.18);
}
.stButton > button[kind="primary"]:hover,
.stButton > button[data-testid="baseButton-primary"]:hover,
.stDownloadButton > button[kind="primary"]:hover,
.stDownloadButton > button[data-testid="baseButton-primary"]:hover {
  background:var(--primary-dark) !important; border-color:var(--primary-dark) !important; color:#fff !important;
}

/* Inputs */
.stTextInput input, .stTextArea textarea {
  background:#fff !important; color:var(--text) !important;
  border:1px solid var(--border-strong) !important; border-radius:10px !important;
  font-size:13px !important; box-shadow:none !important;
}
.stTextInput input:focus, .stTextArea textarea:focus {
  border-color:#818cf8 !important; box-shadow:0 0 0 3px rgba(99,102,241,.10) !important;
}
.stSelectbox [data-baseweb="select"] > div, .stMultiSelect [data-baseweb="select"] > div {
  background:#fff !important; border-color:var(--border-strong) !important; border-radius:10px !important;
}
.stSelectbox label, .stMultiSelect label, .stTextInput label, .stTextArea label,
.stSlider label, .stCheckbox label { color:#475467 !important; font-size:12px !important; font-weight:600 !important; }
.stCheckbox label p { color:#475467 !important; }
[data-baseweb="popover"] { color:var(--text) !important; }

/* File uploader */
[data-testid="stFileUploader"] {
  background:#fff; border:1px dashed #c7cfe0; border-radius:14px; padding:.45rem;
}
[data-testid="stFileUploaderDropzone"] { background:#f9faff !important; border:0 !important; border-radius:10px !important; }
[data-testid="stFileUploaderDropzone"] * { color:#475467 !important; }
[data-testid="stFileUploaderDropzone"] button {
  border:1px solid #d8def0 !important; background:#fff !important; color:var(--primary) !important; border-radius:8px !important;
}

/* Expanders and alerts */
[data-testid="stExpander"] {
  border:1px solid var(--border) !important; border-radius:13px !important;
  background:#fff !important; box-shadow:0 2px 7px rgba(16,24,40,.025); overflow:hidden;
}
[data-testid="stExpander"] summary { color:var(--text) !important; font-size:12px !important; font-weight:700 !important; }
[data-testid="stAlert"] { border-radius:12px !important; border-width:1px !important; }
.stProgress > div > div > div { background:var(--primary) !important; border-radius:8px !important; }
hr, .hr { border:0 !important; border-top:1px solid var(--border) !important; margin:1rem 0 !important; }

/* Reusable cards */
.card, .doc-card, .src-wrap, .ws-card {
  background:#fff; border:1px solid var(--border); border-radius:13px;
  padding:.9rem 1rem; margin:.45rem 0; box-shadow:0 2px 7px rgba(16,24,40,.025);
}
.doc-name, .ws-name { color:var(--text); font-size:13px; font-weight:700; overflow-wrap:anywhere; }
.doc-meta, .ws-meta, .src-pct { color:var(--subtle); font-size:10px; margin-top:.25rem; }
.ws-card.active { border-color:#c7d2fe; background:#f7f8ff !important; box-shadow:inset 3px 0 0 var(--primary); }
.src-lbl { color:var(--text); font-size:12px; font-weight:650; margin-bottom:.4rem; overflow-wrap:anywhere; }
.src-track { width:100%; height:6px; background:#edf0f6; border-radius:20px; overflow:hidden; }
.src-fill { height:6px; border-radius:20px; background:linear-gradient(90deg,#6366f1,#8b9cf8); }
.perf-metric { display:flex; flex-direction:column; align-items:center; justify-content:center; background:#fff; border:1px solid var(--border); border-radius:12px; padding:.9rem .65rem; text-align:center; box-shadow:var(--shadow); }
.perf-val { color:var(--primary); font:800 21px 'Manrope',sans-serif; }
.perf-lbl { color:var(--subtle); font-size:9px; font-weight:700; letter-spacing:.8px; text-transform:uppercase; margin-top:.25rem; }

/* Conversation */
.user-msg, .ai-msg {
  max-width:82%; padding:.9rem 1.05rem; margin:.35rem 0 .8rem;
  font-size:13px; line-height:1.75; overflow-wrap:anywhere; white-space:normal;
}
.user-msg {
  margin-left:auto; color:#fff; background:linear-gradient(135deg,#5552df,#4945c5);
  border:1px solid #5552df; border-radius:16px 16px 4px 16px;
  box-shadow:0 4px 12px rgba(79,70,229,.10);
}
.ai-msg {
  margin-right:auto; color:#344054; background:#fff;
  border:1px solid var(--border); border-radius:4px 16px 16px 16px;
  box-shadow:0 3px 10px rgba(16,24,40,.035);
}
.msg-meta { color:var(--subtle); font-size:10px; font-weight:700; letter-spacing:.15px; margin:.2rem 0 .25rem; }
.cite, .model-badge, .ws-badge, .fallback-badge {
  display:inline-block; border-radius:20px; padding:.2rem .55rem;
  font-size:10px; font-weight:700; margin:2px;
}
.cite { color:#4338ca; background:#eef2ff; border:1px solid #dfe4ff; }
.model-badge { color:#4338ca; background:#f1f2ff; border:1px solid #e0e3ff; }
.ws-badge { color:#16734f; background:#effaf4; border:1px solid #d5f0e1; }
.fallback-badge { color:#9a6108; background:#fff8e8; border:1px solid #f5e5bd; }

/* Dataframes */
[data-testid="stDataFrame"] { border:1px solid var(--border); border-radius:12px; overflow:hidden; }

@media (max-width: 900px) {
  .block-container { padding:1.25rem 1rem 2.5rem !important; }
  .app-hero { align-items:flex-start; flex-direction:column; padding:1.25rem; }
  .hero-meta { text-align:left; }
  .stTabs [data-baseweb="tab-list"] { width:100%; overflow-x:auto; }
  .stTabs [data-baseweb="tab"] { padding:0 .75rem; }
  .user-msg, .ai-msg { max-width:96%; }
}


/* -------------------------------------------------------------------------
   SMARTDOC AI — PROFESSIONAL DARK THEME
   Theme-only overrides: existing layout and application logic are retained.
   ------------------------------------------------------------------------- */
:root {
  color-scheme: dark;
  --app-bg: #0b1120;
  --surface: #121b2b;
  --surface-soft: #172338;
  --border: #26364f;
  --border-strong: #344762;
  --text: #e7edf7;
  --muted: #a4b1c5;
  --subtle: #7f8da5;
  --primary: #8588ff;
  --primary-dark: #6d70ed;
  --primary-soft: #24294b;
  --success: #4cc99a;
  --warning: #f0bd66;
  --danger: #f07886;
  --shadow: 0 10px 28px rgba(0, 0, 0, .20);
  --bg: var(--app-bg);
  --surf: var(--surface);
  --bord: var(--border);
  --t1: var(--text);
  --t2: var(--muted);
  --tm: var(--subtle);
  --ac: var(--primary);
  --ok: var(--success);
  --err: var(--danger);
  --warn: var(--warning);
}

html, body, [class*="css"] { color-scheme: dark !important; }
body, .stApp, [data-testid="stAppViewContainer"],
[data-testid="stMain"], .main, .block-container {
  background: var(--app-bg) !important;
  color: var(--text) !important;
}
[data-testid="stHeader"] {
  background: rgba(11, 17, 32, .92) !important;
  border-bottom: 1px solid rgba(38, 54, 79, .55) !important;
}
[data-testid="stToolbar"] { color: var(--muted) !important; }
[data-testid="stDecoration"] { display: none !important; }

/* Sidebar */
section[data-testid="stSidebar"],
section[data-testid="stSidebar"] > div,
section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
  background: #0e1727 !important;
  color: var(--text) !important;
}
section[data-testid="stSidebar"] {
  border-right: 1px solid var(--border) !important;
  box-shadow: 8px 0 30px rgba(0, 0, 0, .12) !important;
}
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] small {
  color: var(--muted);
}
section[data-testid="stSidebar"] hr { border-color: var(--border) !important; }
.brand { color: var(--text) !important; }
.brand-tag, .sidebar-section-label { color: var(--subtle) !important; }
.brand-mark {
  background: linear-gradient(145deg, #777bfa, #4d52c9) !important;
  box-shadow: 0 7px 20px rgba(104, 108, 245, .25) !important;
}

/* Hero and workspace banner */
.app-hero {
  background: linear-gradient(112deg, #141f32 0%, #172238 58%, #20294a 100%) !important;
  border: 1px solid #2b3b58 !important;
  box-shadow: 0 14px 34px rgba(0, 0, 0, .20) !important;
}
.app-hero:after { background: rgba(133, 136, 255, .10) !important; }
.hero-title, .hero-workspace { color: var(--text) !important; }
.hero-title span, .hero-eyebrow { color: #a3a5ff !important; }
.hero-subtitle, .hero-workspace-label { color: var(--muted) !important; }
.hero-status {
  color: #72ddb2 !important;
  background: rgba(38, 151, 108, .13) !important;
  border-color: rgba(76, 201, 154, .30) !important;
}
.hero-dot { background: #4cc99a !important; }

/* Metric cards */
[data-testid="stMetric"] {
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  box-shadow: var(--shadow) !important;
}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p {
  color: var(--muted) !important;
}
[data-testid="stMetricValue"] { color: var(--text) !important; }
[data-testid="stMetricDelta"] { color: var(--muted) !important; }

/* Tabs / navigation */
.stTabs [data-baseweb="tab-list"] {
  background: #111b2b !important;
  border: 1px solid var(--border) !important;
}
.stTabs [data-baseweb="tab"], .stTabs [data-baseweb="tab"] p {
  color: var(--muted) !important;
}
.stTabs [data-baseweb="tab"][aria-selected="true"],
.stTabs [data-baseweb="tab"][aria-selected="true"] p {
  color: #f0f1ff !important;
  background: #252b4d !important;
}
.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"] { background: var(--primary) !important; }

/* Typography */
h1, h2, h3, h4, h5, h6,
[data-testid="stMarkdownContainer"] h1,
[data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3,
[data-testid="stMarkdownContainer"] h4 {
  color: var(--text) !important;
}
p, li, label, .stMarkdown, [data-testid="stCaptionContainer"] {
  color: var(--muted);
}
[data-testid="stCaptionContainer"] p { color: var(--subtle) !important; }

/* Inputs and selection controls */
.stTextInput input, .stTextArea textarea,
[data-baseweb="input"] input, [data-baseweb="textarea"] textarea {
  color: var(--text) !important;
  background: #0f1929 !important;
  border: 1px solid var(--border-strong) !important;
  caret-color: var(--primary) !important;
}
.stTextInput input::placeholder, .stTextArea textarea::placeholder,
[data-baseweb="input"] input::placeholder,
[data-baseweb="textarea"] textarea::placeholder {
  color: #71819b !important;
  opacity: 1 !important;
}
.stTextInput input:focus, .stTextArea textarea:focus,
[data-baseweb="input"]:focus-within,
[data-baseweb="textarea"]:focus-within {
  border-color: var(--primary) !important;
  box-shadow: 0 0 0 1px rgba(133, 136, 255, .22) !important;
}
.stSelectbox [data-baseweb="select"] > div,
.stMultiSelect [data-baseweb="select"] > div,
[data-baseweb="select"] > div {
  color: var(--text) !important;
  background: #0f1929 !important;
  border-color: var(--border-strong) !important;
}
[data-baseweb="select"] input { color: var(--text) !important; }
[data-baseweb="tag"] {
  color: #e5e6ff !important;
  background: #292f55 !important;
  border: 1px solid #414878 !important;
}
.stSlider label, .stCheckbox label, .stRadio label,
.stCheckbox label p, .stRadio label p { color: var(--muted) !important; }
[data-testid="stCheckbox"] svg, [data-testid="stRadio"] svg { color: var(--primary) !important; }

/* Dropdowns and popovers */
[data-baseweb="popover"], [data-baseweb="menu"],
[data-testid="stPopover"] [data-baseweb="popover"] {
  background: #172338 !important;
  border: 1px solid var(--border-strong) !important;
}
[role="listbox"], [role="option"],
[data-baseweb="menu"] li, [data-baseweb="select"] [role="option"] {
  color: var(--text) !important;
  background: #172338 !important;
}
[role="option"]:hover, [aria-selected="true"][role="option"] {
  background: #263452 !important;
}

/* Buttons */
.stButton > button, .stDownloadButton > button,
[data-testid="stFormSubmitButton"] button {
  color: #fff !important;
  background: linear-gradient(135deg, #686cf0, #5358ce) !important;
  border: 1px solid rgba(151, 153, 255, .24) !important;
  box-shadow: 0 5px 14px rgba(74, 78, 190, .22) !important;
}
.stButton > button:hover, .stDownloadButton > button:hover,
[data-testid="stFormSubmitButton"] button:hover {
  color: #fff !important;
  background: linear-gradient(135deg, #777bff, #5d62df) !important;
  border-color: rgba(170, 171, 255, .45) !important;
  transform: translateY(-1px);
}
.stButton > button:focus, .stDownloadButton > button:focus {
  box-shadow: 0 0 0 2px rgba(133, 136, 255, .28) !important;
}

/* Upload dropzone */
[data-testid="stFileUploader"],
[data-testid="stFileUploaderDropzone"] {
  background: #111c2d !important;
  border: 1px dashed #3b4d6c !important;
  border-radius: 14px !important;
}
[data-testid="stFileUploaderDropzone"] * {
  color: var(--muted) !important;
}
[data-testid="stFileUploaderDropzone"] button {
  color: #e9eaff !important;
  background: #292f55 !important;
  border: 1px solid #454b7c !important;
}
[data-testid="stFileUploader"] section { background: transparent !important; }

/* Expanders, cards and data panels */
[data-testid="stExpander"] {
  background: #121d2e !important;
  border: 1px solid var(--border) !important;
  border-radius: 13px !important;
}
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p {
  color: var(--text) !important;
}
[data-testid="stExpander"] summary:hover { color: #b5b6ff !important; }
.card, .doc-card, .src-wrap, .ws-card, .perf-metric {
  color: var(--text) !important;
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  box-shadow: var(--shadow) !important;
}
.ws-card.active {
  background: #1b2340 !important;
  border-color: #777bfa !important;
  box-shadow: 0 0 0 1px rgba(133, 136, 255, .14) !important;
}
.doc-name, .ws-name, .src-lbl, .perf-val { color: var(--text) !important; }
.doc-meta, .ws-meta, .src-pct, .perf-lbl { color: var(--subtle) !important; }
.src-track { background: #27364e !important; }
.src-fill { background: linear-gradient(90deg, #7478f4, #9a9cff) !important; }
hr, .hr { border-color: var(--border) !important; }

/* Chat */
.user-msg {
  color: #fff !important;
  background: linear-gradient(135deg, #5e63e8, #484db8) !important;
  border-color: #686cf0 !important;
  box-shadow: 0 5px 16px rgba(49, 53, 145, .22) !important;
}
.ai-msg {
  color: #e4ebf6 !important;
  background: #151f30 !important;
  border: 1px solid #2b3b54 !important;
  box-shadow: 0 5px 16px rgba(0, 0, 0, .12) !important;
}
.msg-meta { color: var(--subtle) !important; }
.cite, .model-badge {
  color: #c4c5ff !important;
  background: rgba(112, 116, 242, .13) !important;
  border: 1px solid rgba(133, 136, 255, .30) !important;
}
.ws-badge {
  color: #7de0b7 !important;
  background: rgba(55, 170, 125, .12) !important;
  border: 1px solid rgba(76, 201, 154, .28) !important;
}
.fallback-badge {
  color: #f4cb84 !important;
  background: rgba(210, 151, 58, .12) !important;
  border: 1px solid rgba(240, 189, 102, .28) !important;
}

/* Status banners / alerts */
[data-testid="stAlert"] {
  color: var(--text) !important;
  background: #152238 !important;
  border: 1px solid #30445f !important;
}
[data-testid="stAlert"] p,
[data-testid="stAlert"] span,
[data-testid="stAlert"] [data-testid="stMarkdownContainer"] {
  color: inherit !important;
}
.stAlert [data-testid="stMarkdownContainer"] p { color: var(--text) !important; }
.stProgress > div { background: #27364e !important; }
.stProgress > div > div > div {
  background: linear-gradient(90deg, #7478f4, #a1a3ff) !important;
}

/* Tables and dataframe frames */
[data-testid="stDataFrame"], [data-testid="stTable"] {
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 12px !important;
}
[data-testid="stDataFrame"] *, [data-testid="stTable"] * {
  color: var(--text);
}

/* Scrollbars */
* { scrollbar-color: #394967 #111a29; }
*::-webkit-scrollbar { width: 9px; height: 9px; }
*::-webkit-scrollbar-track { background: #0e1727; }
*::-webkit-scrollbar-thumb { background: #354563; border-radius: 10px; }
*::-webkit-scrollbar-thumb:hover { background: #4a5d7e; }



/* Rich AI responses, source explorer, library and upload queue */
[data-testid="stVerticalBlockBorderWrapper"] {
  background: #121b2b !important;
  border: 1px solid #26364f !important;
  border-radius: 15px !important;
}
[data-testid="stVerticalBlockBorderWrapper"] [data-testid="stMarkdownContainer"] {
  color: #e7edf7 !important;
}
[data-testid="stVerticalBlockBorderWrapper"] h1,
[data-testid="stVerticalBlockBorderWrapper"] h2,
[data-testid="stVerticalBlockBorderWrapper"] h3,
[data-testid="stVerticalBlockBorderWrapper"] h4 { color: #eef2ff !important; }
[data-testid="stVerticalBlockBorderWrapper"] table {
  width: 100%; border-collapse: collapse; font-size: 12px;
}
[data-testid="stVerticalBlockBorderWrapper"] th {
  background: #202d43; color: #e7edf7; text-align: left;
}
[data-testid="stVerticalBlockBorderWrapper"] td,
[data-testid="stVerticalBlockBorderWrapper"] th {
  padding: .55rem .7rem; border: 1px solid #344762;
}
[data-testid="stVerticalBlockBorderWrapper"] pre,
[data-testid="stVerticalBlockBorderWrapper"] code {
  background: #0b1423 !important; color: #dbe6ff !important;
  border: 1px solid #2a3b56 !important; border-radius: 9px !important;
}
[data-testid="stVerticalBlockBorderWrapper"] blockquote {
  border-left: 3px solid #8588ff; color: #b5c1d5;
}
.citation-note { color:#9eabc0; font-size:11px; }
.library-card {
  background: linear-gradient(145deg,#152238,#111b2c);
  border:1px solid #2b3c58; border-radius:15px;
  padding:1rem 1.05rem; margin:.2rem 0 .55rem;
  box-shadow:0 8px 22px rgba(0,0,0,.12);
}
.library-card-title { color:#edf2ff; font-size:14px; font-weight:700; overflow-wrap:anywhere; }
.library-card-meta { color:#8fa0ba; font-size:11px; margin-top:.45rem; }
.library-card-summary { color:#b8c4d8; font-size:12px; line-height:1.6; margin-top:.7rem; }
.upload-queue { border:1px solid #26364f; border-radius:13px; overflow:hidden; margin:.5rem 0 1rem; }
.upload-queue-row { display:grid; grid-template-columns:minmax(0,1fr) auto auto; align-items:center; gap:.8rem; padding:.72rem .85rem; border-bottom:1px solid #26364f; background:#121d2e; }
.upload-queue-row:last-child { border-bottom:0; }
.upload-file-name { color:#e7edf7; font-size:12px; font-weight:650; overflow-wrap:anywhere; }
.upload-file-meta { color:#8292aa; font-size:10px; white-space:nowrap; }
.upload-state { padding:.22rem .55rem; border-radius:20px; font-size:10px; font-weight:700; white-space:nowrap; }
.upload-state.queued { color:#b6c3d7; background:#25344b; }
.upload-state.processing { color:#ffdb91; background:rgba(184,128,38,.18); }
.upload-state.complete { color:#80e0b8; background:rgba(43,154,111,.16); }
.upload-state.failed { color:#ff9ca7; background:rgba(195,71,89,.17); }
.quick-prompt-caption { color:#9aa9be; font-size:11px; margin-bottom:.4rem; }
.model-info-line { color:#a4b1c5; font-size:11px; line-height:1.8; overflow-wrap:anywhere; }
.system-status-pill { display:inline-block; padding:.22rem .55rem; border-radius:20px; font-size:10px; font-weight:700; }
.system-status-pill.ok { color:#80e0b8; background:rgba(43,154,111,.16); }
.system-status-pill.unknown { color:#f2ce8d; background:rgba(184,128,38,.16); }
@media (max-width: 760px) {
  .upload-queue-row { grid-template-columns:minmax(0,1fr) auto; }
  .upload-file-meta { display:none; }
}

</style>
""", unsafe_allow_html=True)


# ── Session bootstrap ─────────────────────────────────────────────────────────
sm = SessionManager()

if "session" not in st.session_state:
    st.session_state.session = sm.create_session()
    st.session_state.query_cache     = []
    st.session_state.search_results  = []
    st.session_state.results_page    = 0
    st.session_state.pdf_b64         = {}
    st.session_state.active_model    = PRIMARY_MODEL
    st.session_state.chroma_synced   = False
    st.session_state.last_sent_q     = ""
    st.session_state._send_lock      = False

sess = st.session_state.session

# Rebind stateful engines whenever a new or restored session becomes active.
# This keeps the displayed workspace, ingestion pipeline, and query engine aligned.
active_session_workspace = sm.get_active_workspace(sess)
if st.session_state.get("bound_session_id") != sess.get("session_id"):
    selected_model = st.session_state.get("active_model", PRIMARY_MODEL)
    st.session_state.pipeline = DocumentIngestion(workspace=active_session_workspace)
    st.session_state.search_engine = SearchEngine(
        model=selected_model, workspace=active_session_workspace,
    )
    st.session_state.batch_processor = BatchProcessor()
    st.session_state.active_model = selected_model
    st.session_state.query_cache = []
    st.session_state.search_results = []
    st.session_state.results_page = 0
    st.session_state.pdf_b64 = {}
    st.session_state.qa_scope_signature = None
    st.session_state.bound_session_id = sess.get("session_id")
    st.session_state.bound_workspace = active_session_workspace
    st.session_state.chroma_synced = False
elif st.session_state.get("bound_workspace") != active_session_workspace:
    st.session_state.pipeline.switch_workspace(active_session_workspace)
    st.session_state.search_engine.switch_workspace(active_session_workspace)
    st.session_state.query_cache = []
    st.session_state.search_results = []
    st.session_state.qa_scope_signature = None
    st.session_state.bound_workspace = active_session_workspace

# Persist last activity so the session timeout is based on real use, not only
# the last explicit Save or autosave event.
sm.touch_session(sess, persist=True)
inject_css()

RESULTS_PER_PAGE = 3


# ── Helpers ───────────────────────────────────────────────────────────────────

@st.cache_data(ttl=300, show_spinner=False)
def cached_health():
    return check_system_health()

def _ts(m):
    ts = m.get("timestamp", "")
    if isinstance(ts, datetime): return ts.strftime("%H:%M")
    if isinstance(ts, str) and "T" in ts: return ts[11:16]
    return str(ts)[:5]

def _active_ws() -> str:
    return sm.get_active_workspace(sess)

def _ws_docs() -> list:
    return sm.get_workspace_docs(sess)

def _db_count() -> int:
    try:
        return st.session_state.pipeline.vector_db \
            .get_collection_stats().get("count", 0)
    except Exception:
        return 0

def _model_label(model_id: str) -> str:
    for label, mid in AVAILABLE_MODELS.items():
        if mid == model_id:
            return label
    return model_id

def _encode_pdf(f) -> str:
    if hasattr(f, "getvalue"):
        f.seek(0)
        return base64.b64encode(f.getvalue()).decode()
    with open(f, "rb") as fh:
        return base64.b64encode(fh.read()).decode()

def _check_current_nvidia_api_health(chat_model: str | None = None) -> tuple[bool, str]:
    """Verify the configured chat and embedding endpoints using current model IDs."""
    if not NVIDIA_CHAT_API_KEY or not NVIDIA_EMBEDDING_API_KEY:
        return False, "NVIDIA chat or embedding API key is missing. Check your .env file."

    chat_model = chat_model or PRIMARY_MODEL
    try:
        from openai import OpenAI

        chat_client = OpenAI(
            api_key=NVIDIA_CHAT_API_KEY,
            base_url="https://integrate.api.nvidia.com/v1",
            timeout=30.0,
        )
        chat_client.chat.completions.create(
            model=chat_model,
            messages=[{"role": "user", "content": "Reply with OK."}],
            max_tokens=8,
        )

        embedding_client = OpenAI(
            api_key=NVIDIA_EMBEDDING_API_KEY,
            base_url="https://integrate.api.nvidia.com/v1",
            timeout=30.0,
        )
        embedding_response = embedding_client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=["SmartDoc AI endpoint connectivity check."],
            # Match the configured vector size used by the shared health check
            # and vector database. Without this, NVIDIA may return its default
            # 2048-dimensional output even when SmartDoc is configured for 1024.
            extra_body={
                "input_type": "passage",
                "truncate": "END",
                "dimensions": int(EMBEDDING_DIMENSION),
                "embedding_type": "float",
            },
        )
        vectors = getattr(embedding_response, "data", None) or []
        if not vectors:
            return False, f"Embedding model '{EMBEDDING_MODEL}' returned no vectors."
        dimensions = len(vectors[0].embedding)
        if dimensions != EMBEDDING_DIMENSION:
            return False, (
                f"Embedding endpoint returned {dimensions} dimensions; "
                f"the configured vector size is {EMBEDDING_DIMENSION}."
            )
        return True, f"Chat model {chat_model} and embedding model {EMBEDDING_MODEL} are responding."
    except Exception as exc:
        return False, classify_openai_error(exc)


def _build_citation_context(citations: list, chunks: list) -> list:
    """Keep small, message-scoped excerpts for each citation in conversation history."""
    context = []
    chunks = chunks if isinstance(chunks, list) else []
    for citation in (citations or [])[:8]:
        filename = str(citation.get("file", ""))
        page = str(citation.get("page", ""))
        filename_key = Path(filename).name.casefold()
        matches = []
        for chunk in chunks:
            source = str(chunk.get("source", ""))
            chunk_page = str(chunk.get("page", ""))
            if Path(source).name.casefold() == filename_key and chunk_page == page:
                matches.append(chunk)
        matches.sort(
            key=lambda item: float(item.get("relevance_score") or 0), reverse=True
        )
        for match in matches[:2]:
            context.append({
                "file": filename,
                "page": page,
                "text": str(match.get("text", ""))[:1000],
                "relevance_score": match.get("relevance_score"),
            })
    return context[:12]


def _retrieval_diagnostic_rows(retrieved_chunks: list, context_chunks: list, context_trace_available: bool = False) -> list:
    """Join ranked retrieval, actual LLM context inclusion."""
    context_ids = {
        str(item.get("passage_id")) for item in (context_chunks or [])
        if item.get("passage_id")
    }

    rows = []
    for index, chunk in enumerate(retrieved_chunks or [], start=1):
        passage_id = str(chunk.get("passage_id") or f"P{index:02d}")
        source = str(chunk.get("source") or chunk.get("source_file") or "Unknown")
        page = chunk.get("page", chunk.get("page_number", "?"))
        score = chunk.get("relevance_score")
        rows.append({
            "rank": chunk.get("rank", index),
            "passage_id": passage_id,
            "source": source,
            "page": page,
            "relevance_score": round(float(score), 4) if isinstance(score, (int, float)) else None,
            "sent_to_llm": (passage_id in context_ids) if context_trace_available else None,
            "text": str(chunk.get("text", "")),
            "chunk_id": chunk.get("chunk_id"),
            "chunk_index": chunk.get("chunk_index"),
        })
    return rows


def _render_retrieval_diagnostics(msg: dict, response_index: int) -> None:
    """Render per-answer ranked retrieval and evidence-trace diagnostics."""
    retrieved = msg.get("retrieved_chunks", []) or []
    if not retrieved:
        return
    context_chunks = msg.get("context_chunks", []) or []
    context_trace_available = bool(msg.get("context_trace_available", False))
    rows = _retrieval_diagnostic_rows(
        retrieved, context_chunks, context_trace_available,
    )
    sources = sorted({str(row["source"]) for row in rows})
    sent_count = sum(row["sent_to_llm"] is True for row in rows)
    scores = [row["relevance_score"] for row in rows if row["relevance_score"] is not None]

    with st.expander(f"🔎 Retrieval diagnostics · response {response_index + 1}", expanded=False):
        st.caption(
            "Trace from vector retrieval → context passed to the LLM. "
            "Citations identify source pages, not unique chunk IDs; page-linked passages are therefore an evidence trace, "
            "not proof that one exact chunk caused a generated sentence. Relevance scores are similarity indicators, "
            "not probabilities or citation-quality scores."
        )
        metric_cols = st.columns(4)
        metric_cols[0].metric("Retrieved chunks", len(rows))
        metric_cols[1].metric("Source documents", len(sources))
        metric_cols[2].metric("Sent to LLM", sent_count if context_trace_available else "Unknown")
        metric_cols[3].metric("Context-linked", sum(row["sent_to_llm"] is True for row in rows))
        if scores:
            st.caption(
                f"Relevance score range: {min(scores):.4f}–{max(scores):.4f} · "
                f"Average: {sum(scores) / len(scores):.4f}"
            )

        st.markdown("**Source documents**")
        for source in sources:
            count = sum(row["source"] == source for row in rows)
            st.write(f"• {source} — {count} retrieved passage(s)")

        st.markdown("**Passage-level trace**")
        display_rows = [
            {
                "Rank": row["rank"],
                "Passage": row["passage_id"],
                "Source": row["source"],
                "Page": row["page"],
                "Relevance score": row["relevance_score"],
                "Sent to LLM": (
                    "Yes" if row["sent_to_llm"] is True
                    else "No" if row["sent_to_llm"] is False
                    else "Unknown"
                ),
            }
            for row in rows
        ]
        st.dataframe(display_rows, use_container_width=True, hide_index=True)

        options = [
            f"{row['passage_id']} · rank {row['rank']} · {Path(row['source']).name} · p.{row['page']}"
            for row in rows
        ]
        selected_label = st.selectbox(
            "Inspect retrieved passage",
            options=options,
            key=f"retrieval_inspect_{response_index}",
        )
        selected_index = options.index(selected_label)
        selected_row = rows[selected_index]
        tags = []
        if selected_row["sent_to_llm"] is True:
            tags.append("Included in LLM context")
        elif selected_row["sent_to_llm"] is False:
            tags.append("Not included in LLM context")
        else:
            tags.append("LLM context trace unavailable for this answer")
        st.caption(" · ".join(tags))
        st.text_area(
            "Passage text",
            value=selected_row["text"],
            height=190,
            disabled=True,
            key=f"retrieval_text_{response_index}",
        )


def _render_upload_queue(files: list, statuses: dict) -> str:
    """Build a compact, escaped HTML queue for the upload workflow."""
    rows = []
    for uploaded in files:
        name = str(getattr(uploaded, "name", "PDF document"))
        status = statuses.get(name, "Queued")
        status_class = {
            "Queued": "queued",
            "Processed": "processing",
            "Indexed": "complete",
            "Already indexed": "complete",
            "Failed": "failed",
        }.get(status, "queued")
        size = getattr(uploaded, "size", 0) or 0
        size_label = f"{size / (1024 * 1024):.2f} MB" if size else "PDF"
        rows.append(
            '<div class="upload-queue-row">'
            f'<div class="upload-file-name">📄 {html_lib.escape(name)}</div>'
            f'<div class="upload-file-meta">{html_lib.escape(size_label)}</div>'
            f'<span class="upload-state {status_class}">{html_lib.escape(status)}</span>'
            '</div>'
        )
    return '<div class="upload-queue">' + "".join(rows) + '</div>'

def _render_badges(cites: list, source_context: list | None = None):
    """Render citations as expandable, inspectable source references."""
    if not cites:
        return
    source_context = source_context or []
    st.markdown("**Sources cited**")
    for index, citation in enumerate(cites):
        filename = str(citation.get("file", "Unknown source"))
        page = str(citation.get("page", "?"))
        # Escape filename and page for safe display in label
        safe_filename = html_lib.escape(filename)
        safe_page = html_lib.escape(page)
        label = f"Source {index + 1} — {safe_filename} · Page {safe_page}"
        with st.expander(label, expanded=False):
            matches = [
                item for item in source_context
                if str(item.get("file", "")).casefold() == filename.casefold()
                and str(item.get("page", "")) == page
            ]
            if matches:
                st.caption("Retrieved passage(s) associated with this citation")
                for match_index, match in enumerate(matches, start=1):
                    score = match.get("relevance_score")
                    if score is not None:
                        st.caption(f"Passage {match_index} · relevance {float(score):.3f}")
                    st.text(str(match.get("text", "")) or "No excerpt was returned.")
            pdf_data = st.session_state.get("pdf_b64", {}).get(filename)
            if pdf_data:
                st.markdown("**PDF page preview**")
                try:
                    page_number = max(1, int(page))
                except (TypeError, ValueError):
                    page_number = 1
                components.html(
                    f'<iframe src="data:application/pdf;base64,{pdf_data}#page={page_number}" '
                    'width="100%" height="430px" '
                    'style="border:1px solid #344762;border-radius:12px;background:#121b2b;"></iframe>',
                    height=440,
                    scrolling=False,
                )
            else:
                st.caption(
                    "The matching PDF is not cached in this browser session. "
                    "The citation and retrieved passage remain available above."
                )

def _render_bars(dist: dict):
    if not dist or not dist.get("percentages"): return
    st.caption("**Document contribution:**")
    for src, pct in dist["percentages"].items():
        short = html_lib.escape(str(src[-30:] if len(str(src)) > 30 else src))
        st.markdown(f"""
<div class="src-wrap">
  <div class="src-lbl">📎 {short}</div>
  <div class="src-track">
    <div class="src-fill" style="width:{int(pct)}%;"></div>
  </div>
  <div class="src-pct">{pct}% of retrieved chunks</div>
</div>""", unsafe_allow_html=True)

def _switch_workspace(new_ws: str):
    """Switch all stateful components to a new workspace."""
    sm.set_active_workspace(sess, new_ws)
    st.session_state.pipeline.switch_workspace(new_ws)
    # Recreate SearchEngine with new workspace to avoid stale references
    selected_model = st.session_state.get("active_model", PRIMARY_MODEL)
    st.session_state.search_engine = SearchEngine(
        model=selected_model, workspace=new_ws,
    )
    # Clear chat — context from old workspace doesn't apply
    sess["chat_history"]             = []
    st.session_state.search_results  = []
    st.session_state.query_cache     = []
    st.session_state.results_page    = 0
    st.session_state.chroma_synced   = False
    st.session_state.qa_scope_signature = None
    st.session_state.bound_workspace = new_ws
    st.session_state.library_preview_doc = None
    logger.info(f"UI switched to workspace '{new_ws}'")

def _delete_document(doc_name: str) -> int:
    vdb = st.session_state.pipeline.vector_db
    ids = vdb.get_source_file_ids(doc_name)
    if ids:
        vdb.delete_documents(ids)
    sm.remove_doc_from_workspace(sess, _active_ws(), doc_name)
    st.session_state.pdf_b64.pop(doc_name, None)
    if st.session_state.get("library_preview_doc") == doc_name:
        st.session_state.library_preview_doc = None
    st.session_state.query_cache = []
    st.session_state.search_results = []
    st.session_state.search_engine.qa_engine.clear_memory()
    st.session_state.qa_scope_signature = None
    return len(ids)

def _sync_docs_from_chroma():
    """Synchronize documents only for workspaces recorded in this session."""
    try:
        vdb = st.session_state.pipeline.vector_db
        for ws_name in sm.list_workspace_names(sess):
            docs_in_chroma = vdb.get_workspace_docs(ws_name)
            existing = {doc["name"] for doc in sm.get_workspace_docs(sess, ws_name)}
            for source_name in docs_in_chroma:
                if source_name not in existing:
                    sm.add_doc_to_workspace(sess, ws_name, {
                        "name": source_name, "pages": 0, "chunks": 0, "summary": "",
                    })
    except Exception as exc:
        logger.warning("ChromaDB sync skipped: %s", exc)

if not st.session_state.chroma_synced:
    _sync_docs_from_chroma()
    st.session_state.chroma_synced = True


# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown(
        '<div class="brand-lockup">'
        '<div class="brand-mark">S</div>'
        '<div><div class="brand">SmartDoc AI</div>'
        '<div class="brand-tag">Document intelligence</div></div>'
        '</div>',
        unsafe_allow_html=True,
    )


    st.markdown('<hr class="hr">', unsafe_allow_html=True)

    # ── Workspace Panel ────────────────────────────────────────────────────────
    with st.expander("Workspaces", expanded=True):
        active_ws   = _active_ws()
        ws_names    = sm.list_workspace_names(sess)

        # Workspace cards
        for ws in ws_names:
            ws_docs  = sm.get_workspace_docs(sess, ws)
            is_active = ws == active_ws
            card_cls  = "ws-card active" if is_active else "ws-card"
            st.markdown(
                f'<div class="{card_cls}">'
                f'<div class="ws-name">'
                f'{"🟢 " if is_active else "⚪ "}{html_lib.escape(str(ws))}</div>'
                f'<div class="ws-meta">{len(ws_docs)} doc(s)</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            if not is_active:
                col_sw, col_del = st.columns([3, 1])
                with col_sw:
                    if st.button(
                        f"Switch → {ws[:18]}", key=f"sw_{ws}",
                        use_container_width=True,
                    ):
                        _switch_workspace(ws)
                        st.rerun()
                with col_del:
                    if st.button("🗑", key=f"del_ws_{ws}",
                                 help=f"Delete workspace '{ws}' and all its chunks"):
                        try:
                            st.session_state.pipeline.vector_db \
                                .delete_workspace(ws)
                            del sess["workspaces"][ws]
                            st.success(f"Workspace '{ws}' deleted")
                            st.rerun()
                        except Exception as e:
                            st.error(str(e))

        st.markdown('<div style="height:6px"></div>', unsafe_allow_html=True)

        # Create new workspace
        new_ws_name = st.text_input(
            "New workspace name",
            placeholder="e.g. AI Research, Harry Potter…",
            key="new_ws_input",
            label_visibility="collapsed",
        )
        if st.button("➕ Create Workspace", use_container_width=True,
                     key="create_ws_btn"):
            name = new_ws_name.strip()
            if not name:
                st.warning("Enter a workspace name.")
            elif name in ws_names:
                st.warning(f"'{name}' already exists.")
            else:
                sm.create_workspace(sess, name)
                st.success(f"Created '{name}'! Switch to start uploading.")
                st.rerun()

    # ── LLM Selector ──────────────────────────────────────────────────────────
    with st.expander("AI model", expanded=False):
        model_labels  = list(AVAILABLE_MODELS.keys())
        current_label = _model_label(st.session_state.active_model)
        default_idx   = (model_labels.index(current_label)
                         if current_label in model_labels else 0)
        selected_label = st.selectbox(
            "Model", model_labels, index=default_idx,
            key="model_selector", label_visibility="collapsed",
            help="Switch between the configured NVIDIA NIM chat models",
        )
        selected_model = AVAILABLE_MODELS[selected_label]
        if selected_model != st.session_state.active_model:
            st.session_state.search_engine.switch_model(selected_model)
            st.session_state.active_model = selected_model
            st.session_state.api_connection_status = None
            st.success(f"Switched to {selected_label.split('(')[0].strip()}")
            st.rerun()
        if "Nemotron" in selected_label:
            st.info("🎯 NVIDIA Nemotron model selected.")
        else:
            st.info(f"⚡ Selected model: `{selected_model}`")

    # ── Indexed docs in active workspace ──────────────────────────────────────
    docs = _ws_docs()
    with st.expander(
        f"📄 Docs in '{active_ws}' ({len(docs)})", expanded=False
    ):
        if docs:
            for doc in docs:
                col_info, col_del = st.columns([5, 1])
                with col_info:
                    summary = doc.get("summary", "")
                    st.markdown(
                        f'<div class="doc-card">'
                        f'<div class="doc-name">📄 {html_lib.escape(str(doc["name"]))}</div>'
                        f'<div class="doc-meta">'
                        f'{doc.get("pages",0)} pages · '
                        f'{doc.get("chunks",0)} chunks</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                    if summary:
                        st.markdown(
                            f'<div style="font-size:11px;color:var(--tm);'
                            f'padding:.2rem .5rem .3rem;line-height:1.5;">'
                            f'💡 {html_lib.escape(str(summary[:180]))}'
                            f'{"…" if len(summary)>180 else ""}</div>',
                            unsafe_allow_html=True,
                        )
                with col_del:
                    if st.button("🗑", key=f"del_{active_ws}_{doc['name']}",
                                 help=f"Remove {doc['name']}"):
                        try:
                            n = _delete_document(doc["name"])
                            st.success(f"Removed {n} chunks")
                            st.rerun()
                        except Exception as e:
                            st.error(str(e))
        else:
            st.caption("_No documents in this workspace yet_")

    # ── Processing Settings ────────────────────────────────────────────────────
    with st.expander("Processing settings"):
        clean_text       = st.checkbox("Clean extracted text", True)
        replace_existing = st.checkbox("Replace if already indexed", False)
        gen_summary      = st.checkbox("Auto-generate AI summary", True)
        chunk_method     = st.selectbox("Chunking strategy", ["tokens","sentences"])
        chunk_size       = st.slider("Chunk size (tokens)", 200, 2000,
                                     sess["preferences"].get("chunk_size", 500), 100)
        overlap          = st.slider("Chunk overlap", 0, 400,
                                     sess["preferences"].get("overlap", 100), 50)
        top_k            = st.slider("Top-K results", 1, 15, 12)
        threshold        = st.slider("Min similarity", 0.0, 1.0, 0.25, 0.05)
        sess["preferences"].update({"chunk_size": chunk_size, "overlap": overlap})

    # ── Session Management ─────────────────────────────────────────────────────
    with st.expander("Session management"):
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Save", use_container_width=True):
                sm.save_session_state(sess)
                st.success("Saved!")
        with c2:
            if st.button("Clear", use_container_width=True):
                st.session_state.session         = sm.create_session()
                st.session_state.search_results  = []
                st.session_state.query_cache     = []
                st.session_state.pdf_b64         = {}
                st.session_state.chroma_synced   = False
                st.rerun()
        sessions = sm.list_sessions()
        if sessions:
            sid_map = {s["session_id"][:8]: s["session_id"] for s in sessions}
            chosen  = st.selectbox("Restore session",
                                   ["—"] + list(sid_map.keys()))
            if chosen != "—" and st.button("↩ Load"):
                loaded = sm.load_session_state(sid_map[chosen])
                if loaded:
                    st.session_state.session       = loaded
                    st.session_state.chroma_synced = False
                    # Reinitialize pipeline and search_engine for restored session
                    active_ws = sm.get_active_workspace(loaded)
                    selected_model = st.session_state.get("active_model", PRIMARY_MODEL)
                    st.session_state.pipeline = DocumentIngestion(workspace=active_ws)
                    st.session_state.search_engine = SearchEngine(
                        model=selected_model, workspace=active_ws,
                    )
                    st.session_state.query_cache = []
                    st.session_state.search_results = []
                    st.session_state.results_page = 0
                    st.session_state.pdf_b64 = {}
                    st.session_state.qa_scope_signature = None
                    st.session_state.bound_session_id = loaded.get("session_id")
                    st.session_state.bound_workspace = active_ws
                    st.session_state.chroma_synced = False
                    st.success("Restored!")
                    st.rerun()
        stats = sm.get_statistics(sess)
        st.markdown(f"""
<div style="font-size:12px;color:var(--tm);line-height:2;">
  Queries: <b>{stats['query_count']}</b> &nbsp;|&nbsp;
  Workspaces: <b>{stats['workspace_count']}</b><br>
  Docs: <b>{stats['documents']}</b> &nbsp;|&nbsp;
  Avg: <b>{stats['avg_response_s']}s</b>
</div>""", unsafe_allow_html=True)

    # ── AI model and system status ─────────────────────────────────────────────
    with st.expander("AI system status", expanded=False):
        current_chat_model = getattr(
            st.session_state.search_engine, "active_model", st.session_state.active_model
        )
        try:
            vector_stats = st.session_state.pipeline.vector_db.get_collection_stats()
            vector_count = int(vector_stats.get("count", 0))
            vector_status = "Connected"
        except Exception as vector_error:
            vector_count = 0
            vector_status = f"Unavailable · {str(vector_error)[:90]}"
        st.markdown(
            f'<div class="model-info-line"><b>Chat model</b><br>{html_lib.escape(str(current_chat_model))}'
            f'<br><b>Embedding model</b><br>{html_lib.escape(str(EMBEDDING_MODEL))}'
            f'<br><b>Embedding dimensions</b><br>{int(EMBEDDING_DIMENSION)}'
            f'<br><b>Vector store</b><br>{html_lib.escape(vector_status)}'
            f'<br><b>Workspace vectors</b><br>{vector_count}</div>',
            unsafe_allow_html=True,
        )
        api_status = st.session_state.get("api_connection_status")
        if api_status is None:
            st.markdown('<span class="system-status-pill unknown">API connection not tested</span>', unsafe_allow_html=True)
        else:
            status_class = "ok" if api_status.get("ok") else "unknown"
            status_text = "Chat + embedding APIs connected" if api_status.get("ok") else "API check failed"
            st.markdown(
                f'<span class="system-status-pill {status_class}">{status_text}</span>',
                unsafe_allow_html=True,
            )
            st.caption(str(api_status.get("message", "")))
        if st.button("Test NVIDIA connections", key="test_current_nvidia", use_container_width=True):
            with st.spinner("Testing configured NVIDIA models…"):
                api_ok, api_message = _check_current_nvidia_api_health(current_chat_model)
            st.session_state.api_connection_status = {
                "ok": api_ok, "message": api_message,
                "checked_at": datetime.now().isoformat(),
            }
            if api_ok:
                st.success(api_message)
            else:
                st.error(api_message)

    with st.expander("System health", expanded=False):
        if st.button("Run local checks", use_container_width=True):
            cached_health.clear()
            st.session_state.health_result = cached_health()
        h = st.session_state.get("health_result")
        if h:
            for k, v in h.items():
                if k == "overall":
                    continue
                label = {"api_key": "API credentials", "database": "Database", "disk": "Disk space"}.get(k, k)
                st.markdown(f"{'✅' if v['ok'] else '❌'} **{label}:** {v['message']}")

    with st.expander("Workspace diagnostics"):
        st.caption(f"What's actually in **{active_ws}** (from ChromaDB)")
        if st.button("Refresh", key="diag_refresh", use_container_width=True):
            st.session_state.diag_stats = None
        if "diag_stats" not in st.session_state or st.session_state.diag_stats is None:
            try:
                st.session_state.diag_stats = (
                    st.session_state.pipeline.vector_db.get_workspace_doc_stats()
                )
            except Exception as e:
                st.session_state.diag_stats = []
                st.error(f"Diagnostics failed: {e}")
        diag = st.session_state.diag_stats or []
        if diag:
            total_chunks = sum(d["chunks"] for d in diag)
            st.markdown(
                f"**{len(diag)} document(s) · {total_chunks} total chunks**"
            )
            for d in diag:
                bar_pct = int(d["chunks"] / max(total_chunks, 1) * 100)
                st.markdown(f"""
<div class="src-wrap">
  <div class="src-lbl">📄 {html_lib.escape(str(d['name']))}</div>
  <div class="src-track">
    <div class="src-fill" style="width:{bar_pct}%;"></div>
  </div>
  <div class="src-pct">
    {d['chunks']} chunks · {d['pages']} pages
  </div>
</div>""", unsafe_allow_html=True)
        else:
            st.caption("No documents indexed in this workspace yet.")

    with st.expander("ℹ️ About"):
        st.markdown(f"""
**Stack:** LangChain · NVIDIA NIM · ChromaDB · Streamlit

**Active workspace:** `{active_ws}`
**Active model:** `{st.session_state.active_model}`

**Workspace separation:**
Each workspace maps to a separate ChromaDB collection. This separates topics
within this local setup; it is not authentication or multi-user access control.
""")


# ═══════════════════════════════════════════════════════════════════════════════
# STATS STRIP
# ═══════════════════════════════════════════════════════════════════════════════
docs     = _ws_docs()
db_count = _db_count()
times    = sess.get("response_times", [])
avg_rt   = f"{sum(times)/len(times):.1f}s" if times else "—"
active_ws_html = html_lib.escape(str(active_ws))

st.markdown(f"""
<div class="app-hero">
  <div>
    <div class="hero-eyebrow">YOUR AI DOCUMENT WORKSPACE</div>
    <div class="hero-title">Turn documents into <span>answers.</span></div>
    <div class="hero-subtitle">Upload your PDFs, build a searchable knowledge base, and get answers grounded in your sources.</div>
  </div>
  <div class="hero-meta">
    <div class="hero-status"><span class="hero-dot"></span> Workspace active</div>
    <div class="hero-workspace">{active_ws_html}</div>
    <div class="hero-workspace-label">Current workspace</div>
  </div>
</div>
""", unsafe_allow_html=True)

mc1, mc2, mc3, mc4, mc5 = st.columns(5)
mc1.metric("ACTIVE WORKSPACE", active_ws[:12] + ("…" if len(active_ws)>12 else ""))
mc2.metric("DOCUMENTS", len(docs))
mc3.metric("INDEXED CHUNKS", db_count)
mc4.metric("QUESTIONS ASKED", sess.get("query_count", 0))
mc5.metric("AVG. RESPONSE", avg_rt)
st.markdown('<hr class="hr">', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN TABS
# ═══════════════════════════════════════════════════════════════════════════════
tab_library, tab_upload, tab_ask, tab_history, tab_export = st.tabs(
    ["Library", "Upload PDFs", "Ask AI", "History", "Export"]
)


# ─────────────────────────────────────────────────────────────────────────────
# TAB 1 — DOCUMENT LIBRARY
# ─────────────────────────────────────────────────────────────────────────────
with tab_library:
    st.markdown("## Document library")
    st.caption(f"Browse, preview, and manage the PDFs indexed in **{active_ws}**.")

    library_query = st.text_input(
        "Search documents", placeholder="Search by PDF filename…",
        key="library_search", label_visibility="collapsed",
    )
    sort_choice = st.selectbox(
        "Sort documents", ["Recently indexed", "Name (A–Z)", "Most chunks"],
        key="library_sort", label_visibility="collapsed",
    )

    library_docs = list(docs)
    if library_query.strip():
        needle = library_query.strip().casefold()
        library_docs = [d for d in library_docs if needle in str(d.get("name", "")).casefold()]
    if sort_choice == "Name (A–Z)":
        library_docs.sort(key=lambda d: str(d.get("name", "")).casefold())
    elif sort_choice == "Most chunks":
        library_docs.sort(key=lambda d: int(d.get("chunks", 0) or 0), reverse=True)
    else:
        library_docs.sort(key=lambda d: str(d.get("indexed_at", "")), reverse=True)

    lib_m1, lib_m2, lib_m3 = st.columns(3)
    lib_m1.metric("Documents in workspace", len(docs))
    lib_m2.metric("Indexed chunks", db_count)
    lib_m3.metric("Search results", len(library_docs))

    if not docs:
        st.info("Your library is empty. Upload PDFs to build this workspace's knowledge base.")
    elif not library_docs:
        st.warning("No documents match that filename. Try a different search.")
    else:
        library_columns = st.columns(2)
        for index, document in enumerate(library_docs):
            name = str(document.get("name", "Untitled PDF"))
            safe_key = hashlib.sha1(f"{active_ws}:{name}".encode("utf-8")).hexdigest()[:12]
            summary = str(document.get("summary", "") or "")
            indexed_at = document.get("indexed_at")
            indexed_label = "Indexed date unavailable"
            if indexed_at:
                try:
                    indexed_label = datetime.fromisoformat(str(indexed_at)).strftime("%d %b %Y · %H:%M")
                except (TypeError, ValueError):
                    indexed_label = str(indexed_at)
            with library_columns[index % 2]:
                st.markdown(
                    f'<div class="library-card">'
                    f'<div class="library-card-title">📄 {html_lib.escape(name)}</div>'
                    f'<div class="library-card-meta">{int(document.get("pages", 0) or 0)} pages '
                    f'&nbsp;·&nbsp; {int(document.get("chunks", 0) or 0)} chunks</div>'
                    f'<div class="library-card-meta">{html_lib.escape(indexed_label)}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                if summary:
                    with st.expander(f"View AI summary · {name}", expanded=False):
                        st.markdown(summary, unsafe_allow_html=False)
                action_preview, action_delete = st.columns(2)
                with action_preview:
                    has_pdf = name in st.session_state.get("pdf_b64", {})
                    if st.button(
                        "Preview PDF", key=f"library_preview_{safe_key}",
                        disabled=not has_pdf, use_container_width=True,
                        help="Preview is available for PDFs uploaded in this browser session.",
                    ):
                        st.session_state.library_preview_doc = name
                        st.rerun()
                with action_delete:
                    if st.button("Remove", key=f"library_delete_{safe_key}", use_container_width=True):
                        try:
                            removed_chunks = _delete_document(name)
                            st.success(f"Removed {name} and {removed_chunks} indexed chunks.")
                            st.session_state.library_preview_doc = None
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Could not remove document: {exc}")

    preview_name = st.session_state.get("library_preview_doc")
    if preview_name:
        st.markdown("### PDF preview")
        preview_data = st.session_state.get("pdf_b64", {}).get(preview_name)
        if preview_data:
            st.caption(f"Previewing **{preview_name}**. Use the built-in PDF controls to navigate pages.")
            components.html(
                f'<iframe src="data:application/pdf;base64,{preview_data}" '
                'width="100%" height="650px" '
                'style="border:1px solid #344762;border-radius:14px;background:#121b2b;"></iframe>',
                height=660,
                scrolling=False,
            )
            if st.button("Close preview", key="close_library_preview"):
                st.session_state.library_preview_doc = None
                st.rerun()
        else:
            st.info("This PDF is indexed, but its original file is not cached in this browser session. Upload it again to preview it here.")
            if st.button("Dismiss preview", key="dismiss_library_preview"):
                st.session_state.library_preview_doc = None
                st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# TAB 2 — UPLOAD DOCUMENTS
# ─────────────────────────────────────────────────────────────────────────────
with tab_upload:
    st.markdown(f"## Upload PDFs to {active_ws}")
    st.caption(
        "Choose one or more PDF files. Each document is validated, processed, embedded, "
        "and indexed only in the active workspace."
    )

    # Keep the completed indexing report across Streamlit reruns. The uploader key
    # changes after a successful batch, which clears uploaded_files on rerun; without
    # session-state storage the previous run's metrics and file details disappear.
    last_report = st.session_state.get("last_ingestion_report")
    if isinstance(last_report, dict) and last_report.get("workspace") == active_ws:
        report_summary = last_report.get("summary", {}) or {}
        report_results = report_summary.get("results", []) or []
        st.markdown("### Latest indexing result")
        completed_at = str(last_report.get("completed_at", ""))
        if completed_at:
            st.caption(f"Workspace: **{active_ws}** · Completed: {completed_at}")
        metric_cols = st.columns(4)
        metric_values = [
            (f"{report_summary.get('successful', 0)}/{len(report_results)}", "Files Indexed"),
            (report_summary.get("total_chunks", 0), "Total Chunks"),
            (report_summary.get("chunks_per_sec", "—"), "Chunks / Sec"),
            (f"{last_report.get('elapsed', '—')}s", "Total Time"),
        ]
        for metric_col, (metric_value, metric_label) in zip(metric_cols, metric_values):
            metric_col.markdown(
                f'<div class="perf-metric">'
                f'<div class="perf-val">{html_lib.escape(str(metric_value))}</div>'
                f'<div class="perf-lbl">{html_lib.escape(str(metric_label))}</div>'
                f'</div>', unsafe_allow_html=True,
            )
        if report_results:
            import pandas as pd
            report_rows = []
            for item in report_results:
                if item.get("success"):
                    status = "Already indexed" if item.get("already_indexed") else "Indexed"
                else:
                    status = "Failed"
                report_rows.append({
                    "File": item.get("file_name", "Unknown"),
                    "Status": status,
                    "Pages": item.get("pages", 0),
                    "Chunks": item.get("chunks", item.get("existing_chunks", 0)),
                    "Chunks / Sec": item.get("chunks_per_sec", "—"),
                    "Details": item.get("error", ""),
                })
            st.dataframe(
                pd.DataFrame(report_rows), use_container_width=True, hide_index=True,
            )
            for item in report_results:
                if item.get("success") and item.get("summary"):
                    with st.expander(f"AI Summary: {item.get('file_name', 'Document')}"):
                        st.write(item["summary"])
        keep_col, clear_col = st.columns([5, 1])
        with keep_col:
            st.caption("This report remains visible after indexing completes and the upload widget resets.")
        with clear_col:
            if st.button("Dismiss", key="dismiss_last_ingestion_report"):
                st.session_state.last_ingestion_report = None
                st.rerun()
        st.divider()

    if "upload_widget_version" not in st.session_state:
        st.session_state.upload_widget_version = 0
    uploader_key = f"main_document_uploader_{st.session_state.upload_widget_version}"
    uploaded_files = st.file_uploader(
        "Drop PDF files here or browse", type=["pdf"],
        accept_multiple_files=True, key=uploader_key,
        help="You can select multiple PDFs at once. File size and type are validated before indexing.",
    )
    if uploaded_files:
        for uploaded in uploaded_files:
            if uploaded.name not in st.session_state.pdf_b64:
                try:
                    st.session_state.pdf_b64[uploaded.name] = _encode_pdf(uploaded)
                except Exception as cache_error:
                    logger.warning("Could not cache preview for %s: %s", uploaded.name, cache_error)

    if uploaded_files:
        valid, invalid = [], []
        for f in uploaded_files:
            try:
                validate_uploaded_file(f)
                valid.append(f)
            except Exception as ve:
                invalid.append((f.name, str(ve)))

        for name, msg in invalid:
            st.error(f"❌ **{name}**: {msg}")

        if valid:
            import pandas as pd
            st.markdown("### Upload queue")
            queue_status = {str(f.name): "Queued" for f in valid}
            queue_placeholder = st.empty()
            queue_placeholder.markdown(_render_upload_queue(valid, queue_status), unsafe_allow_html=True)
            st.dataframe(
                pd.DataFrame([{
                    "File": f.name,
                    "Size (MB)": f"{f.size/1024/1024:.2f}",
                    "Workspace": active_ws,
                    "Status": "✅ Ready",
                } for f in valid]),
                use_container_width=True, hide_index=True,
            )

        if valid and st.button("⚡  Index Documents", type="primary"):
            # Verify the models currently configured in config.py rather than retired endpoint IDs.
            with st.spinner("Verifying NVIDIA chat and embedding endpoints…"):
                api_ok, api_msg = _check_current_nvidia_api_health(getattr(st.session_state.search_engine, "active_model", st.session_state.active_model))
                st.session_state.api_connection_status = {
                    "ok": api_ok, "message": api_msg,
                    "checked_at": datetime.now().isoformat(),
                }
                if not api_ok:
                    st.error(f"NVIDIA API check failed: {api_msg}")
                    st.stop()

            prog  = st.progress(0, text="Starting document processing…")
            stage = st.empty()
            stage.caption("The queue will update as each PDF finishes processing.")

            def prog_cb(done, tot, fname):
                frac = done / max(tot, 1)
                queue_status[str(fname)] = "Processed"
                prog.progress(frac, text=f"Processed {done} of {tot} PDF(s)")
                queue_placeholder.markdown(
                    _render_upload_queue(valid, queue_status), unsafe_allow_html=True
                )
                stage.caption(f"Completed {done}/{tot} files · final indexing results will follow")

            try:
                # The batch processor reads each uploaded stream directly. Avoid
                # creating duplicate disk copies from client-supplied filenames.
                t_start = time.time()
                summary_dict = st.session_state.batch_processor.process_files(
                    valid,
                    workspace=active_ws,
                    clean_text=clean_text,
                    chunk_strategy=chunk_method,
                    chunk_size=chunk_size,
                    chunk_overlap=overlap,
                    replace_existing=replace_existing,
                    generate_summary=gen_summary,
                    progress_callback=prog_cb,
                )
                elapsed = round(time.time() - t_start, 2)
                st.session_state.query_cache = []
                st.session_state.search_results = []
                st.session_state.search_engine.qa_engine.clear_memory()
                st.session_state.qa_scope_signature = None
                prog.progress(1.0, text="Processing finished")
                result_by_name = {str(r.get("file_name", "")): r for r in summary_dict.get("results", [])}
                for uploaded in valid:
                    outcome = result_by_name.get(str(uploaded.name), {})
                    if not outcome.get("success"):
                        queue_status[str(uploaded.name)] = "Failed"
                    elif outcome.get("already_indexed"):
                        queue_status[str(uploaded.name)] = "Already indexed"
                    else:
                        queue_status[str(uploaded.name)] = "Indexed"
                queue_placeholder.markdown(
                    _render_upload_queue(valid, queue_status), unsafe_allow_html=True
                )
                stage.empty()

                # Perf metrics
                pm1, pm2, pm3, pm4 = st.columns(4)
                for col, val, lbl in [
                    (pm1, f"{summary_dict['successful']}/{len(valid)}", "Files Indexed"),
                    (pm2, summary_dict["total_chunks"],                  "Total Chunks"),
                    (pm3, summary_dict.get("chunks_per_sec","—"),        "Chunks / Sec"),
                    (pm4, f"{elapsed}s",                                 "Total Time"),
                ]:
                    col.markdown(
                        f'<div class="perf-metric">'
                        f'<div class="perf-val">{html_lib.escape(str(val))}</div>'
                        f'<div class="perf-lbl">{html_lib.escape(str(lbl))}</div>'
                        f'</div>', unsafe_allow_html=True,
                    )

                # Per-file results
                for r in summary_dict["results"]:
                    if r.get("success"):
                        if r.get("already_indexed"):
                            st.info(
                                f"⏭ **{r['file_name']}** already indexed in "
                                f"**{active_ws}** ({r.get('existing_chunks',0)} chunks). "
                                "Enable **Replace if already indexed** to re-process."
                            )
                            existing_names = [d["name"] for d in _ws_docs()]
                            if r["file_name"] not in existing_names:
                                sm.add_doc_to_workspace(sess, active_ws, {
                                    "name":    r["file_name"],
                                    "pages":   0,
                                    "chunks":  r.get("existing_chunks", 0),
                                    "summary": "",
                                })
                        else:
                            sm.add_doc_to_workspace(sess, active_ws, {
                                "name":    r["file_name"],
                                "pages":   r.get("pages", 0),
                                "chunks":  r.get("chunks", 0),
                                "summary": r.get("summary", ""),
                            })
                            st.success(
                                f"✅ **{r['file_name']}** · "
                                f"{r.get('pages',0)} pages · "
                                f"{r.get('chunks',0)} chunks · "
                                f"{r.get('chunks_per_sec','—')} chunks/s · "
                                f"workspace: **{active_ws}**"
                            )
                            if r.get("summary"):
                                with st.expander(
                                    f"💡 AI Summary: {r['file_name']}"
                                ):
                                    st.write(r["summary"])
                    else:
                        st.error(f"❌ {r['file_name']}: {r.get('error','unknown')}")

                # Persist the compact report in Streamlit session state before
                # rerunning and clearing the uploader. It is UI state only; no
                # vector-store or indexed-document data is modified here.
                st.session_state.last_ingestion_report = {
                    "workspace": active_ws,
                    "summary": {
                        "successful": summary_dict.get("successful", 0),
                        "failed": summary_dict.get("failed", 0),
                        "total_chunks": summary_dict.get("total_chunks", 0),
                        "chunks_per_sec": summary_dict.get("chunks_per_sec", "—"),
                        "results": [
                            {
                                "file_name": r.get("file_name", "Unknown"),
                                "success": bool(r.get("success")),
                                "already_indexed": bool(r.get("already_indexed")),
                                "pages": r.get("pages", 0),
                                "chunks": r.get("chunks", 0),
                                "existing_chunks": r.get("existing_chunks", 0),
                                "chunks_per_sec": r.get("chunks_per_sec", "—"),
                                "summary": r.get("summary", ""),
                                "error": r.get("error", ""),
                            }
                            for r in summary_dict.get("results", [])
                        ],
                    },
                    "elapsed": elapsed,
                    "completed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                }
                sm.save_session_state(sess)
                st.session_state.upload_widget_version += 1
                st.session_state.library_preview_doc = None
                st.info("Documents are now available in your Library and Ask AI workspace.")
                st.rerun()

            except Exception as e:
                prog.empty(); stage.empty()
                logger.error(f"Indexing error: {e}")
                st.error(f"❌ {str(e)[:200]}")
    else:
        st.markdown(f"""
<div class="card">
  <h4 style="margin:0 0 .5rem;font-size:15px;">📥 Ready to build your knowledge base?</h4>
  <p style="font-size:13px;color:var(--t2);margin:.5rem 0;">
      Select PDF files above to add them to <b>{html_lib.escape(str(active_ws))}</b>.
      They will be extracted, split into searchable chunks, embedded, and stored in this workspace.
  </p>
  <hr style="border:none;border-top:1px solid var(--bord);margin:.75rem 0;">
  <p style="font-size:12px;color:var(--t2);margin:0;">
      Tip: Use separate workspaces for unrelated projects to keep retrieval results focused.
  </p>
</div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# TAB 2 — ASK QUESTIONS
# ─────────────────────────────────────────────────────────────────────────────
with tab_ask:
    st.markdown(f"## Ask your documents")
    st.caption(f"Search and explore the knowledge in **{active_ws}**.")

    chroma_count = _db_count()
    if not docs and chroma_count == 0:
        st.info(
            f"📤 No documents in **{active_ws}** yet. "
            "Add PDFs in the Upload PDFs tab, or switch workspaces."
        )
    else:
        chat      = sess.get("chat_history", [])
        bookmarks = sess.get("bookmarks", [])

        if not chat:
            st.markdown("### Start with a question")
            st.markdown('<div class="quick-prompt-caption">Try one of these prompts to explore your documents.</div>', unsafe_allow_html=True)
            prompt_columns = st.columns(2)
            suggested_prompts = [
                ("Summarize the document", "Summarize the main points of the documents in this workspace."),
                ("Find key findings", "What are the most important findings and conclusions?"),
                ("Extract important numbers", "List the important statistics, dates, and numerical facts."),
                ("Compare information", "Identify similarities and differences across the documents."),
            ]
            for prompt_index, (prompt_label, prompt_text) in enumerate(suggested_prompts):
                with prompt_columns[prompt_index % 2]:
                    if st.button(prompt_label, key=f"suggested_prompt_{prompt_index}", use_container_width=True):
                        st.session_state["q_input"] = prompt_text
                        st.rerun()

        # ── Chat history ───────────────────────────────────────────────────────
        for i, msg in enumerate(chat):
            is_bm = i in bookmarks
            ts    = _ts(msg)
            if msg["role"] == "user":
                bm_col, _ = st.columns([1, 14])
                with bm_col:
                    if st.button("⭐" if is_bm else "☆", key=f"bm{i}"):
                        if is_bm: sm.remove_bookmark(sess, i)
                        else:     sm.add_bookmark(sess, i)
                        st.rerun()
                st.markdown(
                    f'<div class="msg-meta">You · {html_lib.escape(str(ts))}</div>'
                    f'<div class="user-msg">{html_lib.escape(str(msg.get("content", ""))).replace(chr(10), "<br>")}</div>',
                    unsafe_allow_html=True,
                )
            else:
                model_used  = msg.get("model_used", "")
                fallback    = msg.get("fallback_used", False)
                fallback_t  = msg.get("fallback_tier", 1)
                msg_ws      = html_lib.escape(str(msg.get("workspace", active_ws)))
                model_short = html_lib.escape(str(model_used).split("/")[-1]) if model_used else ""

                if fallback and fallback_t == 2:
                    fb_html = (
                        f'<span class="fallback-badge">'
                        f'⚡ auto-switched → {model_short}</span>'
                    )
                elif fallback and fallback_t == 3:
                    fb_html = (
                        '<span class="fallback-badge">'
                        '⚠️ both models failed</span>'
                    )
                else:
                    fb_html = ""

                st.markdown(
                    f'<div class="msg-meta">'
                    f'SmartDoc AI · {html_lib.escape(str(ts))} '
                    f'<span class="model-badge">{model_short}</span>'
                    f'<span class="ws-badge">🗂 {msg_ws}</span>'
                    f'{fb_html}</div>',
                    unsafe_allow_html=True,
                )
                answer_text = str(msg.get("content", ""))
                with st.container(border=True):
                    st.markdown(answer_text, unsafe_allow_html=False)
                if msg.get("source_coverage_passed") is False:
                    missing_sources = msg.get("missing_sources", []) or []
                    missing_label = ", ".join(str(item) for item in missing_sources) or "one or more requested documents"
                    st.warning(
                        "Multi-document coverage is incomplete. Verified evidence or citations "
                        f"are missing for: {missing_label}. Treat this answer as partial."
                    )

                if msg.get("citation_repair_attempted"):
                    if msg.get("citation_repair_applied"):
                        st.caption(
                            "Citation repair was applied before evidence verification. "
                            "Any remaining unsupported claims are still shown below."
                        )
                    elif msg.get("citation_repair_error"):
                        st.caption(
                            "Citation repair could not complete: "
                            + str(msg.get("citation_repair_error", ""))[:200]
                        )
                    else:
                        st.caption(
                            "Citation repair was attempted, but no safer citation improvement was found."
                        )
                _render_badges(
                    msg.get("citations", []),
                    source_context=msg.get("source_context", []),
                )
                if answer_text.strip():
                    with st.expander(f"Copy answer · response {i + 1}", expanded=False):
                        st.caption("Use the copy icon on the text block to copy the complete answer.")
                        st.code(answer_text, language=None)
                dist = msg.get("source_distribution")
                if dist and len(dist.get("percentages", {})) >= 1:
                    with st.expander("📊 Source Contribution"):
                        _render_bars(dist)
                _render_retrieval_diagnostics(msg, i)

        # ── Paginated chunks ───────────────────────────────────────────────────
        raw = st.session_state.search_results
        if raw:
            page  = st.session_state.results_page
            start = page * RESULTS_PER_PAGE
            shown = raw[start:start + RESULTS_PER_PAGE]
            with st.expander(
                f"🔍 Retrieved Chunks "
                f"({min(start+RESULTS_PER_PAGE,len(raw))}/{len(raw)})"
            ):
                for r in shown:
                    st.markdown(
                        f"**{r.get('source','?')} · p.{r.get('page','?')}** "
                        f"*(score: {r.get('relevance_score',0):.3f})*"
                    )
                    st.caption(r.get("text","")[:300]+"…")
                    st.divider()
            if start + RESULTS_PER_PAGE < len(raw):
                if st.button("Load More ↓"):
                    st.session_state.results_page += 1
                    st.rerun()

        st.markdown('<hr class="hr">', unsafe_allow_html=True)

        # ── Document filter (within this workspace) ────────────────────────────
        if len(docs) > 1:
            with st.expander("🗂 Filter by Document (within workspace)", expanded=False):
                selected_docs = st.multiselect(
                    "Search only in these docs (empty = all docs in workspace)",
                    options=[d["name"] for d in docs],
                    default=[],
                    key="doc_filter",
                    help=(
                        "All docs here are already in the same workspace. "
                        "Use this to further narrow to 1-2 specific documents."
                    ),
                )
                if selected_docs:
                    st.caption(f"🔍 Filtering to: **{', '.join(selected_docs)}**")
                else:
                    st.caption(
                        f"🔍 Searching all **{len(docs)}** docs in **{active_ws}**"
                    )
        else:
            selected_docs = []

        doc_filter = None
        if selected_docs:
            doc_filter = (
                {"source_file": selected_docs[0]}
                if len(selected_docs) == 1
                else {"source_file": {"$in": selected_docs}}
            )

        # Conversation turns retrieved under one document scope must not be
        # reused when the user changes the active document filter.
        scope_signature = json.dumps({
            "workspace": active_ws,
            "documents": sorted(selected_docs),
        }, sort_keys=True)
        if st.session_state.get("qa_scope_signature") != scope_signature:
            if st.session_state.get("qa_scope_signature") is not None:
                st.session_state.search_engine.qa_engine.clear_memory()
            st.session_state.qa_scope_signature = scope_signature

        # ── Input ──────────────────────────────────────────────────────────────
        q_input = st.text_area(
            "question_input",
            placeholder=f"Ask a question about documents in '{active_ws}'…",
            height=85,
            label_visibility="collapsed",
            key="q_input",
        )
        c_send, c_clear = st.columns([3, 1])
        with c_send:
            send = st.button("Send ✈", type="primary", use_container_width=True)
        with c_clear:
            if st.button("Clear 🗑", use_container_width=True):
                sess["chat_history"] = []
                st.session_state.search_results = []
                st.session_state.query_cache = []
                st.session_state.results_page = 0
                st.session_state.last_sent_q = ""
                st.session_state.search_engine.qa_engine.clear_memory()
                st.rerun()

# ── Handle send ────────────────────────────────────────────────────────
        # Guard: prevent double-fire on Streamlit rerun using a robust lock
        if "_send_lock" not in st.session_state:
            st.session_state._send_lock = False

        if send and not st.session_state._send_lock:
            st.session_state._send_lock = True
            try:
                clean_q = validate_query(q_input)
            except Exception as ve:
                st.session_state._send_lock = False
                st.warning(str(ve))
                st.stop()

            # Skip if this exact question was already processed this session
            if clean_q == st.session_state.last_sent_q:
                st.session_state._send_lock = False
                st.stop()
            st.session_state.last_sent_q = clean_q

            # Ensure guard is reset even on early exit
            def reset_guard():
                st.session_state._send_lock = False
                st.session_state.last_sent_q = ""

            # Cache answers only when the preceding conversation context also
            # matches. QA uses recent turns to resolve follow-up questions.
            history_signature = [
                {
                    "role": str(message.get("role", "")),
                    "content": str(message.get("content", "")),
                }
                for message in sess.get("chat_history", [])[-6:]
            ]
            cache_payload = {
                "question": clean_q,
                "workspace": active_ws,
                "model": getattr(
                    st.session_state.search_engine, "preferred_model",
                    getattr(st.session_state.search_engine, "active_model", st.session_state.active_model),
                ),
                "top_k": int(top_k),
                "threshold": float(threshold),
                "documents": sorted(selected_docs),
                "history": history_signature,
                "corpus": st.session_state.pipeline.vector_db.get_workspace_doc_stats(),
            }
            cache_key = hashlib.sha256(
                json.dumps(cache_payload, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
            ).hexdigest()
            cached = next(
                (entry for entry in st.session_state.query_cache
                 if entry.get("cache_key") == cache_key),
                None,
            )

            # Record the user turn for both fresh and cached responses.
            ts_now = datetime.now().isoformat()
            last_msg = sess["chat_history"][-1] if sess["chat_history"] else {}
            if not (last_msg.get("role") == "user" and last_msg.get("content") == clean_q):
                sess["chat_history"].append({
                    "role": "user", "content": clean_q, "timestamp": ts_now,
                    "workspace": active_ws,
                })

            if cached:
                result = cached["result"]
                elapsed = 0.0
                raw_chunks = cached["raw_chunks"]
                st.caption("⚡ Loaded from cache")
            else:
                answer_ph = st.empty()
                parts = []
                t0 = time.time()
                final_result = None
                raw_chunks = []

                try:
                    # One retrieval plus one streaming generation; SearchEngine
                    # finalizes citations from this same response.
                    for partial in st.session_state.search_engine.stream_ask(
                        question=clean_q,
                        top_k=top_k,
                        similarity_threshold=threshold,
                        filters=doc_filter,
                    ):
                        if partial.get("done"):
                            final_result = partial
                            break
                        if partial.get("reset"):
                            parts = []
                            answer_ph.empty()
                            continue
                        token = partial.get("token", "")
                        if token:
                            parts.append(token)
                            answer_ph.markdown(
                                "".join(parts) + "▌",
                                unsafe_allow_html=False,
                            )
                except Exception as e:
                    logger.error("Streaming error: %s", e)
                    reset_guard()
                    st.error(classify_openai_error(e))
                    st.stop()

                if not final_result:
                    reset_guard()
                    st.warning("⚠️ No response received from AI models.")
                    st.stop()

                raw_chunks = final_result.get("retrieved_chunks", [])
                elapsed = round(time.time() - t0, 2)
                # Don't clear answer_ph here — keep streamed text visible until rerun.
                result = {
                    "answer": final_result.get("answer", ""),
                    "citations": final_result.get("citations", []),
                    "quality_check_passed": final_result.get("quality_check_passed", False),
                    "model_used": final_result.get("model_used", st.session_state.active_model),
                    "fallback_used": final_result.get("fallback_used", False),
                    "fallback_tier": final_result.get("fallback_tier", 1),
                    "fallback_note": final_result.get("fallback_note", ""),
                    "workspace": final_result.get("workspace", active_ws),
                    "reasoning_trace": final_result.get("reasoning_trace"),
                    "citation_validation_passed": final_result.get("citation_validation_passed", False),
                    "invalid_citations": final_result.get("invalid_citations", []),
                    "source_coverage_passed": final_result.get("source_coverage_passed", True),
                    "required_sources": final_result.get("required_sources", []),
                    "missing_sources": final_result.get("missing_sources", []),
                    "source_distribution": final_result.get("source_distribution", {}),
                    "retrieval_diagnostics": final_result.get("retrieval_diagnostics", {}),
                    "context_chunks": final_result.get("context_chunks", []),
                    "context_trace_available": final_result.get("context_trace_available", False),
                    "citation_repair_attempted": final_result.get("citation_repair_attempted", False),
                    "citation_repair_applied": final_result.get("citation_repair_applied", False),
                    "citation_repair_error": final_result.get("citation_repair_error", ""),
                }
                st.session_state.query_cache.append({
                    "q": clean_q,
                    "cache_key": cache_key,
                    "result": result,
                    "elapsed": elapsed,
                    "raw_chunks": raw_chunks,
                })
                if len(st.session_state.query_cache) > 10:
                    st.session_state.query_cache.pop(0)

            # Store the answer and retrieval display consistently for both paths.
            sess["chat_history"].append({
                "role": "assistant",
                "content": result["answer"],
                "timestamp": datetime.now().isoformat(),
                "citations": result.get("citations", []),
                "source_context": _build_citation_context(
                    result.get("citations", []), raw_chunks
                ),
                "model_used": result.get("model_used", ""),
                "fallback_used": result.get("fallback_used", False),
                "fallback_tier": result.get("fallback_tier", 1),
                "fallback_note": result.get("fallback_note", ""),
                "workspace": result.get("workspace", active_ws),
                "source_coverage_passed": result.get("source_coverage_passed", True),
                "required_sources": result.get("required_sources", []),
                "missing_sources": result.get("missing_sources", []),
                "source_distribution": result.get("source_distribution", {}),
                "retrieval_diagnostics": result.get("retrieval_diagnostics", {}),
                "retrieved_chunks": raw_chunks,
                "context_chunks": result.get("context_chunks", []),
                "context_trace_available": result.get("context_trace_available", False),
                "citation_repair_attempted": result.get("citation_repair_attempted", False),
                "citation_repair_applied": result.get("citation_repair_applied", False),
                "citation_repair_error": result.get("citation_repair_error", ""),
            })
            sess["query_count"] = int(sess.get("query_count", 0)) + 1
            if not cached:
                sess.setdefault("response_times", []).append(elapsed)
            st.session_state.search_results = raw_chunks
            st.session_state.results_page = 0
            if sm.should_auto_save(sess["query_count"]):
                sm.save_session_state(sess)

            # Reset guard BEFORE rerun so next question can be sent
            reset_guard()
            st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# TAB 3 — HISTORY
# ─────────────────────────────────────────────────────────────────────────────
with tab_history:
    st.markdown("## Conversation history")
    st.caption("Review previous questions, answers, and saved highlights.")
    chat = sess.get("chat_history", [])
    bms  = sess.get("bookmarks", [])

    if not chat:
        st.info("No history yet.")
    else:
        if bms:
            st.markdown("### ⭐ Bookmarked")
            for idx in bms:
                if idx < len(chat):
                    m = chat[idx]
                    r = "**You**" if m["role"]=="user" else "**SmartDoc AI**"
                    st.markdown(f"{r} · _{_ts(m)}_")
                    with st.container(border=True):
                        st.markdown(str(m.get("content", ""))[:4000], unsafe_allow_html=False)
            st.divider()

        st.markdown("### All Questions")
        import pandas as pd
        rows = [
            {
                "#":        i // 2 + 1,
                "Time":     _ts(m),
                "Workspace": m.get("workspace", active_ws) if m["role"]=="assistant" else "",
                "Question": m["content"][:90]+("…" if len(m["content"])>90 else ""),
                "⭐":        "⭐" if i in bms else "",
            }
            for i, m in enumerate(chat) if m["role"] == "user"
        ]
        if rows:
            st.dataframe(
                pd.DataFrame(rows), use_container_width=True, hide_index=True
            )


# ─────────────────────────────────────────────────────────────────────────────
# TAB 4 — EXPORT
# ─────────────────────────────────────────────────────────────────────────────
with tab_export:
    st.markdown("## Export conversation")
    st.caption("Download this session in a format that works for your workflow.")
    if not sess.get("chat_history"):
        st.info("No conversation to export yet.")
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M")
        col_t, col_m, col_j = st.columns(3)
        with col_t:
            st.download_button(
                "📄 Plain Text",
                data=sm.export_as_text(sess).encode(),
                file_name=f"smartdoc_{stamp}.txt", mime="text/plain",
                use_container_width=True,
            )
        with col_m:
            md = sm.export_as_markdown(sess)
            st.download_button(
                "📝 Markdown",
                data=md.encode(),
                file_name=f"smartdoc_{stamp}.md", mime="text/markdown",
                use_container_width=True,
            )
        with col_j:
            st.download_button(
                "💾 Session JSON",
                data=json.dumps(sess, default=str, indent=2).encode(),
                file_name=f"smartdoc_{sess['session_id'][:8]}.json",
                mime="application/json", use_container_width=True,
            )
        with st.expander("Preview (Markdown)"):
            st.markdown(md[:3000]+("…" if len(md)>3000 else ""))