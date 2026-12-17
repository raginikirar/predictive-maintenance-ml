import streamlit as st
import joblib
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# ---------------------------------------------------------
# 1. PAGE CONFIG
# ---------------------------------------------------------
st.set_page_config(
    page_title="SenseMaint AI — Machine Health & Failure Predictor",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ---------------------------------------------------------
# 2. THEME CSS GENERATOR (Dark / Light High-Contrast Modes)
# ---------------------------------------------------------
def get_theme_css(is_light: bool) -> str:
    """Return cohesive CSS for either Dark Mode or high-contrast Light Mode."""
    if is_light:
        t = {
            "app_bg": "#F8FAFC",
            "text_primary": "#0F172A",
            "text_secondary": "#475569",
            "text_muted": "#64748B",
            "card_bg": "#FFFFFF",
            "card_border": "#CBD5E1",
            "card_shadow": "0 4px 16px rgba(15, 23, 42, 0.06)",
            "card_hover_border": "#0284C7",
            "card_hover_shadow": "0 8px 24px rgba(2, 132, 199, 0.12)",
            "hero_bg": "#FFFFFF",
            "hero_border": "#CBD5E1",
            "hero_shadow": "0 6px 20px rgba(15, 23, 42, 0.06)",
            "eyebrow": "#0284C7",
            "pill_bg": "#F1F5F9",
            "pill_border": "#CBD5E1",
            "pill_text": "#0F172A",
            "pill_accent": "#0284C7",
            "status_bg": "#DCFCE7",
            "status_border": "#86EFAC",
            "status_text": "#166534",
            "tab_bar_bg": "#E2E8F0",
            "tab_bar_border": "#CBD5E1",
            "tab_text": "#0F172A",
            "tab_hover_bg": "#FFFFFF",
            "tab_hover_text": "#0F172A",
            "tab_active_bg": "linear-gradient(135deg, #0284c7, #0ea5e9)",
            "tab_active_border": "#0284c7",
            "tab_active_text": "#FFFFFF",
            "tab_active_shadow": "0 4px 12px rgba(2, 132, 199, 0.25)",
            "btn_bg": "#FFFFFF",
            "btn_border": "#CBD5E1",
            "btn_text": "#0F172A",
            "btn_hover_bg": "#EFF6FF",
            "btn_hover_border": "#0284C7",
            "btn_hover_text": "#0369A1",
            "slider_accent": "#0284C7",
            "slider_ring": "#E0F2FE",
            "pred_danger_bg": "#FEF2F2",
            "pred_danger_border": "#FCA5A5",
            "pred_danger_shadow": "0 6px 20px rgba(220, 38, 38, 0.10)",
            "pred_optimal_bg": "#F0FDF4",
            "pred_optimal_border": "#86EFAC",
            "pred_optimal_shadow": "0 6px 20px rgba(22, 163, 74, 0.10)",
            "action_bg": "#F8FAFC",
            "action_danger_bg": "#FEF2F2",
            "action_optimal_bg": "#F0FDF4",
            "input_bg": "#FFFFFF",
            "dropzone_border": "#94A3B8",
            "table_head_bg": "#F1F5F9",
            "table_border": "#CBD5E1",
        }
    else:
        t = {
            "app_bg": (
                "radial-gradient(circle at 12% 8%, rgba(14, 165, 233, 0.11) 0%, transparent 42%), "
                "radial-gradient(circle at 88% 4%, rgba(56, 189, 248, 0.07) 0%, transparent 38%), "
                "radial-gradient(circle at 50% 100%, rgba(15, 23, 42, 0.9) 0%, transparent 60%), #090d16"
            ),
            "text_primary": "#F8FAFC",
            "text_secondary": "#CBD5E1",
            "text_muted": "#94A3B8",
            "card_bg": "rgba(15, 23, 42, 0.65)",
            "card_border": "rgba(148, 163, 184, 0.18)",
            "card_shadow": "0 8px 28px rgba(0, 0, 0, 0.26)",
            "card_hover_border": "rgba(56, 189, 248, 0.36)",
            "card_hover_shadow": "0 10px 32px rgba(14, 165, 233, 0.10)",
            "hero_bg": "linear-gradient(135deg, rgba(15, 23, 42, 0.85) 0%, rgba(17, 24, 39, 0.78) 60%, rgba(14, 165, 233, 0.14) 100%)",
            "hero_border": "rgba(56, 189, 248, 0.24)",
            "hero_shadow": "0 12px 32px rgba(0, 0, 0, 0.35), inset 0 1px 0 rgba(255, 255, 255, 0.06)",
            "eyebrow": "#38BDF8",
            "pill_bg": "rgba(30, 41, 59, 0.75)",
            "pill_border": "rgba(148, 163, 184, 0.2)",
            "pill_text": "#E2E8F0",
            "pill_accent": "#38BDF8",
            "status_bg": "rgba(34, 197, 94, 0.12)",
            "status_border": "rgba(34, 197, 94, 0.4)",
            "status_text": "#4ADE80",
            "tab_bar_bg": "rgba(15, 23, 42, 0.65)",
            "tab_bar_border": "rgba(148, 163, 184, 0.16)",
            "tab_text": "#F8FAFC",
            "tab_hover_bg": "rgba(30, 41, 59, 0.72)",
            "tab_hover_text": "#FFFFFF",
            "tab_active_bg": "linear-gradient(135deg, #0284c7, #0ea5e9)",
            "tab_active_border": "rgba(56, 189, 248, 0.65)",
            "tab_active_text": "#FFFFFF",
            "tab_active_shadow": "0 4px 14px rgba(14, 165, 233, 0.28)",
            "btn_bg": "rgba(30, 41, 59, 0.72)",
            "btn_border": "rgba(148, 163, 184, 0.22)",
            "btn_text": "#E2E8F0",
            "btn_hover_bg": "rgba(14, 165, 233, 0.18)",
            "btn_hover_border": "#38BDF8",
            "btn_hover_text": "#FFFFFF",
            "slider_accent": "#38BDF8",
            "slider_ring": "#E0F2FE",
            "pred_danger_bg": "linear-gradient(135deg, rgba(239, 68, 68, 0.18) 0%, rgba(127, 29, 29, 0.25) 100%)",
            "pred_danger_border": "rgba(239, 68, 68, 0.55)",
            "pred_danger_shadow": "0 0 28px rgba(239, 68, 68, 0.20), inset 0 1px 0 rgba(255, 255, 255, 0.08)",
            "pred_optimal_bg": "linear-gradient(135deg, rgba(34, 197, 94, 0.15) 0%, rgba(20, 83, 45, 0.22) 100%)",
            "pred_optimal_border": "rgba(34, 197, 94, 0.48)",
            "pred_optimal_shadow": "0 0 26px rgba(34, 197, 94, 0.16), inset 0 1px 0 rgba(255, 255, 255, 0.08)",
            "action_bg": "rgba(15, 23, 42, 0.75)",
            "action_danger_bg": "rgba(127, 29, 29, 0.16)",
            "action_optimal_bg": "rgba(20, 83, 45, 0.14)",
            "input_bg": "#0F172A",
            "dropzone_border": "rgba(56, 189, 248, 0.38)",
            "table_head_bg": "rgba(30, 41, 59, 0.75)",
            "table_border": "rgba(148, 163, 184, 0.2)",
        }

    return f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    /* Hide Streamlit default clutter & sidebar completely for full-width view */
    #MainMenu {{visibility: hidden; display: none !important;}}
    [data-testid="stMainMenu"] {{visibility: hidden; display: none !important;}}
    [data-testid="stToolbar"] {{visibility: hidden; display: none !important;}}
    [data-testid="stDecoration"] {{visibility: hidden; display: none !important;}}
    [data-testid="stSidebar"] {{visibility: hidden; display: none !important;}}
    [data-testid="collapsedControl"] {{visibility: hidden; display: none !important;}}
    [data-testid="stSidebarCollapsedControl"] {{visibility: hidden; display: none !important;}}
    footer {{visibility: hidden; display: none !important;}}
    [data-testid="stHeader"] {{
        background: transparent !important;
        height: 0 !important;
        min-height: 0 !important;
    }}

    /* Global Font & Canvas (preserve Material icon fonts) */
    html, body, .stApp, .stMarkdown, p, label, input, select, textarea, button,
    h1, h2, h3, h4, h5, h6, [data-testid="stMetricLabel"], [data-testid="stMetricValue"] {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
    }}
    .stApp {{
        background: {t['app_bg']} !important;
        color: {t['text_primary']} !important;
    }}
    .stMarkdown, .stMarkdown p, .stMarkdown li, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .stMarkdown h4 {{
        color: {t['text_primary']};
    }}
    [data-testid="stCaptionContainer"] p {{
        color: {t['text_secondary']} !important;
    }}

    /* Tightened Layout Margins for Above-the-Fold Fit */
    .block-container {{
        padding-top: 0.65rem !important;
        padding-bottom: 1.5rem !important;
        padding-left: 2rem !important;
        padding-right: 2rem !important;
        max-width: 1440px;
    }}

    /* Theme Toggle Styling */
    [data-testid="stToggle"] label p {{
        font-size: 0.84rem !important;
        font-weight: 600 !important;
        color: {t['text_primary']} !important;
    }}

    /* Pulsing Live Status Dot */
    @keyframes pulse-live {{
        0% {{ transform: scale(0.95); box-shadow: 0 0 0 0 rgba(34, 197, 94, 0.75); }}
        70% {{ transform: scale(1); box-shadow: 0 0 0 8px rgba(34, 197, 94, 0); }}
        100% {{ transform: scale(0.95); box-shadow: 0 0 0 0 rgba(34, 197, 94, 0); }}
    }}

    /* Hero Header */
    .hero-glass {{
        background: {t['hero_bg']};
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid {t['hero_border']};
        border-radius: 16px;
        padding: 1.05rem 1.45rem;
        margin-bottom: 0.85rem;
        box-shadow: {t['hero_shadow']};
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 1rem;
    }}
    .hero-brand-eyebrow {{
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        color: {t['eyebrow']};
        margin-bottom: 0.2rem;
    }}
    .hero-title {{
        font-size: 1.55rem;
        font-weight: 800;
        color: {t['text_primary']};
        margin: 0;
        letter-spacing: -0.025em;
        line-height: 1.2;
    }}
    .hero-subtitle {{
        font-size: 0.9rem;
        color: {t['text_secondary']};
        margin: 0.28rem 0 0 0;
        font-weight: 400;
    }}
    .hero-right {{
        display: flex;
        flex-direction: column;
        align-items: flex-end;
        gap: 0.5rem;
    }}
    .status-pill {{
        display: inline-flex;
        align-items: center;
        gap: 0.48rem;
        background: {t['status_bg']};
        border: 1px solid {t['status_border']};
        color: {t['status_text']};
        border-radius: 999px;
        padding: 0.24rem 0.78rem;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.08em;
    }}
    .pulse-dot {{
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #22c55e;
        display: inline-block;
        animation: pulse-live 2s infinite;
    }}
    .hero-pills {{
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        justify-content: flex-end;
    }}
    .hero-pill {{
        display: inline-flex;
        align-items: center;
        background: {t['pill_bg']};
        color: {t['pill_text']};
        border: 1px solid {t['pill_border']};
        border-radius: 999px;
        padding: 0.22rem 0.7rem;
        font-size: 0.75rem;
        font-weight: 600;
        font-variant-numeric: tabular-nums;
    }}
    .hero-pill span {{
        color: {t['pill_accent']};
        margin-left: 0.28rem;
        font-weight: 700;
    }}

    /* Horizontal Pill Radio Navigation Bar */
    [data-testid="stRadio"] > div[role="radiogroup"],
    div[data-testid="stRadio"] > div[role="radiogroup"] {{
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
        background: {t['tab_bar_bg']};
        border: 1px solid {t['tab_bar_border']};
        border-radius: 12px;
        padding: 5px;
        margin-bottom: 0.75rem;
    }}
    [data-testid="stRadio"] label,
    [data-testid="stRadio"] div[role="radiogroup"] label,
    div[data-testid="stRadio"] label[data-baseweb="radio"] {{
        background: transparent !important;
        border-radius: 8px !important;
        padding: 0.44rem 1.0rem !important;
        margin: 0 !important;
        border: 1px solid transparent !important;
        cursor: pointer;
        transition: all 0.2s ease;
    }}
    [data-testid="stRadio"] div[role="radiogroup"] label > div:first-child,
    div[data-testid="stRadio"] label[data-baseweb="radio"] > div:first-child {{
        display: none !important;
    }}
    [data-testid="stRadio"] label,
    [data-testid="stRadio"] label p,
    [data-testid="stRadio"] div[role="radiogroup"] label *,
    div[data-testid="stRadio"] label[data-baseweb="radio"],
    div[data-testid="stRadio"] label[data-baseweb="radio"] * {{
        color: {t['tab_text']} !important;
        -webkit-text-fill-color: {t['tab_text']} !important;
        opacity: 1 !important;
        font-weight: 700 !important;
        font-size: 0.87rem !important;
    }}
    [data-testid="stRadio"] div[role="radiogroup"] label:hover,
    div[data-testid="stRadio"] label[data-baseweb="radio"]:hover {{
        background: {t['tab_hover_bg']} !important;
    }}
    [data-testid="stRadio"] div[role="radiogroup"] label:hover,
    [data-testid="stRadio"] div[role="radiogroup"] label:hover *,
    div[data-testid="stRadio"] label[data-baseweb="radio"]:hover,
    div[data-testid="stRadio"] label[data-baseweb="radio"]:hover * {{
        color: {t['tab_hover_text']} !important;
        -webkit-text-fill-color: {t['tab_hover_text']} !important;
        opacity: 1 !important;
    }}
    [data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked),
    div[data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) {{
        background: {t['tab_active_bg']} !important;
        border: 1px solid {t['tab_active_border']} !important;
        box-shadow: {t['tab_active_shadow']} !important;
    }}
    [data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) *,
    div[data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked),
    div[data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) * {{
        color: {t['tab_active_text']} !important;
        -webkit-text-fill-color: {t['tab_active_text']} !important;
        opacity: 1 !important;
        background: transparent !important;
    }}
    [data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked),
    div[data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) {{
        background: {t['tab_active_bg']} !important;
    }}

    /* 4-Card KPI Strip (Tab 1) */
    .kpi-grid {{
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.85rem;
        margin-bottom: 0.85rem;
    }}
    @media (max-width: 980px) {{
        .kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    }}
    .kpi-card {{
        background: {t['card_bg']};
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid {t['card_border']};
        border-radius: 14px;
        padding: 0.85rem 1.05rem;
        position: relative;
        overflow: hidden;
        box-shadow: {t['card_shadow']};
        transition: transform 0.2s ease, border-color 0.25s ease, box-shadow 0.25s ease;
    }}
    .kpi-card:hover {{
        transform: translateY(-2px);
    }}
    .kpi-card::before {{
        content: "";
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 3px;
        background: var(--kpi-accent, #38bdf8);
        opacity: 0.95;
    }}
    .kpi-green {{ --kpi-accent: #16a34a; }}
    .kpi-green:hover {{ border-color: rgba(34, 197, 94, 0.55); box-shadow: 0 8px 24px rgba(34, 197, 94, 0.14); }}
    .kpi-amber {{ --kpi-accent: #d97706; }}
    .kpi-amber:hover {{ border-color: rgba(245, 158, 11, 0.55); box-shadow: 0 8px 24px rgba(245, 158, 11, 0.14); }}
    .kpi-red {{ --kpi-accent: #dc2626; }}
    .kpi-red:hover {{ border-color: rgba(239, 68, 68, 0.55); box-shadow: 0 8px 24px rgba(239, 68, 68, 0.16); }}
    .kpi-label {{
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: {t['text_secondary']};
        margin-bottom: 0.3rem;
    }}
    .kpi-value-row {{
        display: flex;
        align-items: baseline;
        justify-content: space-between;
        gap: 0.5rem;
    }}
    .kpi-value {{
        font-size: 1.48rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        font-variant-numeric: tabular-nums;
        line-height: 1.15;
    }}
    .kpi-badge {{
        font-size: 0.68rem;
        font-weight: 700;
        padding: 0.15rem 0.5rem;
        border-radius: 999px;
        letter-spacing: 0.04em;
        white-space: nowrap;
    }}
    .kpi-sub {{
        font-size: 0.74rem;
        color: {t['text_muted']};
        margin-top: 0.28rem;
        font-weight: 500;
    }}

    /* Cards & Bordered Containers */
    [data-testid="stVerticalBlockBorderWrapper"] {{
        background: {t['card_bg']} !important;
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid {t['card_border']} !important;
        border-radius: 14px !important;
        box-shadow: {t['card_shadow']};
        transition: border-color 0.25s ease, box-shadow 0.25s ease;
    }}
    [data-testid="stVerticalBlockBorderWrapper"]:hover {{
        border-color: {t['card_hover_border']} !important;
        box-shadow: {t['card_hover_shadow']};
    }}

    /* Native Metric Cards (Tabs 2, 3, 4) */
    [data-testid="stMetric"] {{
        background: {t['card_bg']};
        border: 1px solid {t['card_border']};
        border-radius: 12px;
        padding: 0.85rem 1.05rem;
        box-shadow: {t['card_shadow']};
        transition: border-color 0.2s ease;
    }}
    [data-testid="stMetric"]:hover {{
        border-color: {t['card_hover_border']};
    }}
    [data-testid="stMetricLabel"] {{
        color: {t['text_secondary']} !important;
        font-weight: 600 !important;
        font-size: 0.8rem !important;
    }}
    [data-testid="stMetricValue"] {{
        color: {t['text_primary']} !important;
        font-weight: 700 !important;
        font-variant-numeric: tabular-nums;
    }}

    /* Pill Preset Buttons & Action Buttons */
    .stButton > button {{
        border-radius: 999px !important;
        background: {t['btn_bg']} !important;
        border: 1px solid {t['btn_border']} !important;
        color: {t['btn_text']} !important;
        font-weight: 600 !important;
        font-size: 0.82rem !important;
        padding: 0.42rem 0.9rem !important;
        transition: all 0.2s ease !important;
    }}
    .stButton > button:hover {{
        border-color: {t['btn_hover_border']} !important;
        background: {t['btn_hover_bg']} !important;
        color: {t['btn_hover_text']} !important;
        box-shadow: 0 0 16px rgba(56, 189, 248, 0.20) !important;
        transform: translateY(-1px);
    }}
    .stDownloadButton > button[kind="primary"],
    .stButton > button[kind="primary"] {{
        background: linear-gradient(135deg, #0284c7, #0ea5e9) !important;
        border: 1px solid #38bdf8 !important;
        color: #ffffff !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        box-shadow: 0 4px 16px rgba(14, 165, 233, 0.25) !important;
    }}
    .stDownloadButton > button[kind="secondary"] {{
        border-radius: 10px !important;
        background: {t['btn_bg']} !important;
        border: 1px solid {t['btn_border']} !important;
        color: {t['btn_text']} !important;
        font-weight: 600 !important;
    }}
    .stDownloadButton > button[kind="secondary"]:hover {{
        border-color: {t['btn_hover_border']} !important;
        color: {t['btn_hover_text']} !important;
    }}

    /* Sliders & Selectbox */
    [data-testid="stSlider"] [role="slider"] {{
        background-color: {t['slider_accent']} !important;
        border: 2px solid {t['slider_ring']} !important;
        box-shadow: 0 0 10px rgba(56, 189, 248, 0.55) !important;
        width: 16px !important;
        height: 16px !important;
    }}
    [data-testid="stSlider"] [role="slider"]:hover,
    [data-testid="stSlider"] [role="slider"]:focus {{
        box-shadow: 0 0 0 5px rgba(56, 189, 248, 0.22), 0 0 14px rgba(56, 189, 248, 0.8) !important;
    }}
    [data-testid="stSlider"] [data-testid="stThumbValue"] {{
        color: {t['slider_accent']} !important;
        font-weight: 700 !important;
        font-size: 0.8rem !important;
    }}
    [data-testid="stSlider"] label p,
    [data-testid="stSelectbox"] label p,
    [data-testid="stFileUploader"] label p {{
        font-size: 0.84rem !important;
        font-weight: 600 !important;
        color: {t['text_primary']} !important;
    }}
    [data-testid="stSelectbox"] div[data-baseweb="select"] > div {{
        background-color: {t['input_bg']} !important;
        background: {t['input_bg']} !important;
        color: {t['text_primary']} !important;
        -webkit-text-fill-color: {t['text_primary']} !important;
        border: 1px solid {t['card_border']} !important;
        border-radius: 10px !important;
    }}
    [data-testid="stSelectbox"] div[data-baseweb="select"] * {{
        background-color: {t['input_bg']} !important;
        color: {t['text_primary']} !important;
        -webkit-text-fill-color: {t['text_primary']} !important;
        border-color: {t['card_border']} !important;
    }}
    [data-testid="stSelectbox"] div[data-baseweb="select"] svg,
    [data-testid="stSelectbox"] div[data-baseweb="select"] svg * {{
        background-color: transparent !important;
        color: {t['text_primary']} !important;
        fill: {t['text_primary']} !important;
    }}
    div[data-baseweb="popover"],
    div[data-baseweb="popover"] > div,
    [data-baseweb="popover"] ul,
    ul[data-baseweb="menu"],
    [role="listbox"] {{
        background-color: {t['input_bg']} !important;
        border: 1px solid {t['card_border']} !important;
        color: {t['text_primary']} !important;
    }}
    [data-baseweb="popover"] ul li,
    [data-baseweb="popover"] ul li *,
    li[data-baseweb="menu-item"],
    [role="option"],
    [role="option"] * {{
        background-color: {t['input_bg']} !important;
        color: {t['text_primary']} !important;
        -webkit-text-fill-color: {t['text_primary']} !important;
        border-color: {t['card_border']} !important;
    }}
    [data-baseweb="popover"] ul li:hover,
    [data-baseweb="popover"] ul li:hover *,
    li[data-baseweb="menu-item"]:hover,
    [role="option"]:hover,
    [role="option"]:hover *,
    [role="option"][aria-selected="true"],
    [role="option"][aria-selected="true"] * {{
        background-color: {t['btn_hover_bg']} !important;
        color: {t['btn_hover_text']} !important;
        -webkit-text-fill-color: {t['btn_hover_text']} !important;
    }}

    /* Prediction Status Card & Action Callout */
    .pred-card {{
        border-radius: 14px;
        padding: 1rem 1.2rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 1rem;
        margin-bottom: 0.7rem;
    }}
    .pred-card-danger {{
        background: {t['pred_danger_bg']};
        border: 1px solid {t['pred_danger_border']};
        box-shadow: {t['pred_danger_shadow']};
    }}
    .pred-card-optimal {{
        background: {t['pred_optimal_bg']};
        border: 1px solid {t['pred_optimal_border']};
        box-shadow: {t['pred_optimal_shadow']};
    }}
    .pred-tag {{
        font-size: 0.7rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 0.15rem;
    }}
    .pred-headline {{
        font-size: 1.22rem;
        font-weight: 800;
        letter-spacing: -0.01em;
        color: {t['text_primary']};
        margin: 0;
    }}
    .pred-prob-box {{
        text-align: right;
        flex-shrink: 0;
    }}
    .pred-prob-value {{
        font-size: 1.75rem;
        font-weight: 800;
        line-height: 1.05;
        font-variant-numeric: tabular-nums;
    }}
    .pred-prob-label {{
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: {t['text_secondary']};
        margin-top: 0.15rem;
    }}

    .action-box {{
        background: {t['action_bg']};
        border: 1px solid {t['card_border']};
        border-left: 4px solid #38bdf8;
        border-radius: 10px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.5rem;
        font-size: 0.87rem;
        line-height: 1.48;
        color: {t['text_primary']};
    }}
    .action-box-danger {{
        border-left-color: #ef4444;
        background: {t['action_danger_bg']};
    }}
    .action-box-optimal {{
        border-left-color: #22c55e;
        background: {t['action_optimal_bg']};
    }}

    /* Expander, File Uploader & Markdown Tables */
    [data-testid="stExpander"],
    [data-testid="stExpander"] details,
    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] [data-testid="stExpanderDetails"] {{
        background: {t['card_bg']} !important;
        background-color: {t['card_bg']} !important;
        color: {t['text_primary']} !important;
    }}
    [data-testid="stExpander"] {{
        border: 1px solid {t['card_border']} !important;
        border-radius: 12px !important;
        overflow: hidden;
    }}
    [data-testid="stExpander"] summary {{
        border-bottom: 1px solid transparent !important;
    }}
    [data-testid="stExpander"] details[open] summary {{
        border-bottom: 1px solid {t['card_border']} !important;
    }}
    [data-testid="stExpander"] summary:hover {{
        background: {t['tab_hover_bg']} !important;
    }}
    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary p,
    [data-testid="stExpander"] svg {{
        color: {t['text_primary']} !important;
        fill: {t['text_primary']} !important;
        font-weight: 600 !important;
    }}
    [data-testid="stFileUploaderDropzone"] {{
        background-color: {t['card_bg']} !important;
        background: {t['card_bg']} !important;
        border: 1px dashed {t['dropzone_border']} !important;
        border-radius: 12px !important;
        color: {t['text_primary']} !important;
    }}
    [data-testid="stFileUploaderDropzone"] > div,
    [data-testid="stFileUploaderDropzoneInstructions"],
    [data-testid="stFileUploaderDropzoneInstructions"] * {{
        background-color: transparent !important;
        color: {t['text_primary']} !important;
    }}
    [data-testid="stFileUploaderDropzone"] small {{
        color: {t['text_secondary']} !important;
    }}
    [data-testid="stFileUploaderDropzone"] svg {{
        color: {t['text_secondary']} !important;
        fill: {t['text_secondary']} !important;
    }}
    [data-testid="stFileUploaderDropzone"] button {{
        background-color: {t['btn_bg']} !important;
        color: {t['btn_text']} !important;
        border: 1px solid {t['btn_border']} !important;
        border-radius: 8px !important;
    }}
    [data-testid="stFileUploaderDropzone"] button:hover {{
        background-color: {t['btn_hover_bg']} !important;
        color: {t['btn_hover_text']} !important;
        border-color: {t['btn_hover_border']} !important;
    }}
    .stMarkdown table {{
        width: 100%;
        border-collapse: collapse;
        color: {t['text_primary']} !important;
    }}
    .stMarkdown th {{
        background: {t['table_head_bg']} !important;
        color: {t['text_primary']} !important;
        border: 1px solid {t['table_border']} !important;
        padding: 0.55rem 0.75rem;
    }}
    .stMarkdown td {{
        border: 1px solid {t['table_border']} !important;
        color: {t['text_primary']} !important;
        padding: 0.5rem 0.75rem;
    }}

    /* High-Contrast Light Mode HTML Tables */
    .light-table-wrap {{
        background: #FFFFFF !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 10px;
        overflow: auto;
        width: 100%;
    }}
    .light-table-wrap table,
    .light-table-wrap thead,
    .light-table-wrap thead tr {{
        width: 100%;
        border-collapse: collapse;
        background: #FFFFFF !important;
        color: #0F172A;
        font-size: 0.86rem;
        margin: 0 !important;
    }}
    .light-table-wrap thead th {{
        position: sticky;
        top: 0;
        z-index: 1;
        background: #F1F5F9 !important;
        color: #0F172A !important;
        font-weight: 700;
        text-align: left;
        border-bottom: 1px solid #CBD5E1 !important;
        border-right: 1px solid #E2E8F0 !important;
        padding: 0.55rem 0.75rem;
        white-space: nowrap;
    }}
    .light-table-wrap tbody td {{
        background: #FFFFFF;
        color: #0F172A;
        border-bottom: 1px solid #E2E8F0 !important;
        border-right: 1px solid #F1F5F9 !important;
        padding: 0.48rem 0.75rem;
        font-variant-numeric: tabular-nums;
        white-space: nowrap;
    }}
    .light-table-wrap tbody tr:nth-child(even) td {{
        background: #F8FAFC;
    }}

    /* Section Headers */
    .panel-title {{
        font-size: 0.98rem;
        font-weight: 700;
        color: {t['text_primary']};
        margin: 0 0 0.55rem 0;
        letter-spacing: -0.01em;
    }}
    .preset-label {{
        font-size: 0.76rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: {t['text_secondary']};
        margin-bottom: 0.4rem;
    }}
</style>
"""

# ---------------------------------------------------------
# 3. LOAD MODEL & DATA
# ---------------------------------------------------------
@st.cache_resource
def load_model():
    model = joblib.load('models/best_model_random_forest.pkl')
    scaler = joblib.load('models/scaler.pkl')
    return model, scaler

@st.cache_data
def load_metrics():
    return pd.read_csv('results/model_comparison.csv')

@st.cache_data
def load_sample_data():
    return pd.read_csv('data/ai4i2020.csv')

model, scaler = load_model()
metrics_df = load_metrics()
df = load_sample_data()

TYPE_MAP = {'L': 0, 'M': 1, 'H': 2}
FEATURE_COLS = [
    'Air temperature [K]',
    'Process temperature [K]',
    'Rotational speed [rpm]',
    'Torque [Nm]',
    'Tool wear [min]',
    'Type'
]
PLOTLY_CONFIG = {'displayModeBar': False}

def predict_failure(features):
    X = scaler.transform(features)
    pred = model.predict(X)[0]
    prob = model.predict_proba(X)[0][1]
    return bool(pred), float(prob)

def get_maintenance_action(pred, torque, tool_wear, air_temp, proc_temp, rot_speed):
    if not pred:
        return "✅ <b>Recommended Action:</b> Machine is running normally. Keep up with regular scheduled checks."
    reasons = []
    if tool_wear >= 190:
        reasons.append("Replace the <b>cutting tool</b> soon (high tool wear detected).")
    if torque >= 55:
        reasons.append("Check <b>spindle load, bearings, and oil/lubrication</b> (high torque strain).")
    if (proc_temp - air_temp) < 8.6 and rot_speed < 1380:
        reasons.append("Inspect the <b>cooling system</b> (heat buildup risk).")
    if not reasons:
        reasons.append("Schedule a <b>quick preventive check</b> before the next work shift.")
    return "🛠️ <b>Recommended Action:</b> " + " ".join(reasons)

def render_table(data, is_light: bool, max_height: int = 380):
    """Render st.dataframe in Dark Mode and a clean light HTML table in Light Mode."""
    if not is_light:
        st.dataframe(data, use_container_width=True)
        return
    if isinstance(data, pd.DataFrame):
        html = data.to_html(index=False)
    else:
        html = data.hide(axis="index").to_html()
    st.markdown(
        f'<div class="light-table-wrap" style="max-height:{max_height}px;">{html}</div>',
        unsafe_allow_html=True
    )

def style_plotly(fig, height=340, margin=None, is_light=False):
    template_name = "plotly_white" if is_light else "plotly_dark"
    text_color = "#0F172A" if is_light else "#CBD5E1"
    title_color = "#0F172A" if is_light else "#F8FAFC"
    grid_color = "rgba(15, 23, 42, 0.09)" if is_light else "rgba(148, 163, 184, 0.12)"
    zero_color = "rgba(15, 23, 42, 0.16)" if is_light else "rgba(148, 163, 184, 0.16)"

    fig.update_layout(
        template=template_name,
        height=height,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family='Inter, sans-serif', color=text_color, size=12),
        title_font=dict(family='Inter, sans-serif', color=title_color, size=14),
        margin=margin or dict(l=16, r=16, t=38, b=16),
        legend=dict(bgcolor='rgba(0,0,0,0)', font=dict(color=text_color))
    )
    fig.update_xaxes(gridcolor=grid_color, zerolinecolor=zero_color, tickfont=dict(color=text_color))
    fig.update_yaxes(gridcolor=grid_color, zerolinecolor=zero_color, tickfont=dict(color=text_color))
    return fig

def build_kpi_strip_html(prob, air_temp, proc_temp, rot_speed, torque, is_light=False):
    """Build the 4 glowing KPI cards for Tab 1 with dynamic green/amber/red coding."""
    if is_light:
        palette = {
            'green': ('kpi-green', '#15803D', '#DCFCE7'),
            'amber': ('kpi-amber', '#B45309', '#FEF3C7'),
            'red':   ('kpi-red',   '#DC2626', '#FEE2E2'),
        }
    else:
        palette = {
            'green': ('kpi-green', '#4ADE80', 'rgba(34, 197, 94, 0.16)'),
            'amber': ('kpi-amber', '#FBBF24', 'rgba(245, 158, 11, 0.16)'),
            'red':   ('kpi-red',   '#F87171', 'rgba(239, 68, 68, 0.18)'),
        }

    health_score = (1.0 - prob) * 100.0
    if health_score >= 70:
        h_tone, h_badge = 'green', 'HEALTHY'
    elif health_score >= 50:
        h_tone, h_badge = 'amber', 'FAIR'
    else:
        h_tone, h_badge = 'red', 'CRITICAL'

    thermal_delta = proc_temp - air_temp
    if thermal_delta < 8.0:
        t_tone, t_badge = 'red', 'LOW ΔT RISK'
    elif thermal_delta < 8.8:
        t_tone, t_badge = 'amber', 'WATCH'
    else:
        t_tone, t_badge = 'green', 'NORMAL ΔT'

    power_proxy = torque * rot_speed
    power_kw = power_proxy * (2.0 * np.pi / 60.0) / 1000.0
    if power_proxy > 85000 or power_proxy < 34000:
        p_tone, p_badge = 'red', 'OVERLOAD' if power_proxy > 85000 else 'UNDERLOAD'
    elif power_proxy > 70000:
        p_tone, p_badge = 'amber', 'HIGH LOAD'
    else:
        p_tone, p_badge = 'green', 'NORMAL'

    if prob >= 0.50:
        r_tone, r_label, r_badge = 'red', 'HIGH', 'CHECK NOW'
    elif prob >= 0.25:
        r_tone, r_label, r_badge = 'amber', 'MEDIUM', 'WATCH'
    else:
        r_tone, r_label, r_badge = 'green', 'LOW', 'SAFE'

    cards = [
        ("Health Score", f"{health_score:.1f}%", h_badge, h_tone, "Overall machine condition"),
        ("Temp Difference (ΔT)", f"{thermal_delta:.1f} K", t_badge, t_tone, "Process − Air Temperature"),
        ("Power Load (Torque × RPM)", f"{power_proxy:,.0f}", p_badge, p_tone, f"Estimated motor load (~{power_kw:.2f} kW)"),
        ("Risk Level", r_label, r_badge, r_tone, f"Failure chance: {prob:.1%}"),
    ]

    parts = ['<div class="kpi-grid">']
    for label, val, badge, tone, sub in cards:
        cls, fg, bg = palette[tone]
        parts.append(
            f'<div class="kpi-card {cls}">'
            f'  <div class="kpi-label">{label}</div>'
            f'  <div class="kpi-value-row">'
            f'    <div class="kpi-value" style="color:{fg};">{val}</div>'
            f'    <span class="kpi-badge" style="color:{fg}; background:{bg};">{badge}</span>'
            f'  </div>'
            f'  <div class="kpi-sub">{sub}</div>'
            f'</div>'
        )
    parts.append('</div>')
    return "".join(parts)

# Initialize session state for live sliders, presets & theme toggle
DEFAULT_INPUTS = {
    "air_temp": 300.0,
    "proc_temp": 310.0,
    "rot_speed": 1500,
    "torque": 40.0,
    "tool_wear": 100,
    "prod_type": "M",
    "light_mode": False,
}
for _k, _v in DEFAULT_INPUTS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

# ---------------------------------------------------------
# 4. MAIN DASHBOARD
# ---------------------------------------------------------
def main():
    # Top-right Dark / Light Mode toggle
    _, toggle_col = st.columns([5.2, 1.0])
    with toggle_col:
        st.toggle("☀️ Light Mode", key="light_mode")

    is_light = bool(st.session_state.light_mode)
    st.markdown(get_theme_css(is_light), unsafe_allow_html=True)

    # Clean Hero Header + Live Status Pill
    st.markdown("""
<div class="hero-glass">
    <div>
        <div class="hero-brand-eyebrow">SenseMaint AI • Machine Monitoring</div>
        <div class="hero-title">⚙️ Machine Health &amp; Failure Predictor</div>
        <div class="hero-subtitle">Check live machine health, understand what causes wear, and test multiple machines at once</div>
    </div>
    <div class="hero-right">
        <div class="status-pill">
            <span class="pulse-dot"></span>
            SYSTEM ONLINE
        </div>
        <div class="hero-pills">
            <span class="hero-pill">ROC-AUC:<span>0.979</span></span>
            <span class="hero-pill">Records:<span>10,000</span></span>
            <span class="hero-pill">Model:<span>Random Forest</span></span>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

    nav_options = [
        "🔮 Live Prediction",
        "📂 Check Multiple Machines",
        "📊 Model Accuracy",
        "📈 Data Insights",
        "ℹ️ About",
    ]
    active_tab = st.radio(
        "Navigation",
        options=nav_options,
        horizontal=True,
        label_visibility="collapsed",
        key="active_tab",
    )

    # Read current machine sensor values once so both Live Prediction and Data Insights 3D view stay in sync
    cur_air_temp = float(st.session_state.air_temp)
    cur_proc_temp = float(st.session_state.proc_temp)
    cur_rot_speed = int(st.session_state.rot_speed)
    cur_torque = float(st.session_state.torque)
    cur_tool_wear = int(st.session_state.tool_wear)
    cur_prod_type = str(st.session_state.prod_type)

    # ==================== TAB 1: LIVE PREDICTION ====================
    if active_tab == "🔮 Live Prediction":

        features = pd.DataFrame([{
            'Air temperature [K]': cur_air_temp,
            'Process temperature [K]': cur_proc_temp,
            'Rotational speed [rpm]': cur_rot_speed,
            'Torque [Nm]': cur_torque,
            'Tool wear [min]': cur_tool_wear,
            'Type': TYPE_MAP[cur_prod_type]
        }])
        pred, prob = predict_failure(features)

        # 4 Real-Time KPI Cards right above the controls
        st.markdown(
            build_kpi_strip_html(prob, cur_air_temp, cur_proc_temp, cur_rot_speed, cur_torque, is_light=is_light),
            unsafe_allow_html=True
        )

        # 1-Click Scenario Pill Controls
        st.markdown('<div class="preset-label">Quick Test Examples (1-Click Presets)</div>', unsafe_allow_html=True)
        p1, p2, p3, _ = st.columns([1.15, 1.15, 1.15, 2.55])
        if p1.button("✅ Normal Machine", use_container_width=True):
            st.session_state.air_temp = 298.5
            st.session_state.proc_temp = 309.0
            st.session_state.rot_speed = 1600
            st.session_state.torque = 32.0
            st.session_state.tool_wear = 45
            st.session_state.prod_type = 'H'
            st.rerun()
        if p2.button("🔥 High Torque Risk", use_container_width=True):
            st.session_state.air_temp = 302.5
            st.session_state.proc_temp = 312.0
            st.session_state.rot_speed = 1280
            st.session_state.torque = 68.0
            st.session_state.tool_wear = 175
            st.session_state.prod_type = 'L'
            st.rerun()
        if p3.button("🛠️ Tool Wear Failure", use_container_width=True):
            st.session_state.air_temp = 301.0
            st.session_state.proc_temp = 311.0
            st.session_state.rot_speed = 1450
            st.session_state.torque = 52.0
            st.session_state.tool_wear = 230
            st.session_state.prod_type = 'L'
            st.rerun()

        col1, col2 = st.columns([1, 1.2], gap="medium")

        with col1:
            with st.container(border=True):
                st.markdown('<div class="panel-title">🎛️ Machine Sensor Readings</div>', unsafe_allow_html=True)

                st.slider(
                    "Air Temperature [K]",
                    min_value=295.0, max_value=305.0, step=0.1,
                    key="air_temp",
                    help="Room temperature around the machine (in Kelvin)"
                )
                st.slider(
                    "Process Temperature [K]",
                    min_value=305.0, max_value=315.0, step=0.1,
                    key="proc_temp",
                    help="Working temperature inside the machine (in Kelvin)"
                )
                st.slider(
                    "Rotational Speed [rpm]",
                    min_value=1100, max_value=2900, step=10,
                    key="rot_speed",
                    help="How fast the spindle is spinning (revolutions per minute)"
                )
                st.slider(
                    "Torque [Nm]",
                    min_value=3.0, max_value=80.0, step=0.5,
                    key="torque",
                    help="Turning force on the machine (Newton meters)"
                )
                st.slider(
                    "Tool Wear [min]",
                    min_value=0, max_value=250, step=5,
                    key="tool_wear",
                    help="How many minutes the cutting tool has been used"
                )
                st.selectbox(
                    "Product Quality Grade",
                    options=['L', 'M', 'H'],
                    key="prod_type",
                    help="Part grade being machined: L=Low, M=Medium, H=High"
                )
                st.caption("⚡ Numbers and charts update automatically as you move the sliders.")

        with col2:
            with st.container(border=True):
                st.markdown('<div class="panel-title">📌 Prediction Result</div>', unsafe_allow_html=True)

                if pred:
                    card_cls = "pred-card-danger"
                    tag_text = "Warning • High Chance of Breakdown"
                    headline = "⚠️ FAILURE PREDICTED"
                    accent_color = "#DC2626" if is_light else "#F87171"
                    action_cls = "action-box-danger"
                else:
                    card_cls = "pred-card-optimal"
                    tag_text = "Status • Running Smoothly"
                    headline = "✅ MACHINE HEALTHY"
                    accent_color = "#15803D" if is_light else "#4ADE80"
                    action_cls = "action-box-optimal"

                headline_color = "#0F172A" if is_light else "#F8FAFC"
                st.markdown(f"""
<div class="pred-card {card_cls}">
    <div>
        <div class="pred-tag" style="color:{accent_color};">{tag_text}</div>
        <div class="pred-headline" style="color:{headline_color};">{headline}</div>
    </div>
    <div class="pred-prob-box">
        <div class="pred-prob-value" style="color:{accent_color};">{prob:.1%}</div>
        <div class="pred-prob-label">Failure Chance (%)</div>
    </div>
</div>
""", unsafe_allow_html=True)

                action_text = get_maintenance_action(
                    pred, cur_torque, cur_tool_wear, cur_air_temp, cur_proc_temp, cur_rot_speed
                )
                st.markdown(f'<div class="action-box {action_cls}">{action_text}</div>', unsafe_allow_html=True)

                gauge_color = "#ef4444" if prob >= 0.50 else ("#f59e0b" if prob >= 0.25 else "#22c55e")
                gauge_num_color = "#0F172A" if is_light else "#F8FAFC"
                gauge_title_color = "#475569" if is_light else "#94A3B8"
                gauge_bg = "#F1F5F9" if is_light else "rgba(15, 23, 42, 0.75)"
                gauge_border = "#CBD5E1" if is_light else "rgba(148, 163, 184, 0.16)"
                gauge_thresh = "#0F172A" if is_light else "#F8FAFC"

                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=prob * 100,
                    number={'suffix': '%', 'valueformat': '.1f', 'font': {'size': 34, 'color': gauge_num_color, 'family': 'Inter'}},
                    domain={'x': [0, 1], 'y': [0, 1]},
                    title={'text': "Failure Chance (%)", 'font': {'color': gauge_title_color, 'size': 13, 'family': 'Inter'}},
                    gauge={
                        'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': '#64748B', 'tickfont': {'color': '#64748B', 'size': 10}},
                        'bar': {'color': gauge_color, 'thickness': 0.72},
                        'bgcolor': gauge_bg,
                        'borderwidth': 1,
                        'bordercolor': gauge_border,
                        'steps': [
                            {'range': [0, 25], 'color': "rgba(34, 197, 94, 0.16)"},
                            {'range': [25, 50], 'color': "rgba(245, 158, 11, 0.16)"},
                            {'range': [50, 100], 'color': "rgba(239, 68, 68, 0.20)"}
                        ],
                        'threshold': {
                            'line': {'color': gauge_thresh, 'width': 2.5},
                            'thickness': 0.8,
                            'value': 50
                        }
                    }
                ))
                fig = style_plotly(fig, height=210, margin=dict(l=24, r=24, t=34, b=8), is_light=is_light)
                st.plotly_chart(fig, use_container_width=True, config=PLOTLY_CONFIG)

                sub_title_color = "#475569" if is_light else "#94A3B8"
                st.markdown(
                    f'<div class="panel-title" style="font-size:0.86rem; color:{sub_title_color}; margin-top:0.2rem;">How High Each Sensor Reading Is</div>',
                    unsafe_allow_html=True
                )
                feature_importance: dict[str, float] = {
                    'Tool Wear': float(cur_tool_wear) / 250.0,
                    'Torque': float(cur_torque) / 80.0,
                    'Process Temp': (float(cur_proc_temp) - 305.0) / 10.0,
                    'Air Temp': (float(cur_air_temp) - 295.0) / 10.0,
                    'Rotational Speed': (float(cur_rot_speed) - 1100.0) / 1800.0,
                    'Product Grade': float(TYPE_MAP[cur_prod_type]) / 2.0,
                }
                sorted_items = sorted(feature_importance.items(), key=lambda item: item[1])
                imp_df = pd.DataFrame(sorted_items, columns=['Feature', 'Normalized Value'])
                norm_values: list[float] = [float(val) for _, val in sorted_items]

                bar_colors = [
                    '#ef4444' if v >= 0.75 else ('#f59e0b' if v >= 0.50 else ('#0284c7' if is_light else '#38bdf8'))
                    for v in norm_values
                ]
                bar_text_color = "#0F172A" if is_light else "#CBD5E1"
                bar_y_color = "#0F172A" if is_light else "#E2E8F0"

                fig_bar = go.Figure(go.Bar(
                    x=imp_df['Normalized Value'],
                    y=imp_df['Feature'],
                    orientation='h',
                    marker=dict(color=bar_colors, line=dict(width=0)),
                    text=[f"{v:.0%}" for v in norm_values],
                    textposition='outside',
                    textfont=dict(color=bar_text_color, size=11, family='Inter'),
                    hovertemplate='<b>%{y}</b>: %{x:.1%}<extra></extra>'
                ))
                fig_bar = style_plotly(fig_bar, height=205, margin=dict(l=10, r=36, t=6, b=6), is_light=is_light)
                fig_bar.update_layout(
                    showlegend=False,
                    barcornerradius=6,
                    xaxis=dict(range=[0, 1.18], showticklabels=False, showgrid=False, title=None),
                    yaxis=dict(showgrid=False, title=None, tickfont=dict(color=bar_y_color, size=11))
                )
                st.plotly_chart(fig_bar, use_container_width=True, config=PLOTLY_CONFIG)

    # ==================== TAB 2: CHECK MULTIPLE MACHINES ====================
    elif active_tab == "📂 Check Multiple Machines":
        st.markdown('<div class="panel-title" style="font-size:1.15rem;">📂 Check Multiple Machines (CSV Upload)</div>', unsafe_allow_html=True)
        st.caption("Upload a CSV file with machine sensor readings to check which machines may fail.")

        with st.container(border=True):
            c_left, c_right = st.columns([1, 2])
            with c_left:
                sample_template = df[FEATURE_COLS].head(10).copy()
                st.download_button(
                    label="📥 Download Sample CSV Template",
                    data=sample_template.to_csv(index=False).encode('utf-8'),
                    file_name="sample_machines.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            with c_right:
                uploaded_file = st.file_uploader("Upload Machine Sensor CSV", type=["csv"])

        if uploaded_file is not None:
            try:
                batch_df = pd.read_csv(uploaded_file)
                missing_cols = [c for c in FEATURE_COLS if c not in batch_df.columns]

                if missing_cols:
                    st.error(f"Missing required columns: {missing_cols}")
                else:
                    X_batch = batch_df[FEATURE_COLS].copy()
                    if not pd.api.types.is_numeric_dtype(X_batch['Type']):
                        X_batch['Type'] = X_batch['Type'].astype(str).str.strip().str.upper().map(TYPE_MAP)
                    if X_batch.isnull().any().any():
                        st.warning("Some rows contain missing or invalid values (check `Type` is L, M, or H). Dropping invalid rows.")
                        valid_idx = X_batch.dropna().index
                        X_batch = X_batch.loc[valid_idx]
                        result_df = batch_df.loc[valid_idx].copy()
                    else:
                        result_df = batch_df.copy()

                    X_scaled = scaler.transform(X_batch)
                    preds = model.predict(X_scaled)
                    probs = model.predict_proba(X_scaled)[:, 1]

                    result_df['Predicted_Failure'] = np.where(preds == 1, 'Failure', 'No Failure')
                    result_df['Failure_Probability (%)'] = np.round(probs * 100, 2)

                    total_machines = len(result_df)
                    at_risk = int(preds.sum())

                    m1, m2, m3 = st.columns(3)
                    m1.metric("Machines Checked", f"{total_machines:,}")
                    m2.metric("Machines at Risk", f"{at_risk:,}", delta=f"{(at_risk/total_machines*100):.1f}%" if total_machines else "0%", delta_color="inverse")
                    m3.metric("Healthy Machines", f"{total_machines - at_risk:,}")

                    st.write("")
                    with st.container(border=True):
                        st.markdown('<div class="panel-title">Prediction Results</div>', unsafe_allow_html=True)
                        styled_batch = result_df.style.map(
                            lambda v: 'background-color: #dc2626; color: #ffffff; font-weight: 700;'
                            if v == 'Failure'
                            else 'background-color: #16a34a; color: #ffffff; font-weight: 600;',
                            subset=['Predicted_Failure']
                        ).format({'Failure_Probability (%)': '{:.2f}%'})
                        render_table(styled_batch, is_light=is_light)
                        st.download_button(
                            label="⬇️ Download Results Report (CSV)",
                            data=result_df.to_csv(index=False).encode('utf-8'),
                            file_name="batch_prediction_results.csv",
                            mime="text/csv",
                            type="primary"
                        )
            except Exception as e:
                st.error(f"Error processing file: {e}")

    # ==================== TAB 3: MODEL ACCURACY ====================
    elif active_tab == "📊 Model Accuracy":
        st.markdown('<div class="panel-title" style="font-size:1.15rem;">📊 How Accurate Are the Models?</div>', unsafe_allow_html=True)

        best_idx = metrics_df['F1_Score'].idxmax()
        best_model = str(metrics_df.loc[best_idx, 'Model'])

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Best Model (F1)", best_model)
        k2.metric("Best F1-Score", f"{metrics_df.loc[best_idx, 'F1_Score']:.3f}")
        k3.metric("Best Recall", f"{metrics_df.loc[best_idx, 'Recall']:.3f}")
        k4.metric("Best ROC-AUC", f"{metrics_df.loc[best_idx, 'ROC_AUC']:.3f}")

        st.write("")
        col1, col2 = st.columns(2, gap="medium")

        with col1:
            with st.container(border=True):
                fig = px.bar(
                    metrics_df, x='Model', y=['F1_Score', 'Recall', 'Precision', 'ROC_AUC'],
                    barmode='group', title="Test Set Scores by Model",
                    color_discrete_sequence=['#0284c7' if is_light else '#38bdf8', '#16a34a' if is_light else '#22c55e', '#d97706' if is_light else '#f59e0b', '#9333ea' if is_light else '#a855f7']
                )
                fig = style_plotly(fig, height=360, is_light=is_light)
                fig.update_layout(yaxis_title="Score", barcornerradius=4)
                st.plotly_chart(fig, use_container_width=True, config=PLOTLY_CONFIG)

        with col2:
            with st.container(border=True):
                cv_data = pd.DataFrame({
                    'Model': ['Logistic Regression', 'Decision Tree', 'Random Forest', 'XGBoost'],
                    'F1_Mean': [0.235, 0.963, 0.984, 0.976],
                    'F1_Std': [0.016, 0.004, 0.003, 0.002],
                    'Recall_Mean': [0.816, 0.975, 0.991, 0.997],
                    'Recall_Std': [0.080, 0.005, 0.004, 0.002]
                })

                err_color = '#64748B' if is_light else '#94A3B8'
                fig_cv = go.Figure()
                fig_cv.add_trace(go.Bar(
                    name='F1-Score', x=cv_data['Model'], y=cv_data['F1_Mean'],
                    error_y=dict(type='data', array=cv_data['F1_Std'], color=err_color),
                    marker_color='#16a34a' if is_light else '#22c55e'
                ))
                fig_cv.add_trace(go.Bar(
                    name='Recall', x=cv_data['Model'], y=cv_data['Recall_Mean'],
                    error_y=dict(type='data', array=cv_data['Recall_Std'], color=err_color),
                    marker_color='#0284c7' if is_light else '#38bdf8'
                ))
                fig_cv = style_plotly(fig_cv, height=360, is_light=is_light)
                fig_cv.update_layout(barmode='group', title="5-Fold Cross-Validation Scores", yaxis_title="Score", barcornerradius=4)
                st.plotly_chart(fig_cv, use_container_width=True, config=PLOTLY_CONFIG)

        with st.container(border=True):
            st.markdown('<div class="panel-title">Confusion Matrix (Best Model: Random Forest)</div>', unsafe_allow_html=True)
            cm = np.array([[1894, 38], [16, 52]])
            cm_scale = (
                [[0, '#F1F5F9'], [0.5, '#38BDF8'], [1, '#0369A1']]
                if is_light
                else [[0, '#0F172A'], [0.5, '#0284C7'], [1, '#38BDF8']]
            )
            fig_cm = px.imshow(
                cm, text_auto=True, aspect="auto",
                labels=dict(x="Predicted", y="Actual", color="Count"),
                x=['Healthy', 'Failure'], y=['Healthy', 'Failure'],
                color_continuous_scale=cm_scale
            )
            fig_cm = style_plotly(fig_cm, height=300, is_light=is_light)
            st.plotly_chart(fig_cm, use_container_width=True, config=PLOTLY_CONFIG)

        with st.container(border=True):
            st.markdown('<div class="panel-title">Detailed Metrics Table</div>', unsafe_allow_html=True)
            styled_metrics = metrics_df.style.format({
                'F1_Score': '{:.3f}', 'Recall': '{:.3f}',
                'Precision': '{:.3f}', 'ROC_AUC': '{:.3f}'
            }).highlight_max(
                subset=['F1_Score', 'Recall', 'Precision', 'ROC_AUC'],
                axis=0,
                props='background-color: #0ea5e9; color: #ffffff; font-weight: 700;'
            )
            render_table(styled_metrics, is_light=is_light)

    # ==================== TAB 4: DATA INSIGHTS ====================
    elif active_tab == "📈 Data Insights":
        st.markdown('<div class="panel-title" style="font-size:1.15rem;">📈 Data Insights</div>', unsafe_allow_html=True)

        d1, d2, d3 = st.columns(3)
        d1.metric("Total Records", f"{len(df):,}")
        d2.metric("Failure Rate", f"{df['Machine failure'].mean():.2%}")
        d3.metric("Sensor Inputs", "6 machine readings")

        st.write("")
        with st.container(border=True):
            st.markdown('<div class="panel-title">3D Sensor View: Torque, Tool Wear &amp; Process Temperature</div>', unsafe_allow_html=True)
            df_3d = df[['Torque [Nm]', 'Tool wear [min]', 'Process temperature [K]', 'Machine failure']].copy()
            df_3d['Status'] = np.where(df_3d['Machine failure'] == 1, 'Failure', 'Healthy')

            scene_grid = "rgba(15, 23, 42, 0.14)" if is_light else "rgba(148, 163, 184, 0.18)"
            scene_bg = "rgba(241, 245, 249, 0.65)" if is_light else "rgba(15, 23, 42, 0.45)"
            scene_text = "#0F172A" if is_light else "#CBD5E1"

            fig_3d = px.scatter_3d(
                df_3d,
                x='Torque [Nm]',
                y='Tool wear [min]',
                z='Process temperature [K]',
                color='Status',
                color_discrete_map={'Healthy': '#22c55e', 'Failure': '#ef4444'},
                opacity=0.72,
                hover_data={
                    'Torque [Nm]': ':.1f',
                    'Tool wear [min]': True,
                    'Process temperature [K]': ':.1f',
                    'Status': True,
                }
            )
            fig_3d.update_traces(marker=dict(size=3.2))
            fig_3d.add_trace(go.Scatter3d(
                x=[cur_torque],
                y=[cur_tool_wear],
                z=[cur_proc_temp],
                mode='markers+text',
                name='Your Machine',
                text=['Your Machine'],
                textposition='top center',
                textfont=dict(
                    color='#B45309' if is_light else '#FACC15',
                    size=12,
                    family='Inter'
                ),
                marker=dict(
                    size=10,
                    symbol='diamond',
                    color='#FACC15',
                    line=dict(color='#0F172A' if is_light else '#FFFFFF', width=2),
                    opacity=1.0
                ),
                customdata=[[cur_air_temp]],
                hovertemplate=(
                    '<b>Your Machine</b><br>'
                    'Torque: %{x:.1f} Nm<br>'
                    'Tool Wear: %{y} min<br>'
                    'Process Temp: %{z:.1f} K<br>'
                    'Air Temp: %{customdata[0]:.1f} K'
                    '<extra></extra>'
                )
            ))
            fig_3d = style_plotly(fig_3d, height=480, margin=dict(l=0, r=0, t=12, b=0), is_light=is_light)
            fig_3d.update_layout(
                legend=dict(title=dict(text="Machine Status"), orientation="h", yanchor="bottom", y=0.98, xanchor="right", x=1),
                scene=dict(
                    xaxis=dict(title="Torque [Nm]", backgroundcolor=scene_bg, gridcolor=scene_grid, color=scene_text),
                    yaxis=dict(title="Tool Wear [min]", backgroundcolor=scene_bg, gridcolor=scene_grid, color=scene_text),
                    zaxis=dict(title="Process Temp [K]", backgroundcolor=scene_bg, gridcolor=scene_grid, color=scene_text),
                )
            )
            st.plotly_chart(fig_3d, use_container_width=True, config=PLOTLY_CONFIG)
            st.caption("The gold diamond shows where your current machine settings sit compared to past healthy (green) and failed (red) runs.")

        col1, col2 = st.columns(2, gap="medium")

        with col1:
            with st.container(border=True):
                fig_dist = px.histogram(
                    df, x='Air temperature [K]', color='Machine failure',
                    nbins=30, title="Air Temperature vs. Machine Failures",
                    color_discrete_map={0: '#22c55e', 1: '#ef4444'}
                )
                st.plotly_chart(style_plotly(fig_dist, 320, is_light=is_light), use_container_width=True, config=PLOTLY_CONFIG)

            with st.container(border=True):
                fig_type = px.histogram(
                    df, x='Type', color='Machine failure',
                    barmode='group', title="Failures by Product Grade",
                    color_discrete_map={0: '#22c55e', 1: '#ef4444'}
                )
                fig_type.update_layout(barcornerradius=4)
                st.plotly_chart(style_plotly(fig_type, 320, is_light=is_light), use_container_width=True, config=PLOTLY_CONFIG)

        with col2:
            with st.container(border=True):
                fig_tool = px.box(
                    df, x='Machine failure', y='Tool wear [min]',
                    title="Tool Wear: Healthy (0) vs. Failure (1)",
                    color='Machine failure',
                    color_discrete_map={0: '#22c55e', 1: '#ef4444'}
                )
                st.plotly_chart(style_plotly(fig_tool, 320, is_light=is_light), use_container_width=True, config=PLOTLY_CONFIG)

            with st.container(border=True):
                fig_torque = px.box(
                    df, x='Machine failure', y='Torque [Nm]',
                    title="Torque: Healthy (0) vs. Failure (1)",
                    color='Machine failure',
                    color_discrete_map={0: '#22c55e', 1: '#ef4444'}
                )
                st.plotly_chart(style_plotly(fig_torque, 320, is_light=is_light), use_container_width=True, config=PLOTLY_CONFIG)

        with st.container(border=True):
            numeric_cols = [
                'Air temperature [K]', 'Process temperature [K]',
                'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]'
            ]
            corr = df[numeric_cols + ['Machine failure']].corr()
            fig_corr = px.imshow(
                corr, text_auto='.2f', aspect="auto",
                color_continuous_scale='RdBu_r', zmin=-1, zmax=1,
                title="How Sensor Readings Relate to Each Other"
            )
            st.plotly_chart(style_plotly(fig_corr, 380, is_light=is_light), use_container_width=True, config=PLOTLY_CONFIG)

        with st.expander("View Sample Data (First 20 Rows)"):
            render_table(df.head(20), is_light=is_light, max_height=420)

    # ==================== TAB 5: ABOUT ====================
    elif active_tab == "ℹ️ About":
        st.markdown('<div class="panel-title" style="font-size:1.15rem;">ℹ️ About SenseMaint AI</div>', unsafe_allow_html=True)

        with st.container(border=True):
            st.markdown("""
### Machine Health & Failure Predictor

**Goal**: Spot machine wear and breakdown risks early using sensor readings so teams can fix issues before an unexpected stop happens.

**Dataset**: UCI AI4I 2020 Machine Maintenance Dataset (10,000 recorded machine runs)

**Sensor Readings Used**:
- Air Temperature [K]
- Process Temperature [K]
- Rotational Speed [rpm]
- Torque [Nm]
- Tool Wear [min]
- Product Grade (L / M / H)

**Fair Training Practices**:
- Removed failure-type sub-flags (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) before training so the model never peeks at the answer.
- Balanced rare failure examples (3.4% of rows) with SMOTE and class weights.
""")

        with st.container(border=True):
            st.markdown("### Model Accuracy Comparison")
            st.markdown("""
| Model | F1-Score | Recall | Precision | ROC-AUC |
|-------|----------|--------|-----------|---------|
| **Random Forest** ⭐ | **0.634** | **0.765** | **0.542** | **0.979** |
| XGBoost | 0.567 | 0.868 | 0.421 | 0.965 |
| Decision Tree | 0.489 | 0.824 | 0.348 | 0.896 |
| Logistic Regression | 0.242 | 0.838 | 0.141 | 0.906 |
""")

        c1, c2 = st.columns(2, gap="medium")
        with c1:
            with st.container(border=True):
                st.markdown("""
### What You Can Do Here
- **Live Check**: Move the sliders or pick a quick example to see failure risk update right away
- **Clear Maintenance Tips**: Get plain-English next steps when a machine looks risky
- **Check Multiple Machines**: Upload a CSV log file and download a report of at-risk machines
- **Explore Patterns**: Inspect sensor distributions and the interactive 3D failure plot
""")
        with c2:
            with st.container(border=True):
                st.markdown("""
### Tools Used
- **Machine Learning**: Python, scikit-learn, XGBoost, imbalanced-learn, SHAP
- **Charts & Data**: Plotly, Pandas, NumPy
- **Web App**: Streamlit
- **Dataset Source**: UCI Machine Learning Repository (CC BY 4.0)
""")

        st.markdown("---")
        st.caption("SenseMaint AI • Machine Health & Failure Predictor")

if __name__ == "__main__":
    main()
