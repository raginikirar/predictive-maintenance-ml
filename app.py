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
    page_title="SenseMaint AI — Predictive Maintenance",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------
# 2. CUSTOM CSS (Enterprise Dark Glassmorphism + Inter Font)
# ---------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    /* Hide Streamlit default clutter while keeping sidebar toggle accessible */
    #MainMenu {visibility: hidden; display: none !important;}
    [data-testid="stMainMenu"] {visibility: hidden; display: none !important;}
    [data-testid="stToolbar"] {visibility: hidden; display: none !important;}
    [data-testid="stDecoration"] {visibility: hidden; display: none !important;}
    footer {visibility: hidden; display: none !important;}
    [data-testid="stHeader"] {
        background: transparent !important;
        height: 2rem !important;
    }

    /* Global Font & Dark Canvas (preserve Material icon fonts) */
    html, body, .stApp, .stMarkdown, p, label, input, select, textarea, button,
    h1, h2, h3, h4, h5, h6, [data-testid="stMetricLabel"], [data-testid="stMetricValue"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
    }
    .stApp {
        background:
            radial-gradient(circle at 12% 8%, rgba(14, 165, 233, 0.11) 0%, transparent 42%),
            radial-gradient(circle at 88% 4%, rgba(56, 189, 248, 0.07) 0%, transparent 38%),
            radial-gradient(circle at 50% 100%, rgba(15, 23, 42, 0.9) 0%, transparent 60%),
            #090d16;
        color: #f8fafc;
    }

    /* Tightened Layout Margins for Above-the-Fold Fit */
    .block-container {
        padding-top: 0.75rem !important;
        padding-bottom: 1.5rem !important;
        padding-left: 2rem !important;
        padding-right: 2rem !important;
        max-width: 1440px;
    }

    /* Pulsing Live Status Dot */
    @keyframes pulse-live {
        0% {
            transform: scale(0.95);
            box-shadow: 0 0 0 0 rgba(34, 197, 94, 0.75);
        }
        70% {
            transform: scale(1);
            box-shadow: 0 0 0 8px rgba(34, 197, 94, 0);
        }
        100% {
            transform: scale(0.95);
            box-shadow: 0 0 0 0 rgba(34, 197, 94, 0);
        }
    }

    /* Glassmorphic Hero Header */
    .hero-glass {
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.85) 0%, rgba(17, 24, 39, 0.78) 60%, rgba(14, 165, 233, 0.14) 100%);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(56, 189, 248, 0.24);
        border-radius: 16px;
        padding: 1.1rem 1.5rem;
        margin-bottom: 0.9rem;
        box-shadow: 0 12px 32px rgba(0, 0, 0, 0.35), inset 0 1px 0 rgba(255, 255, 255, 0.06);
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 1rem;
    }
    .hero-brand-eyebrow {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        color: #38bdf8;
        margin-bottom: 0.2rem;
    }
    .hero-title {
        font-size: 1.55rem;
        font-weight: 800;
        color: #f8fafc;
        margin: 0;
        letter-spacing: -0.025em;
        line-height: 1.2;
    }
    .hero-subtitle {
        font-size: 0.88rem;
        color: #94a3b8;
        margin: 0.28rem 0 0 0;
        font-weight: 400;
    }
    .hero-right {
        display: flex;
        flex-direction: column;
        align-items: flex-end;
        gap: 0.5rem;
    }
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.48rem;
        background: rgba(34, 197, 94, 0.12);
        border: 1px solid rgba(34, 197, 94, 0.4);
        color: #4ade80;
        border-radius: 999px;
        padding: 0.25rem 0.78rem;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.08em;
    }
    .pulse-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #22c55e;
        display: inline-block;
        animation: pulse-live 2s infinite;
    }
    .hero-pills {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        justify-content: flex-end;
    }
    .hero-pill {
        display: inline-flex;
        align-items: center;
        background: rgba(30, 41, 59, 0.75);
        color: #e2e8f0;
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 999px;
        padding: 0.22rem 0.7rem;
        font-size: 0.75rem;
        font-weight: 600;
        font-variant-numeric: tabular-nums;
    }
    .hero-pill span {
        color: #38bdf8;
        margin-left: 0.28rem;
        font-weight: 700;
    }

    /* Tab Navigation Bar */
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        background: rgba(15, 23, 42, 0.65);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 12px;
        padding: 5px;
        margin-bottom: 0.75rem;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: transparent;
        border-radius: 8px;
        padding: 0.42rem 0.95rem;
        color: #94a3b8;
        font-weight: 600;
        font-size: 0.86rem;
        border: 1px solid transparent;
        transition: all 0.2s ease;
    }
    .stTabs [data-baseweb="tab"]:hover {
        color: #f8fafc;
        background-color: rgba(30, 41, 59, 0.65);
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, rgba(2, 132, 199, 0.92), rgba(14, 165, 233, 0.92)) !important;
        color: #ffffff !important;
        border: 1px solid rgba(56, 189, 248, 0.65) !important;
        box-shadow: 0 4px 14px rgba(14, 165, 233, 0.28);
    }
    .stTabs [data-baseweb="tab-highlight"] {
        display: none !important;
    }

    /* 4-Card KPI Strip (Tab 1) */
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.85rem;
        margin-bottom: 0.85rem;
    }
    @media (max-width: 980px) {
        .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    .kpi-card {
        background: linear-gradient(160deg, rgba(15, 23, 42, 0.86), rgba(17, 24, 39, 0.72));
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 14px;
        padding: 0.85rem 1.05rem;
        position: relative;
        overflow: hidden;
        transition: transform 0.2s ease, border-color 0.25s ease, box-shadow 0.25s ease;
    }
    .kpi-card:hover {
        transform: translateY(-2px);
    }
    .kpi-card::before {
        content: "";
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 3px;
        background: var(--kpi-accent, #38bdf8);
        opacity: 0.9;
    }
    .kpi-green {
        --kpi-accent: #22c55e;
        box-shadow: 0 6px 22px rgba(34, 197, 94, 0.08);
    }
    .kpi-green:hover {
        border-color: rgba(34, 197, 94, 0.45);
        box-shadow: 0 8px 26px rgba(34, 197, 94, 0.16);
    }
    .kpi-amber {
        --kpi-accent: #f59e0b;
        box-shadow: 0 6px 22px rgba(245, 158, 11, 0.08);
    }
    .kpi-amber:hover {
        border-color: rgba(245, 158, 11, 0.45);
        box-shadow: 0 8px 26px rgba(245, 158, 11, 0.16);
    }
    .kpi-red {
        --kpi-accent: #ef4444;
        box-shadow: 0 6px 22px rgba(239, 68, 68, 0.11);
    }
    .kpi-red:hover {
        border-color: rgba(239, 68, 68, 0.5);
        box-shadow: 0 8px 28px rgba(239, 68, 68, 0.2);
    }
    .kpi-label {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #94a3b8;
        margin-bottom: 0.3rem;
    }
    .kpi-value-row {
        display: flex;
        align-items: baseline;
        justify-content: space-between;
        gap: 0.5rem;
    }
    .kpi-value {
        font-size: 1.48rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        font-variant-numeric: tabular-nums;
        line-height: 1.15;
    }
    .kpi-badge {
        font-size: 0.68rem;
        font-weight: 700;
        padding: 0.15rem 0.5rem;
        border-radius: 999px;
        letter-spacing: 0.04em;
        white-space: nowrap;
    }
    .kpi-sub {
        font-size: 0.74rem;
        color: #64748b;
        margin-top: 0.28rem;
        font-weight: 500;
    }

    /* Glass Border & Soft Hover Glow on Streamlit Bordered Containers */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(15, 23, 42, 0.62) !important;
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(148, 163, 184, 0.18) !important;
        border-radius: 14px !important;
        box-shadow: 0 8px 28px rgba(0, 0, 0, 0.26);
        transition: border-color 0.25s ease, box-shadow 0.25s ease;
    }
    [data-testid="stVerticalBlockBorderWrapper"]:hover {
        border-color: rgba(56, 189, 248, 0.36) !important;
        box-shadow: 0 10px 32px rgba(14, 165, 233, 0.1);
    }

    /* Native Metric Cards (Tabs 2, 3, 4) */
    [data-testid="stMetric"] {
        background: rgba(15, 23, 42, 0.7);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 12px;
        padding: 0.85rem 1.05rem;
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.18);
        transition: border-color 0.2s ease;
    }
    [data-testid="stMetric"]:hover {
        border-color: rgba(56, 189, 248, 0.38);
    }
    [data-testid="stMetricLabel"] {
        color: #94a3b8 !important;
        font-weight: 600 !important;
        font-size: 0.8rem !important;
    }
    [data-testid="stMetricValue"] {
        color: #f8fafc !important;
        font-weight: 700 !important;
        font-variant-numeric: tabular-nums;
    }

    /* Sleek Pill Preset Buttons & Primary Action Buttons */
    .stButton > button {
        border-radius: 999px !important;
        background: rgba(30, 41, 59, 0.72) !important;
        border: 1px solid rgba(148, 163, 184, 0.22) !important;
        color: #e2e8f0 !important;
        font-weight: 600 !important;
        font-size: 0.82rem !important;
        padding: 0.42rem 0.9rem !important;
        transition: all 0.2s ease !important;
    }
    .stButton > button:hover {
        border-color: #38bdf8 !important;
        background: rgba(14, 165, 233, 0.18) !important;
        color: #ffffff !important;
        box-shadow: 0 0 18px rgba(56, 189, 248, 0.22) !important;
        transform: translateY(-1px);
    }
    .stDownloadButton > button[kind="primary"],
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #0284c7, #0ea5e9) !important;
        border: 1px solid #38bdf8 !important;
        color: #ffffff !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        box-shadow: 0 4px 16px rgba(14, 165, 233, 0.28) !important;
    }
    .stDownloadButton > button[kind="secondary"] {
        border-radius: 10px !important;
        background: rgba(30, 41, 59, 0.75) !important;
        border: 1px solid rgba(148, 163, 184, 0.24) !important;
        color: #e2e8f0 !important;
        font-weight: 600 !important;
    }
    .stDownloadButton > button[kind="secondary"]:hover {
        border-color: #38bdf8 !important;
        color: #38bdf8 !important;
    }

    /* Electric Cyan Sliders */
    [data-testid="stSlider"] [role="slider"] {
        background-color: #38bdf8 !important;
        border: 2px solid #e0f2fe !important;
        box-shadow: 0 0 10px rgba(56, 189, 248, 0.65) !important;
        width: 16px !important;
        height: 16px !important;
    }
    [data-testid="stSlider"] [role="slider"]:hover,
    [data-testid="stSlider"] [role="slider"]:focus {
        box-shadow: 0 0 0 5px rgba(56, 189, 248, 0.22), 0 0 14px rgba(56, 189, 248, 0.85) !important;
    }
    [data-testid="stSlider"] [data-testid="stThumbValue"] {
        color: #38bdf8 !important;
        font-weight: 700 !important;
        font-size: 0.8rem !important;
    }
    [data-testid="stSlider"] label p {
        font-size: 0.84rem !important;
        font-weight: 600 !important;
        color: #cbd5e1 !important;
    }

    /* Glowing Prediction Status Card & Action Callout */
    .pred-card {
        border-radius: 14px;
        padding: 1rem 1.2rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 1rem;
        margin-bottom: 0.7rem;
    }
    .pred-card-danger {
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.18) 0%, rgba(127, 29, 29, 0.25) 100%);
        border: 1px solid rgba(239, 68, 68, 0.55);
        box-shadow: 0 0 28px rgba(239, 68, 68, 0.2), inset 0 1px 0 rgba(255, 255, 255, 0.08);
    }
    .pred-card-optimal {
        background: linear-gradient(135deg, rgba(34, 197, 94, 0.15) 0%, rgba(20, 83, 45, 0.22) 100%);
        border: 1px solid rgba(34, 197, 94, 0.48);
        box-shadow: 0 0 26px rgba(34, 197, 94, 0.16), inset 0 1px 0 rgba(255, 255, 255, 0.08);
    }
    .pred-tag {
        font-size: 0.7rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.09em;
        opacity: 0.85;
        margin-bottom: 0.15rem;
    }
    .pred-headline {
        font-size: 1.22rem;
        font-weight: 800;
        letter-spacing: -0.01em;
        margin: 0;
    }
    .pred-prob-box {
        text-align: right;
        flex-shrink: 0;
    }
    .pred-prob-value {
        font-size: 1.75rem;
        font-weight: 800;
        line-height: 1.05;
        font-variant-numeric: tabular-nums;
    }
    .pred-prob-label {
        font-size: 0.7rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94a3b8;
        margin-top: 0.15rem;
    }

    .action-box {
        background: rgba(15, 23, 42, 0.75);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-left: 4px solid #38bdf8;
        border-radius: 10px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.5rem;
        font-size: 0.86rem;
        line-height: 1.45;
        color: #e2e8f0;
    }
    .action-box-danger {
        border-left-color: #ef4444;
        background: rgba(127, 29, 29, 0.16);
    }
    .action-box-optimal {
        border-left-color: #22c55e;
        background: rgba(20, 83, 45, 0.14);
    }

    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0b1120 0%, #090d16 100%) !important;
        border-right: 1px solid rgba(148, 163, 184, 0.15);
    }
    .sidebar-brand {
        padding: 0.4rem 0 0.9rem 0;
        border-bottom: 1px solid rgba(148, 163, 184, 0.15);
        margin-bottom: 0.9rem;
    }
    .sidebar-card {
        background: rgba(15, 23, 42, 0.75);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 12px;
        padding: 0.85rem 0.95rem;
        margin-bottom: 0.75rem;
        transition: border-color 0.2s ease;
    }
    .sidebar-card:hover {
        border-color: rgba(56, 189, 248, 0.35);
    }
    .sidebar-card-label {
        font-size: 0.7rem;
        color: #64748b;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 0.25rem;
    }

    /* Expander & File Uploader Dark Polish */
    [data-testid="stExpander"] {
        background: rgba(15, 23, 42, 0.62) !important;
        border: 1px solid rgba(148, 163, 184, 0.18) !important;
        border-radius: 12px !important;
    }
    [data-testid="stFileUploaderDropzone"] {
        background: rgba(15, 23, 42, 0.55) !important;
        border: 1px dashed rgba(56, 189, 248, 0.38) !important;
        border-radius: 12px !important;
    }

    /* Section micro-headers */
    .panel-title {
        font-size: 0.98rem;
        font-weight: 700;
        color: #f8fafc;
        margin: 0 0 0.55rem 0;
        letter-spacing: -0.01em;
    }
    .preset-label {
        font-size: 0.76rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #94a3b8;
        margin-bottom: 0.4rem;
    }
</style>
""", unsafe_allow_html=True)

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
        return "✅ <b>Recommended Action:</b> Machine is operating within normal parameters. Continue routine scheduled monitoring."
    reasons = []
    if tool_wear >= 190:
        reasons.append("Schedule immediate <b>cutting tool replacement</b> (excessive wear detected).")
    if torque >= 55:
        reasons.append("Inspect <b>spindle load, bearings, and lubrication</b> (high torque stress).")
    if (proc_temp - air_temp) < 8.6 and rot_speed < 1380:
        reasons.append("Check <b>cooling & heat dissipation unit</b> (thermal risk).")
    if not reasons:
        reasons.append("Run a <b>preventive diagnostic inspection</b> before the next production cycle.")
    return "🛠️ <b>Recommended Action:</b> " + " ".join(reasons)

def style_plotly(fig, height=340, margin=None):
    fig.update_layout(
        height=height,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family='Inter, sans-serif', color='#cbd5e1', size=12),
        title_font=dict(family='Inter, sans-serif', color='#f8fafc', size=14),
        margin=margin or dict(l=16, r=16, t=38, b=16),
        legend=dict(bgcolor='rgba(0,0,0,0)', font=dict(color='#cbd5e1'))
    )
    fig.update_xaxes(gridcolor='rgba(148,163,184,0.1)', zerolinecolor='rgba(148,163,184,0.15)')
    fig.update_yaxes(gridcolor='rgba(148,163,184,0.1)', zerolinecolor='rgba(148,163,184,0.15)')
    return fig

def build_kpi_strip_html(prob, air_temp, proc_temp, rot_speed, torque):
    """Build the 4 glowing KPI cards for Tab 1 with dynamic green/amber/red coding."""
    palette = {
        'green': ('kpi-green', '#4ade80', 'rgba(34, 197, 94, 0.16)'),
        'amber': ('kpi-amber', '#fbbf24', 'rgba(245, 158, 11, 0.16)'),
        'red':   ('kpi-red',   '#f87171', 'rgba(239, 68, 68, 0.18)'),
    }

    health_score = (1.0 - prob) * 100.0
    if health_score >= 70:
        h_tone, h_badge = 'green', 'HEALTHY'
    elif health_score >= 50:
        h_tone, h_badge = 'amber', 'DEGRADED'
    else:
        h_tone, h_badge = 'red', 'CRITICAL'

    thermal_delta = proc_temp - air_temp
    if thermal_delta < 8.0:
        t_tone, t_badge = 'red', 'LOW ΔT RISK'
    elif thermal_delta < 8.8:
        t_tone, t_badge = 'amber', 'WATCH'
    else:
        t_tone, t_badge = 'green', 'OPTIMAL ΔT'

    power_proxy = torque * rot_speed
    power_kw = power_proxy * (2.0 * np.pi / 60.0) / 1000.0
    if power_proxy > 85000 or power_proxy < 34000:
        p_tone, p_badge = 'red', 'OVERLOAD' if power_proxy > 85000 else 'UNDERLOAD'
    elif power_proxy > 70000:
        p_tone, p_badge = 'amber', 'ELEVATED'
    else:
        p_tone, p_badge = 'green', 'NOMINAL'

    if prob >= 0.50:
        r_tone, r_label, r_badge = 'red', 'HIGH', 'ACTION REQ'
    elif prob >= 0.25:
        r_tone, r_label, r_badge = 'amber', 'MEDIUM', 'MONITOR'
    else:
        r_tone, r_label, r_badge = 'green', 'LOW', 'SAFE'

    cards = [
        ("Health Score", f"{health_score:.1f}%", h_badge, h_tone, "Inverse failure likelihood"),
        ("Thermal Delta (ΔT)", f"{thermal_delta:.1f} K", t_badge, t_tone, "Process − Air Temperature"),
        ("Power Load Proxy", f"{power_proxy:,.0f}", p_badge, p_tone, f"Torque × RPM (~{power_kw:.2f} kW)"),
        ("Risk Level", r_label, r_badge, r_tone, f"Failure probability: {prob:.1%}"),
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

# Initialize session state for live sliders & preset buttons
DEFAULT_INPUTS = {
    "air_temp": 300.0,
    "proc_temp": 310.0,
    "rot_speed": 1500,
    "torque": 40.0,
    "tool_wear": 100,
    "prod_type": "M",
}
for _k, _v in DEFAULT_INPUTS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

# ---------------------------------------------------------
# 4. SIDEBAR (Clean SenseMaint AI Branding)
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("""
<div class="sidebar-brand">
    <div style="font-size:1.25rem; font-weight:800; color:#f8fafc; letter-spacing:-0.02em;">⚙️ SenseMaint AI</div>
    <div style="font-size:0.78rem; color:#94a3b8; margin-top:2px;">Industrial IoT Predictive Maintenance</div>
</div>
<div class="sidebar-card">
    <div class="sidebar-card-label">Active Model</div>
    <div style="font-size:1.05rem; color:#38bdf8; font-weight:700;">Random Forest Classifier</div>
    <div style="font-size:0.8rem; color:#cbd5e1; margin-top:4px;">F1: <b>0.634</b> &nbsp;•&nbsp; ROC-AUC: <b>0.979</b></div>
</div>
<div class="sidebar-card">
    <div class="sidebar-card-label">Telemetry Dataset</div>
    <div style="font-size:0.95rem; color:#f8fafc; font-weight:600;">UCI AI4I 2020</div>
    <div style="font-size:0.78rem; color:#94a3b8; margin-top:4px;">10,000 sensor logs • 6 features • 3.4% failure rate</div>
</div>
<div class="sidebar-card">
    <div class="sidebar-card-label">Pipeline Architecture</div>
    <div style="font-size:0.78rem; color:#cbd5e1; margin-top:4px; line-height:1.5;">
        StandardScaler • SMOTE Balancing • Scikit-learn • XGBoost • SHAP • Plotly
    </div>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 5. MAIN DASHBOARD
# ---------------------------------------------------------
def main():
    # Glassmorphic Hero Header + Live Status Pill
    st.markdown("""
<div class="hero-glass">
    <div>
        <div class="hero-brand-eyebrow">SenseMaint AI • Industrial Telemetry Suite</div>
        <div class="hero-title">Predictive Maintenance Command Center</div>
        <div class="hero-subtitle">Real-time equipment health scoring, anomaly risk diagnostics &amp; batch failure forecasting</div>
    </div>
    <div class="hero-right">
        <div class="status-pill">
            <span class="pulse-dot"></span>
            SYSTEM ONLINE
        </div>
        <div class="hero-pills">
            <span class="hero-pill">ROC-AUC:<span>0.979</span></span>
            <span class="hero-pill">Dataset:<span>10,000 Logs</span></span>
            <span class="hero-pill">Model:<span>Random Forest</span></span>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🔮 Live Prediction",
        "📂 Batch Prediction",
        "📊 Model Performance",
        "📈 Data Explorer",
        "ℹ️ About"
    ])

    # ==================== TAB 1: LIVE PREDICTION ====================
    with tab1:
        # Compute real-time telemetry state before rendering the top KPI strip
        cur_air_temp = float(st.session_state.air_temp)
        cur_proc_temp = float(st.session_state.proc_temp)
        cur_rot_speed = int(st.session_state.rot_speed)
        cur_torque = float(st.session_state.torque)
        cur_tool_wear = int(st.session_state.tool_wear)
        cur_prod_type = str(st.session_state.prod_type)

        features = pd.DataFrame([{
            'Air temperature [K]': cur_air_temp,
            'Process temperature [K]': cur_proc_temp,
            'Rotational speed [rpm]': cur_rot_speed,
            'Torque [Nm]': cur_torque,
            'Tool wear [min]': cur_tool_wear,
            'Type': TYPE_MAP[cur_prod_type]
        }])
        pred, prob = predict_failure(features)

        # 4 Glowing Real-Time KPI Cards right above the controls
        st.markdown(
            build_kpi_strip_html(prob, cur_air_temp, cur_proc_temp, cur_rot_speed, cur_torque),
            unsafe_allow_html=True
        )

        # 1-Click Scenario Pill Controls
        st.markdown('<div class="preset-label">Quick Test Scenarios • 1-Click Presets</div>', unsafe_allow_html=True)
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
                st.markdown('<div class="panel-title">🎛️ Live Sensor Telemetry Controls</div>', unsafe_allow_html=True)

                st.slider(
                    "Air Temperature [K]",
                    min_value=295.0, max_value=305.0, step=0.1,
                    key="air_temp",
                    help="Ambient air temperature in Kelvin"
                )
                st.slider(
                    "Process Temperature [K]",
                    min_value=305.0, max_value=315.0, step=0.1,
                    key="proc_temp",
                    help="Process temperature in Kelvin"
                )
                st.slider(
                    "Rotational Speed [rpm]",
                    min_value=1100, max_value=2900, step=10,
                    key="rot_speed",
                    help="Rotational speed in revolutions per minute"
                )
                st.slider(
                    "Torque [Nm]",
                    min_value=3.0, max_value=80.0, step=0.5,
                    key="torque",
                    help="Torque in Newton meters"
                )
                st.slider(
                    "Tool Wear [min]",
                    min_value=0, max_value=250, step=5,
                    key="tool_wear",
                    help="Tool wear in minutes"
                )
                st.selectbox(
                    "Product Quality Variant",
                    options=['L', 'M', 'H'],
                    key="prod_type",
                    help="Product quality variant: L=Low, M=Medium, H=High"
                )
                st.caption("⚡ Telemetry KPIs and Random Forest risk scoring update live on change.")

        with col2:
            with st.container(border=True):
                st.markdown('<div class="panel-title">📌 Diagnostic Prediction Result</div>', unsafe_allow_html=True)

                if pred:
                    card_cls = "pred-card-danger"
                    tag_text = "Alert • Critical Threshold Exceeded"
                    headline = "⚠️ FAILURE PREDICTED"
                    accent_color = "#f87171"
                    action_cls = "action-box-danger"
                else:
                    card_cls = "pred-card-optimal"
                    tag_text = "Status • Within Safe Envelope"
                    headline = "✅ SYSTEM OPTIMAL"
                    accent_color = "#4ade80"
                    action_cls = "action-box-optimal"

                st.markdown(f"""
<div class="pred-card {card_cls}">
    <div>
        <div class="pred-tag" style="color:{accent_color};">{tag_text}</div>
        <div class="pred-headline" style="color:#f8fafc;">{headline}</div>
    </div>
    <div class="pred-prob-box">
        <div class="pred-prob-value" style="color:{accent_color};">{prob:.1%}</div>
        <div class="pred-prob-label">Failure Probability</div>
    </div>
</div>
""", unsafe_allow_html=True)

                action_text = get_maintenance_action(
                    pred, cur_torque, cur_tool_wear, cur_air_temp, cur_proc_temp, cur_rot_speed
                )
                st.markdown(f'<div class="action-box {action_cls}">{action_text}</div>', unsafe_allow_html=True)

                gauge_color = "#ef4444" if prob >= 0.50 else ("#f59e0b" if prob >= 0.25 else "#22c55e")
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=prob * 100,
                    number={'suffix': '%', 'valueformat': '.1f', 'font': {'size': 34, 'color': '#f8fafc', 'family': 'Inter'}},
                    domain={'x': [0, 1], 'y': [0, 1]},
                    title={'text': "Failure Risk Score", 'font': {'color': '#94a3b8', 'size': 13, 'family': 'Inter'}},
                    gauge={
                        'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': '#475569', 'tickfont': {'color': '#64748b', 'size': 10}},
                        'bar': {'color': gauge_color, 'thickness': 0.72},
                        'bgcolor': "rgba(15, 23, 42, 0.75)",
                        'borderwidth': 1,
                        'bordercolor': "rgba(148, 163, 184, 0.16)",
                        'steps': [
                            {'range': [0, 25], 'color': "rgba(34, 197, 94, 0.14)"},
                            {'range': [25, 50], 'color': "rgba(245, 158, 11, 0.14)"},
                            {'range': [50, 100], 'color': "rgba(239, 68, 68, 0.18)"}
                        ],
                        'threshold': {
                            'line': {'color': "#f8fafc", 'width': 2.5},
                            'thickness': 0.8,
                            'value': 50
                        }
                    }
                ))
                fig = style_plotly(fig, height=210, margin=dict(l=24, r=24, t=34, b=8))
                st.plotly_chart(fig, use_container_width=True, config=PLOTLY_CONFIG)

                st.markdown('<div class="panel-title" style="font-size:0.86rem; color:#94a3b8; margin-top:0.2rem;">Normalized Feature Stress Profile</div>', unsafe_allow_html=True)
                feature_importance = {
                    'Tool Wear': cur_tool_wear / 250,
                    'Torque': cur_torque / 80,
                    'Process Temp': (cur_proc_temp - 305) / 10,
                    'Air Temp': (cur_air_temp - 295) / 10,
                    'Rotational Speed': (cur_rot_speed - 1100) / 1800,
                    'Product Type': TYPE_MAP[cur_prod_type] / 2
                }
                imp_df = pd.DataFrame(
                    list(feature_importance.items()),
                    columns=['Feature', 'Normalized Value']
                ).sort_values('Normalized Value', ascending=True)

                bar_colors = [
                    '#ef4444' if v >= 0.75 else ('#f59e0b' if v >= 0.50 else '#38bdf8')
                    for v in imp_df['Normalized Value']
                ]
                fig_bar = go.Figure(go.Bar(
                    x=imp_df['Normalized Value'],
                    y=imp_df['Feature'],
                    orientation='h',
                    marker=dict(color=bar_colors, line=dict(width=0)),
                    text=[f"{v:.0%}" for v in imp_df['Normalized Value']],
                    textposition='outside',
                    textfont=dict(color='#cbd5e1', size=11, family='Inter'),
                    hovertemplate='<b>%{y}</b>: %{x:.1%}<extra></extra>'
                ))
                fig_bar = style_plotly(fig_bar, height=205, margin=dict(l=10, r=36, t=6, b=6))
                fig_bar.update_layout(
                    showlegend=False,
                    barcornerradius=6,
                    xaxis=dict(range=[0, 1.18], showticklabels=False, showgrid=False, title=None),
                    yaxis=dict(showgrid=False, title=None, tickfont=dict(color='#e2e8f0', size=11))
                )
                st.plotly_chart(fig_bar, use_container_width=True, config=PLOTLY_CONFIG)

    # ==================== TAB 2: BATCH PREDICTION ====================
    with tab2:
        st.markdown('<div class="panel-title" style="font-size:1.15rem;">📂 Batch CSV Failure Prediction</div>', unsafe_allow_html=True)
        st.caption("Upload a CSV file containing machine sensor logs to run vectorized Random Forest failure diagnostics across your fleet.")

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
                    m1.metric("Machines Analyzed", f"{total_machines:,}")
                    m2.metric("High-Risk Failures", f"{at_risk:,}", delta=f"{(at_risk/total_machines*100):.1f}%" if total_machines else "0%", delta_color="inverse")
                    m3.metric("Healthy Machines", f"{total_machines - at_risk:,}")

                    st.write("")
                    with st.container(border=True):
                        st.markdown('<div class="panel-title">Prediction Results</div>', unsafe_allow_html=True)
                        styled_batch = result_df.style.map(
                            lambda v: 'background-color: rgba(239, 68, 68, 0.25); color: #fca5a5; font-weight: 700;'
                            if v == 'Failure'
                            else 'background-color: rgba(34, 197, 94, 0.16); color: #86efac; font-weight: 600;',
                            subset=['Predicted_Failure']
                        ).format({'Failure_Probability (%)': '{:.2f}%'})
                        st.dataframe(styled_batch, use_container_width=True)
                        st.download_button(
                            label="⬇️ Download Prediction Report (CSV)",
                            data=result_df.to_csv(index=False).encode('utf-8'),
                            file_name="batch_prediction_results.csv",
                            mime="text/csv",
                            type="primary"
                        )
            except Exception as e:
                st.error(f"Error processing file: {e}")

    # ==================== TAB 3: MODEL PERFORMANCE ====================
    with tab3:
        st.markdown('<div class="panel-title" style="font-size:1.15rem;">📊 Model Performance Comparison</div>', unsafe_allow_html=True)

        best_idx = metrics_df['F1_Score'].idxmax()
        best_model = metrics_df.loc[best_idx, 'Model']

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
                    barmode='group', title="Test Set Metrics Comparison",
                    color_discrete_sequence=['#38bdf8', '#22c55e', '#f59e0b', '#a855f7']
                )
                fig = style_plotly(fig, height=360)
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

                fig_cv = go.Figure()
                fig_cv.add_trace(go.Bar(
                    name='F1-Score', x=cv_data['Model'], y=cv_data['F1_Mean'],
                    error_y=dict(type='data', array=cv_data['F1_Std'], color='#94a3b8'),
                    marker_color='#22c55e'
                ))
                fig_cv.add_trace(go.Bar(
                    name='Recall', x=cv_data['Model'], y=cv_data['Recall_Mean'],
                    error_y=dict(type='data', array=cv_data['Recall_Std'], color='#94a3b8'),
                    marker_color='#38bdf8'
                ))
                fig_cv = style_plotly(fig_cv, height=360)
                fig_cv.update_layout(barmode='group', title="5-Fold Cross-Validation", yaxis_title="Score", barcornerradius=4)
                st.plotly_chart(fig_cv, use_container_width=True, config=PLOTLY_CONFIG)

        with st.container(border=True):
            st.markdown('<div class="panel-title">Confusion Matrix (Best Model: Random Forest)</div>', unsafe_allow_html=True)
            cm = np.array([[1894, 38], [16, 52]])
            fig_cm = px.imshow(
                cm, text_auto=True, aspect="auto",
                labels=dict(x="Predicted", y="Actual", color="Count"),
                x=['No Failure', 'Failure'], y=['No Failure', 'Failure'],
                color_continuous_scale=[[0, '#0f172a'], [0.5, '#0284c7'], [1, '#38bdf8']]
            )
            fig_cm = style_plotly(fig_cm, height=300)
            st.plotly_chart(fig_cm, use_container_width=True, config=PLOTLY_CONFIG)

        with st.container(border=True):
            st.markdown('<div class="panel-title">Detailed Metrics Table</div>', unsafe_allow_html=True)
            st.dataframe(metrics_df.style.format({
                'F1_Score': '{:.3f}', 'Recall': '{:.3f}',
                'Precision': '{:.3f}', 'ROC_AUC': '{:.3f}'
            }).highlight_max(
                subset=['F1_Score', 'Recall', 'Precision', 'ROC_AUC'],
                axis=0,
                props='background-color: #0ea5e9; color: #ffffff;'
            ), use_container_width=True)

    # ==================== TAB 4: DATA EXPLORER ====================
    with tab4:
        st.markdown('<div class="panel-title" style="font-size:1.15rem;">📈 Dataset Explorer</div>', unsafe_allow_html=True)

        d1, d2, d3 = st.columns(3)
        d1.metric("Total Samples", f"{len(df):,}")
        d2.metric("Failure Rate", f"{df['Machine failure'].mean():.2%}")
        d3.metric("Input Features", "6 (excl. leakage cols)")

        st.write("")
        col1, col2 = st.columns(2, gap="medium")

        with col1:
            with st.container(border=True):
                fig_dist = px.histogram(
                    df, x='Air temperature [K]', color='Machine failure',
                    nbins=30, title="Air Temperature Distribution by Failure",
                    color_discrete_map={0: '#22c55e', 1: '#ef4444'}
                )
                st.plotly_chart(style_plotly(fig_dist, 320), use_container_width=True, config=PLOTLY_CONFIG)

            with st.container(border=True):
                fig_type = px.histogram(
                    df, x='Type', color='Machine failure',
                    barmode='group', title="Failures by Product Type",
                    color_discrete_map={0: '#22c55e', 1: '#ef4444'}
                )
                fig_type.update_layout(barcornerradius=4)
                st.plotly_chart(style_plotly(fig_type, 320), use_container_width=True, config=PLOTLY_CONFIG)

        with col2:
            with st.container(border=True):
                fig_tool = px.box(
                    df, x='Machine failure', y='Tool wear [min]',
                    title="Tool Wear by Failure State",
                    color='Machine failure',
                    color_discrete_map={0: '#22c55e', 1: '#ef4444'}
                )
                st.plotly_chart(style_plotly(fig_tool, 320), use_container_width=True, config=PLOTLY_CONFIG)

            with st.container(border=True):
                fig_torque = px.box(
                    df, x='Machine failure', y='Torque [Nm]',
                    title="Torque by Failure State",
                    color='Machine failure',
                    color_discrete_map={0: '#22c55e', 1: '#ef4444'}
                )
                st.plotly_chart(style_plotly(fig_torque, 320), use_container_width=True, config=PLOTLY_CONFIG)

        with st.container(border=True):
            numeric_cols = [
                'Air temperature [K]', 'Process temperature [K]',
                'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]'
            ]
            corr = df[numeric_cols + ['Machine failure']].corr()
            fig_corr = px.imshow(
                corr, text_auto='.2f', aspect="auto",
                color_continuous_scale='RdBu_r', zmin=-1, zmax=1,
                title="Feature Correlation Matrix"
            )
            st.plotly_chart(style_plotly(fig_corr, 380), use_container_width=True, config=PLOTLY_CONFIG)

        with st.expander("View Raw Data Sample (Top 20 Rows)"):
            st.dataframe(df.head(20), use_container_width=True)

    # ==================== TAB 5: ABOUT ====================
    with tab5:
        st.markdown('<div class="panel-title" style="font-size:1.15rem;">ℹ️ About SenseMaint AI</div>', unsafe_allow_html=True)

        with st.container(border=True):
            st.markdown("""
### Predictive Maintenance for Industrial Machines

**Objective**: Predict industrial machine failures early from real-time sensor readings to reduce unplanned downtime and maintenance costs.

**Dataset**: UCI AI4I 2020 Predictive Maintenance Dataset (10,000 samples)

**Features Used**:
- Air Temperature [K]
- Process Temperature [K]
- Rotational Speed [rpm]
- Torque [Nm]
- Tool Wear [min]
- Product Type (L / M / H)

**Data Leakage Prevention** *(excluded auxiliary failure flags)*:
- TWF (Tool Wear Failure), HDF (Heat Dissipation Failure), PWF (Power Failure), OSF (Overstrain Failure), RNF (Random Failure)

**Class Imbalance Handling**: SMOTE + Class Weights (3.4% failure rate)

**Explainability**: SHAP (SHapley Additive exPlanations)
""")

        with st.container(border=True):
            st.markdown("### Model Benchmark Results")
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
### Key Capabilities
- **Real-Time Risk Scoring** with live KPIs, interactive gauge & 1-click scenarios
- **Actionable Alerts** suggesting targeted maintenance actions
- **Batch CSV Diagnostics** with downloadable prediction reports
- **Model Explainability** via normalized stress profiles & SHAP
""")
        with c2:
            with st.container(border=True):
                st.markdown("""
### Technical Stack
- **ML & Data**: Python, scikit-learn, XGBoost, imbalanced-learn, SHAP
- **Visualization**: Plotly, Pandas, NumPy
- **Deployment**: Streamlit Community Cloud
- **Data Source**: UCI Machine Learning Repository (CC BY 4.0)
""")

        st.markdown("---")
        st.caption("SenseMaint AI • Industrial Predictive Maintenance Analytics")

if __name__ == "__main__":
    main()
