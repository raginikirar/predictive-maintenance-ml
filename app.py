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
    page_title="Predictive Maintenance - Machine Failure Prediction",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------
# 2. CUSTOM CSS (Original Sleek Dark Theme + Hidden Menu)
# ---------------------------------------------------------
st.markdown("""
<style>
    /* Hide Streamlit's top-right 3-dot menu (Clear cache, Record screen, etc.) & footer */
    #MainMenu {visibility: hidden; display: none !important;}
    [data-testid="stMainMenu"] {visibility: hidden; display: none !important;}
    [data-testid="stToolbar"] {visibility: hidden; display: none !important;}
    footer {visibility: hidden; display: none !important;}

    /* Clean background spacing */
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }

    /* Hero Banner */
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #0ea5e9 150%);
        border: 1px solid rgba(56, 189, 248, 0.35);
        border-radius: 16px;
        padding: 1.6rem 2rem;
        margin-bottom: 1.4rem;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.3);
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 800;
        color: #f8fafc;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .hero-subtitle {
        font-size: 1rem;
        color: #cbd5e1;
        margin: 0.4rem 0 0 0;
    }
    .hero-badge {
        display: inline-block;
        background: rgba(14, 165, 233, 0.18);
        color: #38bdf8;
        border: 1px solid rgba(56, 189, 248, 0.45);
        border-radius: 999px;
        padding: 0.25rem 0.75rem;
        font-size: 0.78rem;
        font-weight: 600;
        margin-top: 0.75rem;
        margin-right: 0.4rem;
    }

    /* Metric Card Styling */
    [data-testid="stMetric"] {
        background: rgba(30, 41, 59, 0.75);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 12px;
        padding: 1rem 1.2rem;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15);
    }
    [data-testid="stMetricLabel"] {
        color: #94a3b8 !important;
        font-weight: 600;
        font-size: 0.85rem;
    }
    [data-testid="stMetricValue"] {
        color: #f8fafc !important;
        font-weight: 700;
    }

    /* Tab Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        border-bottom: 1px solid rgba(148, 163, 184, 0.2);
        padding-bottom: 6px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: rgba(30, 41, 59, 0.5);
        border-radius: 8px;
        padding: 0.5rem 1rem;
        color: #cbd5e1;
        font-weight: 600;
        border: 1px solid transparent;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #0284c7, #0ea5e9) !important;
        color: #ffffff !important;
        border: 1px solid #38bdf8 !important;
    }

    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        border-right: 1px solid rgba(148, 163, 184, 0.15);
    }
    .sidebar-card {
        background: rgba(30, 41, 59, 0.7);
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 12px;
        padding: 0.9rem 1rem;
        margin-bottom: 0.8rem;
    }

    /* Action Alert Box */
    .action-box {
        background: rgba(14, 165, 233, 0.12);
        border-left: 4px solid #38bdf8;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        margin-top: 0.6rem;
        font-size: 0.9rem;
        color: #e2e8f0;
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

def predict_failure(features):
    X = scaler.transform(features)
    pred = model.predict(X)[0]
    prob = model.predict_proba(X)[0][1]
    return bool(pred), prob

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

def style_plotly(fig, height=350):
    fig.update_layout(
        height=height,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#e2e8f0'),
        margin=dict(l=20, r=20, t=40, b=20)
    )
    fig.update_xaxes(gridcolor='rgba(148,163,184,0.12)')
    fig.update_yaxes(gridcolor='rgba(148,163,184,0.12)')
    return fig

# Initialize session state for preset buttons
if "air_temp" not in st.session_state:
    st.session_state.air_temp = 300.0
    st.session_state.proc_temp = 310.0
    st.session_state.rot_speed = 1500
    st.session_state.torque = 40.0
    st.session_state.tool_wear = 100
    st.session_state.prod_type = 'M'

# ---------------------------------------------------------
# 4. SIDEBAR (Clean Product Branding — No College/Team Info)
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("## ⚙️ SenseMaint AI")
    st.caption("Industrial Predictive Maintenance Suite")
    st.markdown("""
<div class="sidebar-card">
    <div style="font-size:0.8rem; color:#94a3b8; font-weight:600;">BEST MODEL</div>
    <div style="font-size:1.15rem; color:#38bdf8; font-weight:700;">Random Forest</div>
    <div style="font-size:0.85rem; color:#cbd5e1; margin-top:4px;">F1: <b>0.634</b> &nbsp;|&nbsp; ROC-AUC: <b>0.979</b></div>
</div>
<div class="sidebar-card">
    <div style="font-size:0.8rem; color:#94a3b8; font-weight:600;">DATASET</div>
    <div style="font-size:0.95rem; color:#f8fafc; font-weight:600;">UCI AI4I 2020</div>
    <div style="font-size:0.82rem; color:#cbd5e1; margin-top:4px;">10,000 samples • 6 sensor features • 3.4% failure rate</div>
</div>
<div class="sidebar-card">
    <div style="font-size:0.8rem; color:#94a3b8; font-weight:600;">TECH STACK</div>
    <div style="font-size:0.82rem; color:#cbd5e1; margin-top:4px;">Python • Scikit-learn • XGBoost • SMOTE • SHAP • Plotly</div>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 5. MAIN DASHBOARD
# ---------------------------------------------------------
def main():
    # Hero Banner
    st.markdown("""
<div class="hero-banner">
    <div class="hero-title">⚙️ Predictive Maintenance Dashboard</div>
    <div class="hero-subtitle">Industrial Machine Failure Prediction & Sensor Analytics powered by Random Forest</div>
    <div>
        <span class="hero-badge">🤖 Random Forest (Best)</span>
        <span class="hero-badge">📈 ROC-AUC: 0.979</span>
        <span class="hero-badge">⚡ Real-Time & Batch</span>
        <span class="hero-badge">🔍 SHAP Explainability</span>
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
        st.markdown("#### Quick Test Scenarios *(1-Click Presets)*")
        p1, p2, p3, _ = st.columns([1.2, 1.2, 1.2, 2.4])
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

        st.write("")
        col1, col2 = st.columns([1, 1.15], gap="large")

        with col1:
            with st.container(border=True):
                st.subheader("🎛️ Input Parameters")

                air_temp = st.slider(
                    "Air Temperature [K]",
                    min_value=295.0, max_value=305.0,
                    value=float(st.session_state.air_temp), step=0.1,
                    help="Ambient air temperature in Kelvin"
                )
                proc_temp = st.slider(
                    "Process Temperature [K]",
                    min_value=305.0, max_value=315.0,
                    value=float(st.session_state.proc_temp), step=0.1,
                    help="Process temperature in Kelvin"
                )
                rot_speed = st.slider(
                    "Rotational Speed [rpm]",
                    min_value=1100, max_value=2900,
                    value=int(st.session_state.rot_speed), step=10,
                    help="Rotational speed in revolutions per minute"
                )
                torque = st.slider(
                    "Torque [Nm]",
                    min_value=3.0, max_value=80.0,
                    value=float(st.session_state.torque), step=0.5,
                    help="Torque in Newton meters"
                )
                tool_wear = st.slider(
                    "Tool Wear [min]",
                    min_value=0, max_value=250,
                    value=int(st.session_state.tool_wear), step=5,
                    help="Tool wear in minutes"
                )
                prod_type = st.selectbox(
                    "Product Type",
                    options=['L', 'M', 'H'],
                    index=['L', 'M', 'H'].index(st.session_state.prod_type),
                    help="Product quality variant: L=Low, M=Medium, H=High"
                )

                st.caption("⚡ Prediction updates automatically as you adjust sliders.")

        with col2:
            with st.container(border=True):
                st.subheader("📌 Prediction Result")

                features = pd.DataFrame([{
                    'Air temperature [K]': air_temp,
                    'Process temperature [K]': proc_temp,
                    'Rotational speed [rpm]': rot_speed,
                    'Torque [Nm]': torque,
                    'Tool wear [min]': tool_wear,
                    'Type': TYPE_MAP[prod_type]
                }])

                pred, prob = predict_failure(features)

                r1, r2 = st.columns([1.3, 1])
                with r1:
                    if pred:
                        st.error("⚠️ **FAILURE PREDICTED**")
                    else:
                        st.success("✅ **NO FAILURE PREDICTED**")
                with r2:
                    st.metric(
                        "Failure Probability",
                        f"{prob:.1%}",
                        delta="High Risk" if pred else "Normal",
                        delta_color="inverse" if pred else "normal"
                    )

                action_text = get_maintenance_action(pred, torque, tool_wear, air_temp, proc_temp, rot_speed)
                st.markdown(f'<div class="action-box">{action_text}</div>', unsafe_allow_html=True)

                fig = go.Figure(go.Indicator(
                    mode="gauge+number+delta",
                    value=prob * 100,
                    domain={'x': [0, 1], 'y': [0, 1]},
                    title={'text': "Failure Risk Score (%)", 'font': {'color': '#e2e8f0'}},
                    delta={'reference': 50},
                    gauge={
                        'axis': {'range': [0, 100], 'tickcolor': '#94a3b8'},
                        'bar': {'color': "#ef4444" if prob > 0.5 else "#22c55e"},
                        'bgcolor': "rgba(15,23,42,0.5)",
                        'steps': [
                            {'range': [0, 30], 'color': "rgba(34, 197, 94, 0.25)"},
                            {'range': [30, 70], 'color': "rgba(234, 179, 8, 0.25)"},
                            {'range': [70, 100], 'color': "rgba(239, 68, 68, 0.3)"}
                        ],
                        'threshold': {
                            'line': {'color': "#ef4444", 'width': 4},
                            'thickness': 0.75,
                            'value': 50
                        }
                    }
                ))
                fig = style_plotly(fig, height=260)
                st.plotly_chart(fig, use_container_width=True)

                st.markdown("##### Feature Contribution (Normalized)")
                feature_importance = {
                    'Tool Wear': tool_wear / 250,
                    'Torque': torque / 80,
                    'Process Temp': (proc_temp - 305) / 10,
                    'Air Temp': (air_temp - 295) / 10,
                    'Rotational Speed': (rot_speed - 1100) / 1800,
                    'Type': TYPE_MAP[prod_type] / 2
                }
                imp_df = pd.DataFrame(list(feature_importance.items()), columns=['Feature', 'Normalized Value'])
                fig_bar = px.bar(
                    imp_df, x='Normalized Value', y='Feature', orientation='h',
                    color='Normalized Value', color_continuous_scale='RdYlGn_r'
                )
                fig_bar = style_plotly(fig_bar, height=240)
                fig_bar.update_layout(showlegend=False, coloraxis_showscale=False)
                st.plotly_chart(fig_bar, use_container_width=True)

    # ==================== TAB 2: BATCH PREDICTION ====================
    with tab2:
        st.subheader("📂 Batch CSV Failure Prediction")
        st.markdown("Upload a CSV file containing machine sensor logs to predict failures across multiple machines at once.")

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
            with
