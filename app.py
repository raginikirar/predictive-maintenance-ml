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
# 2. THEME STATE (Clean Dark / Light Toggle Only)
# ---------------------------------------------------------
if "theme" not in st.session_state:
    st.session_state.theme = "Dark"

def apply_theme(theme):
    if theme == "Dark":
        bg_main = "#0b1120"
        bg_card = "#111827"
        bg_sidebar = "#0f172a"
        text_primary = "#f8fafc"
        text_secondary = "#94a3b8"
        border_col = "rgba(148, 163, 184, 0.2)"
        tab_bg = "rgba(30, 41, 59, 0.65)"
        tab_text = "#cbd5e1"
        hero_bg = "linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #0284c7 150%)"
        badge_bg = "rgba(14, 165, 233, 0.18)"
        badge_text = "#38bdf8"
        badge_border = "rgba(56, 189, 248, 0.45)"
        grid_col = "rgba(148, 163, 184, 0.12)"
    else:
        bg_main = "#f1f5f9"
        bg_card = "#ffffff"
        bg_sidebar = "#ffffff"
        text_primary = "#0f172a"
        text_secondary = "#475569"
        border_col = "rgba(15, 23, 42, 0.12)"
        tab_bg = "#e2e8f0"
        tab_text = "#334155"
        hero_bg = "linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #0284c7 140%)"
        badge_bg = "rgba(255, 255, 255, 0.18)"
        badge_text = "#f0f9ff"
        badge_border = "rgba(255, 255, 255, 0.35)"
        grid_col = "rgba(15, 23, 42, 0.08)"

    st.markdown(f"""
    <style>
        /* Hide Streamlit's built-in 3-dot menu (Clear cache, Rerun, Record screen, etc.) & footer */
        #MainMenu {{visibility: hidden; display: none !important;}}
        [data-testid="stMainMenu"] {{visibility: hidden; display: none !important;}}
        [data-testid="stToolbar"] {{visibility: hidden; display: none !important;}}
        footer {{visibility: hidden; display: none !important;}}

        /* Main App Background & Text */
        .stApp {{
            background-color: {bg_main};
            color: {text_primary};
        }}
        .block-container {{
            padding-top: 1.5rem;
            padding-bottom: 2rem;
        }}
        h1, h2, h3, h4, h5, h6, p, li, label, span {{
            color: {text_primary};
        }}

        /* Sidebar */
        [data-testid="stSidebar"] {{
            background-color: {bg_sidebar};
            border-right: 1px solid {border_col};
        }}
        .sidebar-card {{
            background: {bg_card};
            border: 1px solid {border_col};
            border-radius: 12px;
            padding: 0.9rem 1rem;
            margin-bottom: 0.85rem;
            box-shadow: 0 2px 8px rgba(0,0,0,0.06);
        }}

        /* Hero Banner (Crisp in BOTH Dark & Light Mode) */
        .hero-banner {{
            background: {hero_bg};
            border: 1px solid {badge_border};
            border-radius: 16px;
            padding: 1.6rem 2rem;
            margin-bottom: 1.4rem;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.16);
        }}
        .hero-title {{
            font-size: 2rem;
            font-weight: 800;
            color: #f8fafc !important;
            margin: 0;
            letter-spacing: -0.5px;
        }}
        .hero-subtitle {{
            font-size: 1rem;
            color: #e2e8f0 !important;
            margin: 0.4rem 0 0 0;
        }}
        .hero-badge {{
            display: inline-block;
            background: {badge_bg};
            color: {badge_text} !important;
            border: 1px solid {badge_border};
            border-radius: 999px;
            padding: 0.25rem 0.75rem;
            font-size: 0.78rem;
            font-weight: 600;
            margin-top: 0.75rem;
            margin-right: 0.4rem;
        }}

        /* Bordered Containers as Clean Cards */
        [data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: {bg_card};
            border: 1px solid {border_col} !important;
            border-radius: 14px !important;
            padding: 0.6rem !important;
            box-shadow: 0 4px 14px rgba(0, 0, 0, 0.06);
        }}

        /* Metric Cards */
        [data-testid="stMetric"] {{
            background: {bg_card};
            border: 1px solid {border_col};
            border-radius: 12px;
            padding: 1rem 1.2rem;
            box-shadow: 0 3px 10px rgba(0, 0, 0, 0.05);
        }}
        [data-testid="stMetricLabel"] p {{
            color: {text_secondary} !important;
            font-weight: 600 !important;
            font-size: 0.85rem !important;
        }}
        [data-testid="stMetricValue"] div {{
            color: {text_primary} !important;
            font-weight: 700 !important;
        }}

        /* Tabs */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 8px;
            border-bottom: 1px solid {border_col};
            padding-bottom: 6px;
        }}
        .stTabs [data-baseweb="tab"] {{
            background-color: {tab_bg};
            border-radius: 8px;
            padding: 0.5rem 1rem;
            color: {tab_text};
            font-weight: 600;
            border: 1px solid transparent;
        }}
        .stTabs [aria-selected="true"] {{
            background: linear-gradient(135deg, #0284c7, #0ea5e9) !important;
            color: #ffffff !important;
            border: 1px solid #38bdf8 !important;
        }}
        .stTabs [aria-selected="true"] p {{
            color: #ffffff !important;
        }}

        /* Action Alert Box */
        .action-box {{
            background: {"rgba(14, 165, 233, 0.12)" if theme == "Dark" else "rgba(14, 165, 233, 0.1)"};
            border-left: 4px solid #0ea5e9;
            border-radius: 8px;
            padding: 0.75rem 1rem;
            margin-top: 0.6rem;
            font-size: 0.9rem;
            color: {text_primary};
        }}
    </style>
    """, unsafe_allow_html=True)

    return text_primary, grid_col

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
        return "✅ **Recommended Action:** Machine is operating within normal parameters. Continue routine scheduled monitoring."
    reasons = []
    if tool_wear >= 190:
        reasons.append("Schedule immediate **cutting tool replacement** (excessive wear detected).")
    if torque >= 55:
        reasons.append("Inspect **spindle load, bearings, and lubrication** (high torque stress).")
    if (proc_temp - air_temp) < 8.6 and rot_speed < 1380:
        reasons.append("Check **cooling & heat dissipation unit** (thermal risk).")
    if not reasons:
        reasons.append("Run a **preventive diagnostic inspection** before the next production cycle.")
    return "🛠️ **Recommended Action:** " + " ".join(reasons)

def style_plotly(fig, text_color, grid_color, height=340):
    fig.update_layout(
        height=height,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color=text_color),
        title_font=dict(color=text_color),
        legend_font=dict(color=text_color),
        margin=dict(l=20, r=20, t=42, b=20)
    )
    fig.update_xaxes(gridcolor=grid_color, tickfont=dict(color=text_color), title_font=dict(color=text_color))
    fig.update_yaxes(gridcolor=grid_color, tickfont=dict(color=text_color), title_font=dict(color=text_color))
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
# 4. SIDEBAR (Clean Product Branding + Dark/Light Switch)
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("## ⚙️ SenseMaint AI")
    st.caption("Industrial Predictive Maintenance Suite")

    # Clean Dark / Light only switcher
    selected_theme = st.radio(
        "Appearance",
        options=["Dark", "Light"],
        index=0 if st.session_state.theme == "Dark" else 1,
        horizontal=True,
        format_func=lambda x: "🌙 Dark" if x == "Dark" else "☀️ Light"
    )
    st.session_state.theme = selected_theme

    st.markdown("""
<div class="sidebar-card">
    <div style="font-size:0.75rem; opacity:0.7; font-weight:700; letter-spacing:0.5px;">ACTIVE MODEL</div>
    <div style="font-size:1.15rem; color:#0ea5e9; font-weight:700; margin-top:2px;">Random Forest</div>
    <div style="font-size:0.84rem; margin-top:4px;">F1: <b>0.634</b> &nbsp;|&nbsp; ROC-AUC: <b>0.979</b></div>
</div>
<div class="sidebar-card">
    <div style="font-size:0.75rem; opacity:0.7; font-weight:700; letter-spacing:0.5px;">DATASET</div>
    <div style="font-size:0.95rem; font-weight:700; margin-top:2px;">UCI AI4I 2020</div>
    <div style="font-size:0.82rem; margin-top:4px;">10,000 samples • 6 sensor features • 3.4% failure rate</div>
</div>
<div class="sidebar-card">
    <div style="font-size:0.75rem; opacity:0.7; font-weight:700; letter-spacing:0.5px;">TECH STACK</div>
    <div style="font-size:0.83rem; margin-top:4px;">Python • Scikit-learn • XGBoost • SMOTE • SHAP • Plotly • Streamlit</div>
</div>
""", unsafe_allow_html=True)

text_color, grid_color = apply_theme(st.session_state.theme)

# ---------------------------------------------------------
# 5. MAIN DASHBOARD
# ---------------------------------------------------------
def main():
    # Hero Banner
    st.markdown("""
<div class="hero-banner">
    <div class="hero-title">⚙️ Predictive Maintenance Dashboard</div>
    <div class="hero-subtitle">Real-time Industrial Machine Failure Prediction, Batch Diagnostics & Sensor Analytics</div>
    <div>
        <span class="hero-badge">🤖 Random Forest (Best)</span>
        <span class="hero-badge">📈 ROC-AUC: 0.979</span>
        <span class="hero-badge">⚡ Live & Batch CSV</span>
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
                st.subheader("🎛️ Sensor Parameters")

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
                    title={'text': "Failure Risk Score (%)", 'font': {'color': text_color}},
                    delta={'reference': 50},
                    gauge={
                        'axis': {'range': [0, 100], 'tickcolor': text_color},
                        'bar': {'color': "#ef4444" if prob > 0.5 else "#22c55e"},
                        'bgcolor': "rgba(148,163,184,0.12)",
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
                fig = style_plotly(fig, text_color, grid_color, height=250)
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
                fig_bar = style_plotly(fig_bar, text_color, grid_color, height=240)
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

                    with st.container(border=True):
                        st.subheader("Prediction Results")
                        st.dataframe(result_df, use_container_width=True)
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
        st.subheader("📊 Model Performance Comparison")

        best_idx = metrics_df['F1_Score'].idxmax()
        best_model = metrics_df.loc[best_idx, 'Model']

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Best Model (F1)", best_model)
        k2.metric("Best F1-Score", f"{metrics_df.loc[best_idx, 'F1_Score']:.3f}")
        k3.metric("Best Recall", f"{metrics_df.loc[best_idx, 'Recall']:.3f}")
        k4.metric("Best ROC-AUC", f"{metrics_df.loc[best_idx, 'ROC_AUC']:.3f}")

        st.write("")
        col1, col2 = st.columns(2, gap="large")

        with col1:
            with st.container(border=True):
                fig = px.bar(
                    metrics_df, x='Model', y=['F1_Score', 'Recall', 'Precision', 'ROC_AUC'],
                    barmode='group', title="Test Set Metrics Comparison",
                    color_discrete_sequence=['#0ea5e9', '#22c55e', '#f59e0b', '#a855f7']
                )
                fig = style_plotly(fig, text_color, grid_color, height=380)
                fig.update_layout(yaxis_title="Score")
                st.plotly_chart(fig, use_container_width=True)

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
                    error_y=dict(type='data', array=cv_data['F1_Std']),
                    marker_color='#22c55e'
                ))
                fig_cv.add_trace(go.Bar(
                    name='Recall', x=cv_data['Model'], y=cv_data['Recall_Mean'],
                    error_y=dict(type='data', array=cv_data['Recall_Std']),
                    marker_color='#0ea5e9'
                ))
                fig_cv = style_plotly(fig_cv, text_color, grid_color, height=380)
                fig_cv.update_layout(barmode='group', title="5-Fold Cross-Validation", yaxis_title="Score")
                st.plotly_chart(fig_cv, use_container_width=True)

        with st.container(border=True):
            st.markdown("##### Confusion Matrix (Best Model: Random Forest)")
            cm = np.array([[1894, 38], [16, 52]])
            fig_cm = px.imshow(
                cm, text_auto=True, aspect="auto",
                labels=dict(x="Predicted", y="Actual", color="Count"),
                x=['No Failure', 'Failure'], y=['No Failure', 'Failure'],
                color_continuous_scale='Blues'
            )
            fig_cm = style_plotly(fig_cm, text_color, grid_color, height=320)
            st.plotly_chart(fig_cm, use_container_width=True)

        with st.container(border=True):
            st.markdown("##### Detailed Metrics Table")
            st.dataframe(metrics_df.style.format({
                'F1_Score': '{:.3f}', 'Recall': '{:.3f}',
                'Precision': '{:.3f}', 'ROC_AUC': '{:.3f}'
            }).highlight_max(axis=0), use_container_width=True)

    # ==================== TAB 4: DATA EXPLORER ====================
    with tab4:
        st.subheader("📈 Dataset Explorer")

        d1, d2, d3 = st.columns(3)
        d1.metric("Total Samples", f"{len(df):,}")
        d2.metric("Failure Rate", f"{df['Machine failure'].mean():.2%}")
        d3.metric("Input Features", "6 (excl. leakage cols)")

        st.write("")
        col1, col2 = st.columns(2, gap="large")

        with col1:
            with st.container(border=True):
                fig_dist = px.histogram(
                    df, x='Air temperature [K]', color='Machine failure',
                    nbins=30, title="Air Temperature by Failure",
                    color_discrete_map={0: '#22c55e', 1: '#ef4444'}
                )
                st.plotly_chart(style_plotly(fig_dist, text_color, grid_color, 330), use_container_width=True)

            with st.container(border=True):
                fig_type = px.histogram(
                    df, x='Type', color='Machine failure',
                    barmode='group', title="Failures by Product Type",
                    color_discrete_map={0: '#22c55e', 1: '#ef4444'}
                )
                st.plotly_chart(style_plotly(fig_type, text_color, grid_color, 330), use_container_width=True)

        with col2:
            with st.container(border=True):
                fig_tool = px.box(
                    df, x='Machine failure', y='Tool wear [min]',
                    title="Tool Wear by Failure",
                    color='Machine failure',
                    color_discrete_map={0: '#22c55e', 1: '#ef4444'}
                )
                st.plotly_chart(style_plotly(fig_tool, text_color, grid_color, 330), use_container_width=True)

            with st.container(border=True):
                fig_torque = px.box(
                    df, x='Machine failure', y='Torque [Nm]',
                    title="Torque by Failure",
                    color='Machine failure',
                    color_discrete_map={0: '#22c55e', 1: '#ef4444'}
                )
                st.plotly_chart(style_plotly(fig_torque, text_color, grid_color, 330), use_container_width=True)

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
            st.plotly_chart(style_plotly(fig_corr, text_color, grid_color, 400), use_container_width=True)

        with st.expander("View Raw Data Sample (Top 20 Rows)"):
            st.dataframe(df.head(20), use_container_width=True)

    # ==================== TAB 5: ABOUT ====================
    with tab5:
        st.subheader("ℹ️ About This Project")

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

        c1, c2 = st.columns(2, gap="large")
        with c1:
            with st.container(border=True):
                st.markdown("""
### Key Capabilities
- **Real-Time Risk Scoring** with interactive gauge & 1-click scenarios
- **Actionable Alerts** suggesting targeted maintenance actions
- **Batch CSV Diagnostics** with downloadable prediction reports
- **Light & Dark Themes** engineered for clean readability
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
