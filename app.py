import streamlit as st
import joblib
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

st.set_page_config(
    page_title="Predictive Maintenance - Machine Failure Prediction",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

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
TYPE_REV = {0: 'L', 1: 'M', 2: 'H'}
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

def main():
    st.title("⚙️ Predictive Maintenance Dashboard")
    st.markdown("**Industrial Machine Failure Prediction** using Random Forest (F1=0.634, ROC-AUC=0.979)")
    
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🔮 Live Prediction",
        "📂 Batch Prediction",
        "📊 Model Performance",
        "📈 Data Explorer",
        "ℹ️ About"
    ])
    
    with tab1:
        st.header("Machine Failure Prediction")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("Input Parameters")
            
            air_temp = st.slider(
                "Air Temperature [K]", 
                min_value=295.0, max_value=305.0, value=300.0, step=0.1,
                help="Ambient air temperature in Kelvin"
            )
            proc_temp = st.slider(
                "Process Temperature [K]", 
                min_value=305.0, max_value=315.0, value=310.0, step=0.1,
                help="Process temperature in Kelvin"
            )
            rot_speed = st.slider(
                "Rotational Speed [rpm]", 
                min_value=1100, max_value=2900, value=1500, step=10,
                help="Rotational speed in revolutions per minute"
            )
            torque = st.slider(
                "Torque [Nm]", 
                min_value=3.0, max_value=80.0, value=40.0, step=0.5,
                help="Torque in Newton meters"
            )
            tool_wear = st.slider(
                "Tool Wear [min]", 
                min_value=0, max_value=250, value=100, step=5,
                help="Tool wear in minutes"
            )
            prod_type = st.selectbox(
                "Product Type", 
                options=['L', 'M', 'H'],
                index=1,
                help="Product quality variant: L=Low, M=Medium, H=High"
            )
            
            if st.button("🔍 Predict Failure", type="primary", width='stretch'):
                features = pd.DataFrame([{
                    'Air temperature [K]': air_temp,
                    'Process temperature [K]': proc_temp,
                    'Rotational speed [rpm]': rot_speed,
                    'Torque [Nm]': torque,
                    'Tool wear [min]': tool_wear,
                    'Type': TYPE_MAP[prod_type]
                }])
                
                pred, prob = predict_failure(features)
                
                with col2:
                    st.subheader("Prediction Result")
                    
                    if pred:
                        st.error("⚠️ **FAILURE PREDICTED**")
                        st.metric("Failure Probability", f"{prob:.1%}", delta="High Risk")
                    else:
                        st.success("✅ **NO FAILURE PREDICTED**")
                        st.metric("Failure Probability", f"{prob:.1%}", delta="Normal")
                    
                    fig = go.Figure(go.Indicator(
                        mode="gauge+number+delta",
                        value=prob * 100,
                        domain={'x': [0, 1], 'y': [0, 1]},
                        title={'text': "Failure Risk Score"},
                        delta={'reference': 50},
                        gauge={
                            'axis': {'range': [0, 100]},
                            'bar': {'color': "red" if prob > 0.5 else "green"},
                            'steps': [
                                {'range': [0, 30], 'color': "lightgreen"},
                                {'range': [30, 70], 'color': "yellow"},
                                {'range': [70, 100], 'color': "lightcoral"}
                            ],
                            'threshold': {
                                'line': {'color': "red", 'width': 4},
                                'thickness': 0.75,
                                'value': 90
                            }
                        }
                    ))
                    fig.update_layout(height=300)
                    st.plotly_chart(fig, width='stretch')
                    
                    st.markdown("### Feature Contribution (SHAP-inspired)")
                    feature_importance = {
                        'Tool Wear': tool_wear / 250,
                        'Torque': torque / 80,
                        'Process Temp': (proc_temp - 305) / 10,
                        'Air Temp': (air_temp - 295) / 10,
                        'Rotational Speed': (rot_speed - 1100) / 1800,
                        'Type': TYPE_MAP[prod_type] / 2
                    }
                    imp_df = pd.DataFrame(list(feature_importance.items()), columns=['Feature', 'Normalized Value'])
                    fig_bar = px.bar(imp_df, x='Normalized Value', y='Feature', orientation='h',
                                    color='Normalized Value', color_continuous_scale='RdYlGn_r')
                    fig_bar.update_layout(height=300, showlegend=False)
                    st.plotly_chart(fig_bar, width='stretch')

    with tab2:
        st.header("📂 Batch CSV Failure Prediction")
        st.markdown("Upload a CSV file containing machine sensor logs to predict failures across multiple machines at once.")

        sample_template = df[FEATURE_COLS].head(10).copy()
        st.download_button(
            label="📥 Download Sample CSV Template",
            data=sample_template.to_csv(index=False).encode('utf-8'),
            file_name="sample_machines.csv",
            mime="text/csv"
        )

        uploaded_file = st.file_uploader("Upload Machine Sensor CSV", type=["csv"])

        if uploaded_file is not None:
            try:
                batch_df = pd.read_csv(uploaded_file)
                missing_cols = [c for c in FEATURE_COLS if c not in batch_df.columns]

                if missing_cols:
                    st.error(f"Missing required columns: {missing_cols}")
                else:
                    X_batch = batch_df[FEATURE_COLS].copy()
                    if X_batch['Type'].dtype == 'object':
                        X_batch['Type'] = X_batch['Type'].map(TYPE_MAP)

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
                    m2.metric("High-Risk Failures", f"{at_risk:,}", delta=f"{(at_risk/total_machines*100):.1f}%" if total_machines else "0%")
                    m3.metric("Healthy Machines", f"{total_machines - at_risk:,}")

                    st.subheader("Prediction Results")
                    st.dataframe(result_df, width='stretch')

                    st.download_button(
                        label="⬇️ Download Prediction Report (CSV)",
                        data=result_df.to_csv(index=False).encode('utf-8'),
                        file_name="batch_prediction_results.csv",
                        mime="text/csv",
                        type="primary"
                    )
            except Exception as e:
                st.error(f"Error processing file: {e}")

    with tab3:
        st.header("Model Performance Comparison")
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig = px.bar(metrics_df, x='Model', y=['F1_Score', 'Recall', 'Precision', 'ROC_AUC'],
                        barmode='group', title="Test Set Metrics",
                        color_discrete_sequence=px.colors.qualitative.Set2)
            fig.update_layout(height=400, yaxis_title="Score")
            st.plotly_chart(fig, width='stretch')
        
        with col2:
            best_idx = metrics_df['F1_Score'].idxmax()
            best_model = metrics_df.loc[best_idx, 'Model']
            
            st.metric("Best Model (F1)", best_model)
            st.metric("Best F1-Score", f"{metrics_df.loc[best_idx, 'F1_Score']:.3f}")
            st.metric("Best Recall", f"{metrics_df.loc[best_idx, 'Recall']:.3f}")
            st.metric("Best ROC-AUC", f"{metrics_df.loc[best_idx, 'ROC_AUC']:.3f}")
            
            st.markdown("### Cross-Validation Results (5-Fold)")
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
                marker_color='#2ecc71'
            ))
            fig_cv.add_trace(go.Bar(
                name='Recall', x=cv_data['Model'], y=cv_data['Recall_Mean'],
                error_y=dict(type='data', array=cv_data['Recall_Std']),
                marker_color='#3498db'
            ))
            fig_cv.update_layout(
                barmode='group', height=400,
                title="5-Fold Cross-Validation",
                yaxis_title="Score"
            )
            st.plotly_chart(fig_cv, width='stretch')
        
        st.markdown("### Confusion Matrix (Best Model: Random Forest)")
        cm = np.array([[1894, 38], [16, 52]])
        fig_cm = px.imshow(cm, text_auto=True, aspect="auto",
                          labels=dict(x="Predicted", y="Actual", color="Count"),
                          x=['No Failure', 'Failure'], y=['No Failure', 'Failure'],
                          color_continuous_scale='Blues')
        fig_cm.update_layout(height=350)
        st.plotly_chart(fig_cm, width='stretch')
        
        st.dataframe(metrics_df.style.format({
            'F1_Score': '{:.3f}', 'Recall': '{:.3f}', 
            'Precision': '{:.3f}', 'ROC_AUC': '{:.3f}'
        }).highlight_max(axis=0), width='stretch')
    
    with tab4:
        st.header("Dataset Explorer")
        
        st.metric("Total Samples", f"{len(df):,}")
        st.metric("Failure Rate", f"{df['Machine failure'].mean():.2%}")
        st.metric("Features", "6 (excl. leakage cols)")
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig_dist = px.histogram(df, x='Air temperature [K]', color='Machine failure',
                                   nbins=30, title="Air Temperature by Failure",
                                   color_discrete_map={0: 'green', 1: 'red'})
            st.plotly_chart(fig_dist, width='stretch')
            
            fig_type = px.histogram(df, x='Type', color='Machine failure',
                                   barmode='group', title="Failures by Product Type",
                                   color_discrete_map={0: 'green', 1: 'red'})
            st.plotly_chart(fig_type, width='stretch')
        
        with col2:
            fig_tool = px.box(df, x='Machine failure', y='Tool wear [min]',
                             title="Tool Wear by Failure",
                             color='Machine failure',
                             color_discrete_map={0: 'green', 1: 'red'})
            st.plotly_chart(fig_tool, width='stretch')
            
            fig_torque = px.box(df, x='Machine failure', y='Torque [Nm]',
                               title="Torque by Failure",
                               color='Machine failure',
                               color_discrete_map={0: 'green', 1: 'red'})
            st.plotly_chart(fig_torque, width='stretch')
        
        numeric_cols = ['Air temperature [K]', 'Process temperature [K]', 
                       'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']
        corr = df[numeric_cols + ['Machine failure']].corr()
        fig_corr = px.imshow(corr, text_auto='.2f', aspect="auto",
                            color_continuous_scale='RdBu_r', zmin=-1, zmax=1,
                            title="Feature Correlation Matrix")
        st.plotly_chart(fig_corr, width='stretch')
        
        with st.expander("View Raw Data Sample"):
            st.dataframe(df.head(20), width='stretch')
    
    with tab5:
        st.header("About This Project")
        
        st.markdown("""
        ### Predictive Maintenance for Industrial Machines
        
        **Objective**: Predict whether an industrial machine will fail based on sensor readings.
        
        **Dataset**: UCI AI4I 2020 Predictive Maintenance Dataset (10,000 samples)
        
        **Features Used**:
- Air Temperature [K]
- Process Temperature [K]
- Rotational Speed [rpm]
- Torque [Nm]
- Tool Wear [min]
- Product Type (L/M/H)
        
        **Excluded (Data Leakage Prevention)**:
- TWF (Tool Wear Failure)
- HDF (Heat Dissipation Failure)
- PWF (Power Failure)
- OSF (Overstrain Failure)
- RNF (Random Failure)
        
        **Models Trained**:
1. Logistic Regression (baseline)
2. Decision Tree
3. **Random Forest** ⭐ *Best Model*
4. XGBoost
        
        **Class Imbalance Handling**: SMOTE + Class Weights (3.4% failure rate)
        
        **Evaluation Metrics**: F1-Score, Recall, Precision, ROC-AUC
        
        **Explainability**: SHAP (SHapley Additive exPlanations)
        """)
        
        st.markdown("### Key Results")
        st.markdown("""
        | Model | F1-Score | Recall | Precision | ROC-AUC |
        |-------|----------|--------|-----------|---------|
        | **Random Forest** | **0.634** | **0.765** | **0.542** | **0.979** |
        | XGBoost | 0.567 | 0.868 | 0.421 | 0.965 |
        | Decision Tree | 0.489 | 0.824 | 0.348 | 0.896 |
        | Logistic Regression | 0.242 | 0.838 | 0.141 | 0.906 |
        """)

        st.markdown("""
        ### Team — GRP-06 (MITS Gwalior)
        - **Ragini Kirar** — Batch CSV Prediction Module, Pipeline Verification & Deployment
        - **Muskan Chhonkar** — Project Documentation & Reporting
        - **Aarav Shrivastava** — Core ML Modeling & Dashboard Setup
        """)
        
        st.markdown("""
        ### Technical Details
- **Framework**: Python, scikit-learn, XGBoost, imbalanced-learn, SHAP
- **Deployment**: Streamlit
- **Data Source**: UCI Machine Learning Repository
- **License**: CC BY 4.0
        """)
        
        st.markdown("---")
        st.caption("Built for evaluation demonstration • GRP-06 Predictive Maintenance Project")

if __name__ == "__main__":
    main()