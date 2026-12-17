## Live Demo
Try the live dashboard here: [Machine Failure Predictor](https://machine-failure-predictor-ml.streamlit.app)

# Predictive Maintenance & Industrial Machine Failure Prediction

This project predicts whether an industrial machine is likely to fail using the **UCI AI4I 2020 Predictive Maintenance Dataset**.

## Project Overview

- **Task**: Binary classification - Predict machine failure (0 = No Failure, 1 = Failure)
- **Dataset**: UCI AI4I 2020 (10,000 samples, 14 columns)
- **Features Used**: Air temperature [K], Process temperature [K], Rotational speed [rpm], Torque [Nm], Tool wear [min], Type (L/M/H)
- **Excluded Features**: TWF, HDF, PWF, OSF, RNF (auxiliary failure modes - data leakage prevention)
- **Models**: Logistic Regression, Decision Tree, Random Forest, XGBoost
- **Class Imbalance**: Handled via SMOTE and class weights
- **Evaluation Metrics**: F1-score, Recall, Precision, ROC-AUC
- **Explainability**: SHAP summary plots

## Dataset Description

| Feature | Description |
|---------|-------------|
| Air temperature [K] | Air temperature in Kelvin |
| Process temperature [K] | Process temperature in Kelvin |
| Rotational speed [rpm] | Rotational speed in rpm |
| Torque [Nm] | Torque in Newton meters |
| Tool wear [min] | Tool wear in minutes |
| Type | Product quality variant (L/M/H) |
| Machine failure | Target variable (0/1) |

**Class Distribution**: 96.6% No Failure, 3.4% Failure (highly imbalanced)

## Project Structure

```
predictive_maintenance/
├── data/
│   └── ai4i2020.csv              # UCI AI4I 2020 dataset
├── notebooks/
│   └── predictive_maintenance_analysis.ipynb  # Interactive Jupyter notebook
├── src/
│   └── predictive_maintenance.py # Main pipeline script
├── models/
│   ├── best_model_random_forest.pkl  # Best trained model
│   └── scaler.pkl              # Fitted StandardScaler
├── results/
│   └── model_comparison.csv    # Model performance metrics
├── plots/
│   ├── eda_distributions.png       # Feature distributions by target
│   ├── correlation_matrix.png      # Feature correlation heatmap
│   ├── model_comparison.png        # Model performance comparison
│   ├── roc_curves.png              # ROC curves for all models
│   ├── confusion_matrices.png      # Confusion matrices
│   ├── shap_summary_*.png          # SHAP summary plots
│   └── shap_bar_*.png              # SHAP feature importance (bar)
├── requirements.txt
├── run_pipeline.py
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Run Full Pipeline

```bash
python run_pipeline.py
```

### Run Interactive Notebook

```bash
cd notebooks
jupyter notebook predictive_maintenance_analysis.ipynb
```

## Results

### Model Performance Comparison

| Model | F1-Score | Recall | Precision | ROC-AUC |
|-------|----------|--------|-----------|---------|
| **Random Forest** | **0.634** | **0.765** | **0.542** | **0.979** |
| XGBoost | 0.567 | 0.868 | 0.421 | 0.965 |
| Decision Tree | 0.489 | 0.824 | 0.348 | 0.896 |
| Logistic Regression | 0.242 | 0.838 | 0.141 | 0.906 |

### Best Model: Random Forest
- **F1-Score**: 0.634
- **Recall**: 0.765 (catches 76.5% of actual failures)
- **Precision**: 0.542
- **ROC-AUC**: 0.979

### Cross-Validation Results (5-fold)

| Model | F1 (Mean ± Std) | Recall (Mean ± Std) |
|-------|-----------------|---------------------|
| Random Forest | 0.984 ± 0.003 | 0.991 ± 0.004 |
| XGBoost | 0.976 ± 0.002 | 0.997 ± 0.002 |
| Decision Tree | 0.963 ± 0.004 | 0.975 ± 0.005 |
| Logistic Regression | 0.235 ± 0.016 | 0.816 ± 0.080 |

## Key Findings

1. **Random Forest** achieves the best balance of F1-score and precision on the test set
2. **XGBoost** has the highest recall (86.8%) but lower precision
3. **Logistic Regression** struggles with the imbalanced dataset despite class weights
4. Tree-based models (Random Forest, XGBoost, Decision Tree) significantly outperform linear models

## SHAP Explanations

SHAP (SHapley Additive exPlanations) plots show feature importance and impact on predictions:

- **Top predictive features**: Tool wear, Torque, Process temperature, Air temperature
- **Type (L/M/H)** has moderate influence on failure prediction
- **Rotational speed** shows lower importance

See `plots/shap_summary_*.png` and `plots/shap_bar_*.png` for detailed visualizations.

## Data Leakage Prevention

**Critical**: The auxiliary failure mode columns (TWF, HDF, PWF, OSF, RNF) were **excluded** from features as they directly indicate specific failure types and would cause data leakage.

## Requirements

- Python 3.8+
- pandas, numpy, scikit-learn
- xgboost, imbalanced-learn
- shap, matplotlib, seaborn
- jupyter (for notebook)

## License

This project uses the UCI AI4I 2020 dataset under the Creative Commons Attribution 4.0 International (CC BY 4.0) license.
