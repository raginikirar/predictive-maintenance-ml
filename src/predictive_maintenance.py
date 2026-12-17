import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, f1_score, recall_score,
    precision_score, roc_auc_score, roc_curve
)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import xgboost as xgb
import shap
import joblib
import warnings
import os
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLOTS_DIR = os.path.join(BASE_DIR, 'plots')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
DATA_DIR = os.path.join(BASE_DIR, 'data')

os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)


class PredictiveMaintenance:
    def __init__(self, data_path):
        self.data_path = data_path
        self.df = None
        self.X = None
        self.y = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = StandardScaler()
        self.models = {}
        self.results = {}
        self.shap_explainers = {}
        
    def load_data(self):
        self.df = pd.read_csv(self.data_path)
        print(f"Dataset shape: {self.df.shape}")
        print(f"Columns: {self.df.columns.tolist()}")
        print(f"\nClass distribution:\n{self.df['Machine failure'].value_counts()}")
        print(f"Failure rate: {self.df['Machine failure'].mean():.4f}")
        return self.df
    
    def explore_data(self):
        print("\n=== EXPLORATORY DATA ANALYSIS ===")
        print(f"\nMissing values:\n{self.df.isnull().sum()}")
        print(f"\nDescriptive statistics:\n{self.df.describe()}")
        print(f"\nType distribution:\n{self.df['Type'].value_counts()}")
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.ravel()
        
        numeric_cols = ['Air temperature [K]', 'Process temperature [K]', 
                       'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']
        
        for i, col in enumerate(numeric_cols):
            sns.boxplot(data=self.df, x='Machine failure', y=col, ax=axes[i])
            axes[i].set_title(f'{col} by Machine Failure')
        
        sns.countplot(data=self.df, x='Type', hue='Machine failure', ax=axes[5])
        axes[5].set_title('Machine Failure by Type')
        
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, 'eda_distributions.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        plt.figure(figsize=(10, 8))
        corr_matrix = self.df[numeric_cols + ['Machine failure']].corr()
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, fmt='.2f')
        plt.title('Correlation Matrix')
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, 'correlation_matrix.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        return self.df
    
    def prepare_features(self):
        feature_cols = ['Air temperature [K]', 'Process temperature [K]', 
                       'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]', 'Type']
        
        X = self.df[feature_cols].copy()
        y = self.df['Machine failure'].copy()
        
        le = LabelEncoder()
        X['Type'] = le.fit_transform(X['Type'])
        
        self.X = X
        self.y = y
        
        print(f"\nFeatures shape: {X.shape}")
        print(f"Target shape: {y.shape}")
        print(f"Class balance: {y.value_counts().to_dict()}")
        
        return X, y
    
    def split_data(self, test_size=0.2, random_state=42):
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=test_size, random_state=random_state, stratify=self.y
        )
        
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        print(f"\nTrain set: {self.X_train.shape}, Test set: {self.X_test.shape}")
        print(f"Train class distribution: {np.bincount(self.y_train)}")
        print(f"Test class distribution: {np.bincount(self.y_test)}")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def apply_smote(self, random_state=42):
        smote = SMOTE(random_state=random_state)
        self.X_train_smote, self.y_train_smote = smote.fit_resample(
            self.X_train_scaled, self.y_train
        )
        print(f"\nAfter SMOTE - Train shape: {self.X_train_smote.shape}")
        print(f"Class distribution: {np.bincount(self.y_train_smote)}")
        return self.X_train_smote, self.y_train_smote
    
    def train_models(self):
        models_config = {
            'Logistic Regression': LogisticRegression(
                class_weight='balanced', max_iter=1000, random_state=42
            ),
            'Decision Tree': DecisionTreeClassifier(
                class_weight='balanced', random_state=42, max_depth=10
            ),
            'Random Forest': RandomForestClassifier(
                class_weight='balanced', n_estimators=200, random_state=42, n_jobs=-1
            ),
            'XGBoost': xgb.XGBClassifier(
                scale_pos_weight=len(self.y_train[self.y_train==0]) / len(self.y_train[self.y_train==1]),
                n_estimators=200, max_depth=6, learning_rate=0.1,
                random_state=42, eval_metric='logloss', n_jobs=-1
            )
        }
        
        for name, model in models_config.items():
            print(f"\nTraining {name}...")
            
            if name in ['Logistic Regression']:
                model.fit(self.X_train_scaled, self.y_train)
                y_pred = model.predict(self.X_test_scaled)
                y_prob = model.predict_proba(self.X_test_scaled)[:, 1]
            elif name == 'XGBoost':
                model.fit(self.X_train_smote, self.y_train_smote)
                y_pred = model.predict(self.X_test_scaled)
                y_prob = model.predict_proba(self.X_test_scaled)[:, 1]
            else:
                model.fit(self.X_train_smote, self.y_train_smote)
                y_pred = model.predict(self.X_test_scaled)
                y_prob = model.predict_proba(self.X_test_scaled)[:, 1]
            
            self.models[name] = model
            
            f1 = f1_score(self.y_test, y_pred)
            recall = recall_score(self.y_test, y_pred)
            precision = precision_score(self.y_test, y_pred)
            roc_auc = roc_auc_score(self.y_test, y_prob)
            
            self.results[name] = {
                'f1_score': f1,
                'recall': recall,
                'precision': precision,
                'roc_auc': roc_auc,
                'y_pred': y_pred,
                'y_prob': y_prob
            }
            
            print(f"  F1-Score: {f1:.4f}")
            print(f"  Recall: {recall:.4f}")
            print(f"  Precision: {precision:.4f}")
            print(f"  ROC-AUC: {roc_auc:.4f}")
        
        return self.models, self.results
    
    def cross_validate_models(self, cv=5):
        print("\n=== CROSS-VALIDATION RESULTS ===")
        cv_results = {}
        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
        
        for name, model in self.models.items():
            if name == 'Logistic Regression':
                X_cv, y_cv = self.X_train_scaled, self.y_train
            elif name == 'XGBoost':
                X_cv, y_cv = self.X_train_smote, self.y_train_smote
            else:
                X_cv, y_cv = self.X_train_smote, self.y_train_smote
            
            f1_scores = cross_val_score(model, X_cv, y_cv, cv=skf, scoring='f1', n_jobs=-1)
            recall_scores = cross_val_score(model, X_cv, y_cv, cv=skf, scoring='recall', n_jobs=-1)
            
            cv_results[name] = {
                'f1_mean': f1_scores.mean(),
                'f1_std': f1_scores.std(),
                'recall_mean': recall_scores.mean(),
                'recall_std': recall_scores.std()
            }
            
            print(f"{name}: F1={f1_scores.mean():.4f} (+/-{f1_scores.std():.4f}), "
                  f"Recall={recall_scores.mean():.4f} (+/-{recall_scores.std():.4f})")
        
        return cv_results
    
    def plot_model_comparison(self):
        names = list(self.results.keys())
        f1_scores = [self.results[n]['f1_score'] for n in names]
        recall_scores = [self.results[n]['recall'] for n in names]
        precision_scores = [self.results[n]['precision'] for n in names]
        roc_auc_scores = [self.results[n]['roc_auc'] for n in names]
        
        x = np.arange(len(names))
        width = 0.2
        
        fig, ax = plt.subplots(figsize=(12, 6))
        bars1 = ax.bar(x - 1.5*width, f1_scores, width, label='F1-Score', color='#2ecc71')
        bars2 = ax.bar(x - 0.5*width, recall_scores, width, label='Recall', color='#3498db')
        bars3 = ax.bar(x + 0.5*width, precision_scores, width, label='Precision', color='#f39c12')
        bars4 = ax.bar(x + 1.5*width, roc_auc_scores, width, label='ROC-AUC', color='#e74c3c')
        
        ax.set_xlabel('Models')
        ax.set_ylabel('Score')
        ax.set_title('Model Performance Comparison')
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=15)
        ax.legend()
        ax.set_ylim(0, 1.05)
        
        for bars in [bars1, bars2, bars3, bars4]:
            for bar in bars:
                height = bar.get_height()
                ax.annotate(f'{height:.3f}', xy=(bar.get_x() + bar.get_width()/2, height),
                           xytext=(0, 3), textcoords='offset points', ha='center', va='bottom', fontsize=8)
        
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, 'model_comparison.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        self.plot_roc_curves()
        self.plot_confusion_matrices()
    
    def plot_roc_curves(self):
        plt.figure(figsize=(10, 8))
        for name in self.results:
            fpr, tpr, _ = roc_curve(self.y_test, self.results[name]['y_prob'])
            auc = self.results[name]['roc_auc']
            plt.plot(fpr, tpr, label=f'{name} (AUC = {auc:.3f})', linewidth=2)
        
        plt.plot([0, 1], [0, 1], 'k--', label='Random')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, 'roc_curves.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_confusion_matrices(self):
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.ravel()
        
        for i, name in enumerate(self.results):
            cm = confusion_matrix(self.y_test, self.results[name]['y_pred'])
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i])
            axes[i].set_title(f'{name} - Confusion Matrix')
            axes[i].set_xlabel('Predicted')
            axes[i].set_ylabel('Actual')
        
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, 'confusion_matrices.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    def generate_shap_explanations(self):
        print("\n=== GENERATING SHAP EXPLANATIONS ===")
        
        feature_names = self.X.columns.tolist()
        X_test_df = pd.DataFrame(self.X_test_scaled, columns=feature_names)
        
        for name, model in self.models.items():
            print(f"Generating SHAP for {name}...")
            
            try:
                if name == 'XGBoost':
                    explainer = shap.TreeExplainer(model)
                    shap_values = explainer.shap_values(X_test_df)
                elif name == 'Random Forest':
                    explainer = shap.TreeExplainer(model)
                    shap_values = explainer.shap_values(X_test_df)
                elif name == 'Decision Tree':
                    explainer = shap.TreeExplainer(model)
                    shap_values = explainer.shap_values(X_test_df)
                else:
                    explainer = shap.LinearExplainer(model, self.X_train_scaled, feature_names=feature_names)
                    shap_values = explainer.shap_values(X_test_df)
                
                self.shap_explainers[name] = explainer
                
                if isinstance(shap_values, list):
                    shap_values_class1 = shap_values[1]
                else:
                    shap_values_class1 = shap_values
                
                plt.figure(figsize=(10, 6))
                shap.summary_plot(shap_values_class1, X_test_df, 
                                feature_names=feature_names, show=False)
                plt.title(f'SHAP Summary Plot - {name}')
                plt.tight_layout()
                plt.savefig(os.path.join(PLOTS_DIR, f'shap_summary_{name.replace(" ", "_").lower()}.png'), 
                           dpi=300, bbox_inches='tight')
                plt.close()
                
                plt.figure(figsize=(10, 6))
                shap.summary_plot(shap_values_class1, X_test_df, 
                                feature_names=feature_names, plot_type='bar', show=False)
                plt.title(f'SHAP Feature Importance (Bar) - {name}')
                plt.tight_layout()
                plt.savefig(os.path.join(PLOTS_DIR, f'shap_bar_{name.replace(" ", "_").lower()}.png'), 
                           dpi=300, bbox_inches='tight')
                plt.close()
                
                print(f"  SHAP plots saved for {name}")
                
            except Exception as e:
                print(f"  Error generating SHAP for {name}: {e}")
    
    def save_results(self):
        results_df = pd.DataFrame({
            'Model': list(self.results.keys()),
            'F1_Score': [self.results[n]['f1_score'] for n in self.results],
            'Recall': [self.results[n]['recall'] for n in self.results],
            'Precision': [self.results[n]['precision'] for n in self.results],
            'ROC_AUC': [self.results[n]['roc_auc'] for n in self.results]
        })
        results_df.to_csv(os.path.join(RESULTS_DIR, 'model_comparison.csv'), index=False)
        print(f"\nResults saved to {os.path.join(RESULTS_DIR, 'model_comparison.csv')}")
        
        best_model_name = max(self.results, key=lambda x: self.results[x]['f1_score'])
        best_model = self.models[best_model_name]
        joblib.dump(best_model, os.path.join(MODELS_DIR, f'best_model_{best_model_name.replace(" ", "_").lower()}.pkl'))
        joblib.dump(self.scaler, os.path.join(MODELS_DIR, 'scaler.pkl'))
        print(f"Best model ({best_model_name}) and scaler saved to {MODELS_DIR}/")
        
        return results_df, best_model_name
    
    def print_classification_reports(self):
        print("\n=== DETAILED CLASSIFICATION REPORTS ===")
        for name in self.results:
            print(f"\n{name}:")
            print(classification_report(self.y_test, self.results[name]['y_pred'],
                                      target_names=['No Failure', 'Failure']))
    
    def run_pipeline(self):
        print("="*60)
        print("PREDICTIVE MAINTENANCE PIPELINE")
        print("="*60)
        
        self.load_data()
        self.explore_data()
        self.prepare_features()
        self.split_data()
        self.apply_smote()
        self.train_models()
        self.cross_validate_models()
        self.plot_model_comparison()
        self.generate_shap_explanations()
        self.print_classification_reports()
        results_df, best_model = self.save_results()
        
        print("\n" + "="*60)
        print("PIPELINE COMPLETED SUCCESSFULLY!")
        print("="*60)
        print(f"\nBest model by F1-score: {best_model}")
        print(f"Best F1-score: {self.results[best_model]['f1_score']:.4f}")
        print(f"Best Recall: {self.results[best_model]['recall']:.4f}")
        
        return self.results, self.models


if __name__ == "__main__":
    pm = PredictiveMaintenance('../data/ai4i2020.csv')
    results, models = pm.run_pipeline()