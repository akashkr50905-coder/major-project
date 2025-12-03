"""
Heart Disease Prediction Model
Author: Akash Kumar
Date: 05-12-2025

Goal: Predict heart disease (target=1) using patient medical data.
Focus: Use scikit-learn Pipelines, GridSearch for tuning, and SHAP for interpretability.
"""

import os
import warnings
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ML Tools
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve, classification_report, confusion_matrix)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.base import BaseEstimator, TransformerMixin 

# Interpretability
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("Warning: SHAP library not installed. Interpretability steps will be skipped.")

# --- CONFIGURATION ---
DATA_PATH = "heart (1).csv" 
OUTPUT_DIR = "outputs_project"
os.makedirs(OUTPUT_DIR, exist_ok=True)
RANDOM_STATE = 42

# Define models and hyperparameters to tune (centralized for easy change)
MODEL_CONFIGS = {
    'LogisticRegression': {
        'model': LogisticRegression(solver='liblinear', max_iter=1000, random_state=RANDOM_STATE),
        'params': {'clf__C': [0.01, 0.1, 1], 'clf__class_weight': [None, 'balanced']},
        'scoring': 'roc_auc'
    },
    'DecisionTree': {
        'model': DecisionTreeClassifier(random_state=RANDOM_STATE),
        'params': {'clf__max_depth': [3, 5, 8], 'clf__min_samples_leaf': [3, 5]},
        'scoring': 'roc_auc'
    },
    'RandomForest': {
        'model': RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
        'params': {'clf__n_estimators': [100, 300], 'clf__max_depth': [8, 12], 'clf__min_samples_split': [2, 5]},
        'scoring': 'roc_auc'
    },
    'MLPClassifier': {
        'model': MLPClassifier(random_state=RANDOM_STATE, max_iter=1000),
        'params': {'clf__hidden_layer_sizes': [(32, 16), (64,)], 'clf__alpha': [1e-4, 1e-3]},
        'scoring': 'roc_auc'
    }
}

## 1. Data Loading and Cleaning
def load_and_clean_data(path: str) -> pd.DataFrame:
    """Loads data, performs initial type conversion, and addresses domain-specific missing codes."""
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        print(f"Error: Data file not found at {path}")
        return None
    
    print(f"Dataset loaded. Initial shape: {df.shape}")
    categorical_candidates = ['cp', 'restecg', 'slope', 'thal', 'ca', 'sex', 'fbs', 'exang']
    existing_cat = [c for c in categorical_candidates if c in df.columns]
    if 'thal' in df.columns:
        # In older versions, 0 often means missing. We convert it to NaN for proper imputation later.
        if (df['thal'] == 0).any():
            print("Domain Note: Replacing 'thal' value 0 with NaN for robust imputation.")
            df['thal'] = df['thal'].replace(0, np.nan)
    
    for c in existing_cat:
        df[c] = df[c].astype('category')
        
    return df

## 2. Exploratory Data Analysis (EDA)
def run_eda(df: pd.DataFrame, output_dir: str):
    """Generates and saves essential EDA plots."""
    print("\n--- Starting EDA ---")
    
    if 'target' not in df.columns:
        print("Skipping EDA: 'target' column not found.")
        return

    # 2.1 Target Distribution
    plt.figure(figsize=(5,4))
    sns.countplot(data=df, x='target')
    plt.title("Target Count (0 = no disease, 1 = disease)")
    plt.savefig(os.path.join(output_dir, "target_count.png"))
    plt.close()
    
    # 2.2 Correlation Heatmap
    plt.figure(figsize=(10,8))
    corr = df.corr(numeric_only=True)
    sns.heatmap(corr, annot=True, fmt=".2f", cmap='coolwarm', square=True)
    plt.title("Pearson Correlation Matrix (Numeric Features)")
    plt.savefig(os.path.join(output_dir, "correlation_heatmap.png"))
    plt.close()
    
    # 2.3 Key Feature Boxplots
    for col in ['age', 'chol', 'thalach']:
        if col in df.columns:
            plt.figure(figsize=(6,4))
            sns.boxplot(x='target', y=col, data=df)
            plt.title(f"{col} by target")
            plt.savefig(os.path.join(output_dir, f"box_{col}_by_target.png"))
            plt.close()
            
    print(f"EDA plots saved to {output_dir}")

## 3. Preprocessing Setup
def build_preprocessor(df: pd.DataFrame) -> (ColumnTransformer, list, list): # type: ignore
    """Defines feature lists and the scikit-learn ColumnTransformer."""
    numerical_features = df.select_dtypes(include=[np.number]).columns.tolist()
    if 'target' in numerical_features:
        numerical_features.remove('target')
        
    categorical_features = df.select_dtypes(include=['category','object']).columns.tolist()

    
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

   
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ('num', numeric_transformer, numerical_features),
        ('cat', categorical_transformer, categorical_features)
    ], remainder='drop')

    print(f"Preprocessor built with {len(numerical_features)} numerical and {len(categorical_features)} categorical features.")
    return preprocessor, numerical_features, categorical_features

## 4. Modeling and Evaluation Helpers
def build_and_tune(pipeline, param_grid, name, X_train, y_train, scoring='roc_auc', cv=5):
    """Runs Grid Search with Stratified K-Fold and returns the best model."""
    print(f"\n--- Tuning: {name} (Scoring: {scoring}) ---")
    
   
    cv_inner = StratifiedKFold(n_splits=cv, shuffle=True, random_state=RANDOM_STATE)
    
    grid = GridSearchCV(pipeline, param_grid, cv=cv_inner, scoring=scoring, n_jobs=-1, verbose=1)
    grid.fit(X_train, y_train)
    
    print(f"Best params for {name}: {grid.best_params_}")
    print(f"Best CV score for {name}: {grid.best_score_:.4f}")
    return grid.best_estimator_

def evaluate_model(name, model, X_test, y_test, save_plots_prefix=None):
    """Evaluates a trained model and saves key metrics and plots."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

    # Calculate metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    rocauc = roc_auc_score(y_test, y_proba) if y_proba is not None else None

    print(f"\n=== Test Evaluation: {name} ===")
    print(f"Accuracy:  {acc:.4f} | Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f} | F1-score:  {f1:.4f}")
    print(f"ROC-AUC:   {rocauc:.4f}" if rocauc is not None else "ROC-AUC: N/A")
    print("\nClassification report:\n", classification_report(y_test, y_pred, zero_division=0))

    # Save Confusion Matrix
    if save_plots_prefix:
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(4,3))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title(f"Confusion Matrix: {name}")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.savefig(os.path.join(OUTPUT_DIR, f"{save_plots_prefix}_confusion.png"))
        plt.close()

    # The 'model' key is returned here to be used in the plotting functions
    return {'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1, 'roc_auc': rocauc, 'model': model}


def plot_all_roc_curves(models_to_plot: dict, y_test: pd.Series, X_test: pd.DataFrame):
    """Generates a single figure comparing the ROC curves of all trained models."""
    plt.figure(figsize=(8, 6))
    
    for name, data in models_to_plot.items():
        model = data['model'] # Access the model object from the 'data' dict
        roc_auc = data['roc_auc']
        
        if roc_auc is not None:
            # Predict probabilities using the X_test passed to the function
            y_proba = model.predict_proba(X_test)[:, 1] 
            fpr, tpr, _ = roc_curve(y_test, y_proba)
            
            plt.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc:.3f})")

    plt.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Chance (AUC = 0.500)')
    plt.xlabel("False Positive Rate (1 - Specificity)")
    plt.ylabel("True Positive Rate (Recall)")
    plt.title("Comparative Receiver Operating Characteristic (ROC) Curve")
    plt.legend(loc='lower right')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "model_comparison_roc.png"))
    plt.close()
    print("\nSaved Comparative ROC Plot to outputs_project/")
    # 

## 5. Main Execution

def train_and_evaluate_all(X_train, y_train, X_test, y_test, preprocessor, model_configs):
    """Iterates through all models, tunes, and evaluates them."""
    all_results = {}
    best_overall_model = None
    best_roc_auc = -1
    models_to_plot = {}

    for name, config in model_configs.items():
     
        pipeline = Pipeline(steps=[
            ('pre', preprocessor),
            ('clf', config['model'])
        ])
        
        # Train and Tune
        best_estimator = build_and_tune(
            pipeline, config['params'], name, 
            X_train, y_train, scoring=config['scoring']
        )
        
        # Evaluate on Test Set
        metrics = evaluate_model(name, best_estimator, X_test, y_test, save_plots_prefix=name.lower())
        
       
        model_object = metrics['model']
        models_to_plot[name] = {'model': model_object, 'roc_auc': metrics['roc_auc']} 
        
        # Store results 
        metrics.pop('model') 
        all_results[name] = metrics
        
        # Save the best model and track overall winner
        joblib.dump(best_estimator, os.path.join(OUTPUT_DIR, f"best_{name.lower()}_pipeline.pkl"))
        print(f"Saved optimized {name} pipeline.")

        if metrics['roc_auc'] is not None and metrics['roc_auc'] > best_roc_auc:
            best_roc_auc = metrics['roc_auc']
            best_overall_model = model_object
            
    
    return all_results, best_overall_model, models_to_plot 


def get_feature_names_from_preprocessor(preprocessor):
    """Generates the full list of feature names after one-hot encoding, reliably."""
    
    
    num_features = preprocessor.named_transformers_['num'].get_feature_names_out().tolist()
    
   
    cat_features = preprocessor.named_transformers_['cat'].get_feature_names_out().tolist()
    
   
    return num_features + cat_features

def run_interpretability(best_model, X_train, numerical_features, categorical_features, preprocessor):
    """Performs feature importance and SHAP analysis on the best tree-based model."""
    print("\n--- Model Interpretation (SHAP & Feature Importance) ---")
    
    
    pipeline_preprocessor = best_model.named_steps['pre']
    
    # Call the robust feature name extraction function using the pipeline's preprocessor
    feature_names = get_feature_names_from_preprocessor(pipeline_preprocessor) 
    
    # Transform X_train using the pipeline's preprocessor
    X_train_trans = pipeline_preprocessor.transform(X_train) 
    X_train_trans_df = pd.DataFrame(X_train_trans, columns=feature_names) 
    
    # 2. Random Forest Feature Importance
    if 'RandomForest' in str(best_model):
        rf_clf = best_model.named_steps['clf']
        fi = rf_clf.feature_importances_
        
        if len(fi) == X_train_trans.shape[1]:
            feature_importance_df = pd.DataFrame({'feature': feature_names, 'importance': fi})
            feature_importance_df = feature_importance_df.sort_values('importance', ascending=False).reset_index(drop=True)
            print("Top 10 Feature Importances (RandomForest):\n", feature_importance_df.head(10))
            
            # Plot
            plt.figure(figsize=(8, 6))
            feature_importance_df.head(15).plot.barh(x='feature', y='importance', legend=False)
            plt.gca().invert_yaxis()
            plt.title("RandomForest Feature Importances")
            plt.tight_layout()
            plt.savefig(os.path.join(OUTPUT_DIR, "rf_feature_importances.png"))
            plt.close()
            
    # 3. SHAP Analysis
    if SHAP_AVAILABLE and 'Tree' in str(best_model.named_steps['clf']):
        print("\nComputing SHAP values (TreeExplainer).")
        try:
            # Note: We use the *classifier* part of the pipeline for TreeExplainer
            explainer = shap.TreeExplainer(best_model.named_steps['clf'])
            shap_values = explainer.shap_values(X_train_trans_df)
            
            # Global Summary Plot (main interpretation figure)
            shap.summary_plot(shap_values[1], X_train_trans_df, show=False)
            plt.title("SHAP Feature Summary Plot (Magnitude & Impact)")
            plt.savefig(os.path.join(OUTPUT_DIR, "shap_summary_magnitude.png"))
            plt.close()
            
            # Bar Plot Alternative (simpler visualization)
            shap.summary_plot(shap_values[1], X_train_trans_df, plot_type="bar", show=False)
            plt.title("SHAP Feature Importance (Bar)")
            plt.savefig(os.path.join(OUTPUT_DIR, "shap_summary_bar.png"))
            plt.close()
            
            print("SHAP plots saved.")
        except Exception as e:
            print(f"SHAP failed during computation/plotting: {e}")
    else:
        print("SHAP skipped (not installed or best model is not tree-based).")


# ============================================
# The main block dictates the execution order 
# ============================================

if __name__ == "__main__":
    warnings.filterwarnings('ignore')
    print("--- Heart Disease Prediction Project Execution Start ---")
    
    # 1. Data Loading and Initial Cleaning
    df = load_and_clean_data(DATA_PATH)
    if df is None:
        exit()
        
    # 2. EDA: Visualizing Data Characteristics
    run_eda(df, OUTPUT_DIR)
    
    # 3. Preprocessing Setup and Train/Test Split
    X = df.drop(columns=['target'])
    y = df['target'].astype(int)
    
    # Note: We use the base preprocessor built here, which is equivalent to the preprocessor in the pipelines
    preprocessor, numerical_features, categorical_features = build_preprocessor(df) 
    
    #  Stratify=y ensures balanced class ratio in both splits.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    print(f"\nData split: Train={X_train.shape}, Test={X_test.shape}")
    
    # 4. Model Training, Tuning, and Evaluation (CAPTURING THE NEW RETURN VALUE)
    final_results, best_model, models_to_plot = train_and_evaluate_all( 
        X_train, y_train, X_test, y_test, preprocessor, MODEL_CONFIGS
    )
    
    # 5. Final Comparison
    print("\n" + "="*50)
    print("=== FINAL MODEL COMPARISON SUMMARY ===")
    summary_df = pd.DataFrame(final_results).T
    summary_df['rank'] = summary_df['roc_auc'].rank(ascending=False)
    print(summary_df.sort_values(by='rank'))
    print("="*50)
    
    summary_df.to_csv(os.path.join(OUTPUT_DIR, "model_comparison_summary_final.csv"))
    
    # 6. Comparative Visuals (PASSING X_test and the new dictionary)
    plot_all_roc_curves(models_to_plot, y_test, X_test) 
    
    # 7. Model Interpretation (Focusing on the best RF/Tree model, or the overall best)
    # The previous error occurred here. Using the corrected feature name extraction now.
    run_interpretability(best_model, X_train, numerical_features, categorical_features, preprocessor) 
    
    # 8. Calibration (Optional for the best model)
    try:
        # Calibrating probabilities for better clinical reliability 
        calibrator = CalibratedClassifierCV(best_model.named_steps['clf'], method='sigmoid', cv=5)
        X_train_pre = best_model.named_steps['pre'].transform(X_train)
        calibrator.fit(X_train_pre, y_train)
        
        calibrated_pipeline = Pipeline(steps=[('pre', best_model.named_steps['pre']), ('calibrated_clf', calibrator)])
        joblib.dump(calibrated_pipeline, os.path.join(OUTPUT_DIR, "best_model_calibrated_pipeline.pkl"))
        print("\nSaved calibrated pipeline for the final best model.")
    except Exception as e:
        print(f"\nCalibration step failed or was skipped: {e}")

    print("\nAll tasks completed. Outputs saved in:", OUTPUT_DIR)