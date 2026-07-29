import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

# Add current folder to path for local imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from preprocessing import ChurnDataCleaner, ChurnFeatureEngineer, get_preprocessing_pipeline

def evaluate_cross_validation(model_pipeline, X, y, cv):
    """
    Evaluates a pipeline using Stratified K-Fold Cross-Validation.
    Returns average metrics across folds.
    """
    f1_scores = []
    precisions = []
    recalls = []
    auc_scores = []
    
    for train_idx, val_idx in cv.split(X, y):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        
        # Fit pipeline (SMOTE, if present, is applied only to training folds)
        model_pipeline.fit(X_train, y_train)
        
        # Predict on validation fold
        y_pred = model_pipeline.predict(X_val)
        y_proba = model_pipeline.predict_proba(X_val)[:, 1]
        
        f1_scores.append(f1_score(y_val, y_pred))
        precisions.append(precision_score(y_val, y_pred, zero_division=0))
        recalls.append(recall_score(y_val, y_pred))
        auc_scores.append(roc_auc_score(y_val, y_proba))
        
    return {
        'F1-Score': np.mean(f1_scores),
        'Precision': np.mean(precisions),
        'Recall': np.mean(recalls),
        'ROC-AUC': np.mean(auc_scores)
    }

def main():
    print("Starting Model Training Pipeline...")
    
    # 1. Load data
    data_path = os.path.join("data", "raw", "WA_Fn-UseC_-Telco-Customer-Churn.csv")
    if not os.path.exists(data_path):
        print(f"Error: Raw dataset not found at {data_path}")
        sys.exit(1)
        
    df = pd.read_csv(data_path)
    print(f"Dataset shape: {df.shape}")
    
    # Separate features and target
    X = df.drop(columns=['Churn'])
    y = df['Churn'].map({'Yes': 1, 'No': 0})
    
    # Split into Train and Test (80/20) - Stratified
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Training set: {X_train.shape}, Test set: {X_test.shape}")
    
    # Calculate imbalance ratio for XGBoost scale_pos_weight
    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    imbalance_ratio = neg_count / pos_count
    
    # Retrieve individual preprocessor components to flatten them
    base_prep = get_preprocessing_pipeline()
    cleaner = base_prep.named_steps['cleaner']
    engineer = base_prep.named_steps['engineer']
    encoder_scaler = base_prep.named_steps['encoder_scaler']
    
    # 3. Define candidate pipelines (Classifier + Preprocessor flattened)
    # Using ImbPipeline (imblearn) for all models to keep the architecture unified.
    cv_models = {
        'Logistic Regression (Class Weights)': ImbPipeline([
            ('cleaner', cleaner),
            ('engineer', engineer),
            ('encoder_scaler', encoder_scaler),
            ('classifier', LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42))
        ]),
        'Decision Tree (Class Weights)': ImbPipeline([
            ('cleaner', cleaner),
            ('engineer', engineer),
            ('encoder_scaler', encoder_scaler),
            ('classifier', DecisionTreeClassifier(class_weight='balanced', max_depth=6, random_state=42))
        ]),
        'Random Forest (Class Weights)': ImbPipeline([
            ('cleaner', cleaner),
            ('engineer', engineer),
            ('encoder_scaler', encoder_scaler),
            ('classifier', RandomForestClassifier(class_weight='balanced', n_estimators=100, max_depth=8, random_state=42))
        ]),
        'LightGBM (Class Weights)': ImbPipeline([
            ('cleaner', cleaner),
            ('engineer', engineer),
            ('encoder_scaler', encoder_scaler),
            ('classifier', LGBMClassifier(class_weight='balanced', random_state=42, verbose=-1))
        ]),
        'XGBoost (Class Weights)': ImbPipeline([
            ('cleaner', cleaner),
            ('engineer', engineer),
            ('encoder_scaler', encoder_scaler),
            ('classifier', XGBClassifier(scale_pos_weight=imbalance_ratio, eval_metric='logloss', random_state=42))
        ]),
        'Random Forest (SMOTE)': ImbPipeline([
            ('cleaner', cleaner),
            ('engineer', engineer),
            ('encoder_scaler', encoder_scaler),
            ('smote', SMOTE(random_state=42)),
            ('classifier', RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42))
        ]),
        'LightGBM (SMOTE)': ImbPipeline([
            ('cleaner', cleaner),
            ('engineer', engineer),
            ('encoder_scaler', encoder_scaler),
            ('smote', SMOTE(random_state=42)),
            ('classifier', LGBMClassifier(random_state=42, verbose=-1))
        ]),
        'XGBoost (SMOTE)': ImbPipeline([
            ('cleaner', cleaner),
            ('engineer', engineer),
            ('encoder_scaler', encoder_scaler),
            ('smote', SMOTE(random_state=42)),
            ('classifier', XGBClassifier(eval_metric='logloss', random_state=42))
        ])
    }
    
    # 4. Perform Stratified K-Fold CV
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}
    
    print("\n--- Cross-Validation Results ---")
    best_f1 = 0.0
    best_model_name = None
    
    for name, pipeline in cv_models.items():
        print(f"Training and evaluating: {name}...")
        metrics = evaluate_cross_validation(pipeline, X_train, y_train, cv)
        results[name] = metrics
        print(f"  F1-Score: {metrics['F1-Score']:.4f} | Recall: {metrics['Recall']:.4f} | ROC-AUC: {metrics['ROC-AUC']:.4f}")
        
        if metrics['F1-Score'] > best_f1:
            best_f1 = metrics['F1-Score']
            best_model_name = name
            
    print(f"\nBest Model by F1-Score: {best_model_name} (CV F1: {best_f1:.4f})")
    
    # 5. Retrain the best model on the FULL training set
    best_pipeline = cv_models[best_model_name]
    print(f"Retraining {best_model_name} on the full training set...")
    best_pipeline.fit(X_train, y_train)
    
    # 6. Evaluate on Test Set
    y_test_pred = best_pipeline.predict(X_test)
    y_test_proba = best_pipeline.predict_proba(X_test)[:, 1]
    
    test_f1 = f1_score(y_test, y_test_pred)
    test_precision = precision_score(y_test, y_test_pred, zero_division=0)
    test_recall = recall_score(y_test, y_test_pred)
    test_auc = roc_auc_score(y_test, y_test_proba)
    
    print("\n--- Final Test Set Evaluation ---")
    print(f"Precision: {test_precision:.4f}")
    print(f"Recall (Sensitivity): {test_recall:.4f}")
    print(f"F1-Score: {test_f1:.4f}")
    print(f"ROC-AUC: {test_auc:.4f}")
    
    # 7. Serialize the best model pipeline
    models_dir = "models"
    os.makedirs(models_dir, exist_ok=True)
    model_path = os.path.join(models_dir, "best_model.pkl")
    print(f"\nSaving final model pipeline to {model_path}...")
    joblib.dump(best_pipeline, model_path)
    print("Model saved successfully!")

if __name__ == "__main__":
    main()
