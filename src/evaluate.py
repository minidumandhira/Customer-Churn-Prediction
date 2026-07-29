import os
import sys
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
    precision_recall_curve,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score
)

def main():
    print("Starting Model Evaluation...")
    
    # 1. Paths
    model_path = os.path.join("models", "best_model.pkl")
    data_path = os.path.join("data", "raw", "WA_Fn-UseC_-Telco-Customer-Churn.csv")
    plots_dir = os.path.join("models", "evaluation")
    os.makedirs(plots_dir, exist_ok=True)
    
    if not os.path.exists(model_path):
        print(f"Error: Trained model not found at {model_path}. Please run src/train.py first.")
        sys.exit(1)
        
    if not os.path.exists(data_path):
        print(f"Error: Raw dataset not found at {data_path}")
        sys.exit(1)
        
    # 2. Load data and model
    df = pd.read_csv(data_path)
    X = df.drop(columns=['Churn'])
    y = df['Churn'].map({'Yes': 1, 'No': 0})
    
    # Split into Train and Test (80/20) - Stratified
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Loading model pipeline from {model_path}...")
    pipeline = joblib.load(model_path)
    
    # 3. Predict on Test set
    print("Running inference on test set...")
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    
    # 4. Generate Classification Report
    print("\n--- Classification Report ---")
    print(classification_report(y_test, y_pred))
    
    # 5. Plot and save Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['No Churn', 'Churn'], yticklabels=['No Churn', 'Churn'])
    plt.title('Confusion Matrix')
    plt.ylabel('Actual Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    cm_path = os.path.join(plots_dir, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=300)
    plt.close()
    print(f"Saved Confusion Matrix to {cm_path}")
    
    # 6. Plot and save ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.tight_layout()
    roc_path = os.path.join(plots_dir, "roc_curve.png")
    plt.savefig(roc_path, dpi=300)
    plt.close()
    print(f"Saved ROC Curve to {roc_path}")
    
    # 7. Plot and save Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_test, y_proba)
    pr_auc = auc(recall, precision)
    
    plt.figure(figsize=(6, 5))
    plt.plot(recall, precision, color='blue', lw=2, label=f'PR curve (area = {pr_auc:.4f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend(loc="lower left")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.tight_layout()
    pr_path = os.path.join(plots_dir, "precision_recall_curve.png")
    plt.savefig(pr_path, dpi=300)
    plt.close()
    print(f"Saved Precision-Recall Curve to {pr_path}")
    
    print("\nModel evaluation complete!")

if __name__ == "__main__":
    main()
