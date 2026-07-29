import os
import sys
import joblib
import pandas as pd

# Path to the serialized best model pipeline
MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "best_model.pkl")

def get_model():
    """
    Loads and returns the trained model pipeline.
    """
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Trained model not found at {MODEL_PATH}. Please run src/train.py first.")
    return joblib.load(MODEL_PATH)

def predict_churn(data: pd.DataFrame):
    """
    Predicts churn classes and churn probabilities for a given DataFrame of customer records.
    """
    pipeline = get_model()
    predictions = pipeline.predict(data)
    probabilities = pipeline.predict_proba(data)[:, 1]
    return predictions, probabilities

def main():
    if len(sys.argv) < 2:
        print("Usage: python src/predict.py <input_csv_path> [<output_csv_path>]")
        sys.exit(1)
        
    input_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else "churn_predictions.csv"
    
    if not os.path.exists(input_path):
        print(f"Error: Input file '{input_path}' not found.")
        sys.exit(1)
        
    print(f"Loading input data from '{input_path}'...")
    df = pd.read_csv(input_path)
    
    # Save customerIDs if present
    customer_ids = df['customerID'] if 'customerID' in df.columns else None
    
    print("Generating predictions...")
    try:
        preds, probs = predict_churn(df)
    except Exception as e:
        print(f"Prediction failed: {e}")
        sys.exit(1)
        
    # Build results DataFrame
    results = pd.DataFrame({
        'Predicted_Churn': ['Yes' if p == 1 else 'No' for p in preds],
        'Churn_Probability': probs
    })
    
    if customer_ids is not None:
        results.insert(0, 'customerID', customer_ids)
        
    results.to_csv(output_path, index=False)
    print(f"Predictions saved to '{output_path}'")

if __name__ == "__main__":
    main()
