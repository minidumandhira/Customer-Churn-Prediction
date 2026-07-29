import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

class ChurnDataCleaner(BaseEstimator, TransformerMixin):
    """
    Cleans the raw Telco customer churn dataset:
    - Converts TotalCharges to numeric, handling blank strings.
    - Imputes missing TotalCharges values with a calculated median.
    - Drops customerID.
    - Standardizes inconsistent categorical labels to 'No'.
    """
    def __init__(self):
        self.total_charges_median_ = 0.0

    def fit(self, X, y=None):
        if 'TotalCharges' in X.columns:
            # Convert empty spaces to NaN and calculate median
            tc_coerced = pd.to_numeric(X['TotalCharges'].replace(r'^\s*$', np.nan, regex=True), errors='coerce')
            self.total_charges_median_ = tc_coerced.median()
            if pd.isna(self.total_charges_median_):
                self.total_charges_median_ = 0.0
        return self

    def transform(self, X):
        df = X.copy()
        
        # 1. Clean TotalCharges
        if 'TotalCharges' in df.columns:
            df['TotalCharges'] = pd.to_numeric(df['TotalCharges'].replace(r'^\s*$', np.nan, regex=True), errors='coerce')
            df['TotalCharges'] = df['TotalCharges'].fillna(self.total_charges_median_)
            
        # 2. Drop customerID
        if 'customerID' in df.columns:
            df = df.drop(columns=['customerID'])
            
        # 3. Standardize inconsistent category labels
        standardize_cols = [
            'MultipleLines', 'OnlineSecurity', 'OnlineBackup', 
            'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies'
        ]
        for col in standardize_cols:
            if col in df.columns:
                df[col] = df[col].replace({'No internet service': 'No', 'No phone service': 'No'})
                
        return df

class ChurnFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Applies feature engineering on the cleaned Telco dataset:
    - Tenure Bucket: Buckets tenure into groups.
    - NumServices: Integer count of active service features.
    - MonthlyCharges_x_Contract: Interaction feature of monthly charges vs contract duration.
    """
    def __init__(self):
        pass

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X.copy()
        
        # 1. Tenure Buckets
        if 'tenure' in df.columns:
            df['TenureBucket'] = pd.cut(
                df['tenure'], 
                bins=[-1, 12, 24, 48, np.inf], 
                labels=['0-12', '13-24', '25-48', '49+']
            ).astype(str)
            
        # 2. NumServices
        service_cols = [
            'PhoneService', 'MultipleLines', 'OnlineSecurity', 
            'OnlineBackup', 'DeviceProtection', 'TechSupport', 
            'StreamingTV', 'StreamingMovies'
        ]
        num_services_sum = pd.Series(0, index=df.index)
        for col in service_cols:
            if col in df.columns:
                num_services_sum += (df[col] == 'Yes').astype(int)
        df['NumServices'] = num_services_sum
        
        # 3. MonthlyCharges_x_Contract (Interaction)
        if 'MonthlyCharges' in df.columns and 'Contract' in df.columns:
            contract_map = {'Month-to-month': 1.0, 'One year': 12.0, 'Two year': 24.0}
            contract_mult = df['Contract'].map(contract_map).fillna(1.0)
            df['MonthlyCharges_x_Contract'] = df['MonthlyCharges'] * contract_mult
            
        return df

def get_preprocessing_pipeline():
    """
    Constructs and returns the full preprocessing Pipeline.
    It cleans data, performs feature engineering, and applies scaling/encoding.
    """
    # Categorical columns to be one-hot encoded
    categorical_features = [
        'gender', 'SeniorCitizen', 'Partner', 'Dependents', 'PhoneService', 
        'MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup', 
        'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies', 
        'Contract', 'PaperlessBilling', 'PaymentMethod', 'TenureBucket'
    ]
    
    # Numerical columns to be scaled
    numerical_features = [
        'tenure', 'MonthlyCharges', 'TotalCharges', 
        'NumServices', 'MonthlyCharges_x_Contract'
    ]
    
    # Column transformer for scaling and encoding
    encoder_scaler = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_features),
            ('cat', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'), categorical_features)
        ],
        remainder='drop'
    )
    
    # Full sequential pipeline
    pipeline = Pipeline([
        ('cleaner', ChurnDataCleaner()),
        ('engineer', ChurnFeatureEngineer()),
        ('encoder_scaler', encoder_scaler)
    ])
    
    return pipeline
