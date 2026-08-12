import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
import joblib
import os
from typing import Tuple, List, Dict, Any

# Column definitions
CATEGORICAL_FEATURES = [
    'gender', 'SeniorCitizen', 'Partner', 'Dependents', 
    'PhoneService', 'MultipleLines', 'InternetService', 
    'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 
    'TechSupport', 'StreamingTV', 'StreamingMovies', 
    'Contract', 'PaperlessBilling', 'PaymentMethod'
]

NUMERICAL_FEATURES = ['tenure', 'MonthlyCharges', 'TotalCharges']

TARGET_COL = 'Churn'

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans the raw Telco customer churn dataset.
    Coerces TotalCharges to float and handles empty values.
    """
    df = df.copy()
    
    # Drop customerID if present
    if 'customerID' in df.columns:
        df = df.drop(columns=['customerID'])
        
    # Handle TotalCharges missing values (blank spaces)
    if 'TotalCharges' in df.columns:
        # Coerce to numeric, turning spaces to NaN
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
        # Where tenure is 0, TotalCharges is typically NaN or blank. Fill with 0.0
        df.loc[df['tenure'] == 0, 'TotalCharges'] = 0.0
        # For other NaNs, fill with MonthlyCharges or median later via Imputer
        df['TotalCharges'] = df['TotalCharges'].fillna(df['MonthlyCharges'])
        
    # Ensure SeniorCitizen is treated as categorical (string/object or int)
    if 'SeniorCitizen' in df.columns:
        df['SeniorCitizen'] = df['SeniorCitizen'].astype(str).map({'1': 'Yes', '0': 'No'}).fillna('No')
        
    # Map target column Churn to 1/0
    if TARGET_COL in df.columns:
        df[TARGET_COL] = df[TARGET_COL].map({'Yes': 1, 'No': 0}).fillna(0).astype(int)
        
    return df

def get_preprocessing_pipeline() -> ColumnTransformer:
    """
    Creates and returns the Scikit-learn preprocessing ColumnTransformer pipeline.
    """
    # Numerical pipeline: impute with median, then scale
    num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    # Categorical pipeline: impute with mode, then one-hot encode
    cat_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    # Combine pipelines
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', num_pipeline, NUMERICAL_FEATURES),
            ('cat', cat_pipeline, CATEGORICAL_FEATURES)
        ],
        remainder='drop'
    )
    
    return preprocessor

def save_pipeline(pipeline: ColumnTransformer, filepath: str) -> None:
    """
    Saves the preprocessor pipeline to a joblib file.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    joblib.dump(pipeline, filepath)

def load_pipeline(filepath: str) -> ColumnTransformer:
    """
    Loads the preprocessor pipeline from a joblib file.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Preprocessing pipeline not found at: {filepath}")
    return joblib.load(filepath)

def preprocess_new_input(raw_input: Dict[str, Any], pipeline: ColumnTransformer) -> np.ndarray:
    """
    Preprocesses a single new customer's inputs for prediction.
    raw_input is a dictionary of feature names and values.
    """
    # Create a DataFrame from the dictionary
    df = pd.DataFrame([raw_input])
    
    # Clean the input using clean_data logic (excluding Churn column mapping)
    if 'SeniorCitizen' in df.columns:
        df['SeniorCitizen'] = df['SeniorCitizen'].astype(str).map({'1': 'Yes', '0': 'No', 'Yes': 'Yes', 'No': 'No'}).fillna('No')
    
    if 'TotalCharges' in df.columns:
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
        df.loc[df['tenure'] == 0, 'TotalCharges'] = 0.0
        df['TotalCharges'] = df['TotalCharges'].fillna(df['MonthlyCharges'])
        
    # Ensure all required features are present
    for col in CATEGORICAL_FEATURES + NUMERICAL_FEATURES:
        if col not in df.columns:
            if col in NUMERICAL_FEATURES:
                df[col] = 0.0
            else:
                df[col] = 'No'
                
    # Reorder columns to match preprocessing pipeline input requirements
    df = df[NUMERICAL_FEATURES + CATEGORICAL_FEATURES]
    
    # Transform using the pipeline
    return pipeline.transform(df)
