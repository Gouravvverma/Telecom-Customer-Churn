import os
import requests
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import joblib

# Import functions from preprocessing and model scripts
from preprocessing import (
    clean_data, get_preprocessing_pipeline, save_pipeline,
    CATEGORICAL_FEATURES, NUMERICAL_FEATURES, TARGET_COL
)
from model import (
    train_and_compare_models, select_best_model, save_model
)

DATASET_URL = "https://raw.githubusercontent.com/alexeygrigorev/mlbookcamp-code/master/chapter-03-churn-prediction/WA_Fn-UseC_-Telco-Customer-Churn.csv"
DATASET_DIR = "dataset"
DATASET_PATH = os.path.join(DATASET_DIR, "WA_Fn-UseC_-Telco-Customer-Churn.csv")
MODELS_DIR = "models"

def download_dataset():
    """
    Downloads the Telco Customer Churn dataset from a GitHub mirror if it doesn't exist.
    """
    if os.path.exists(DATASET_PATH):
        print(f"Dataset already exists at: {DATASET_PATH}")
        return
        
    print(f"Downloading dataset from: {DATASET_URL}")
    os.makedirs(DATASET_DIR, exist_ok=True)
    
    try:
        response = requests.get(DATASET_URL, stream=True)
        response.raise_for_status()
        with open(DATASET_PATH, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
        print("Dataset downloaded successfully!")
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        raise

def main():
    # 1. Download dataset
    download_dataset()
    
    # 2. Load dataset
    print("Loading dataset...")
    df = pd.read_csv(DATASET_PATH)
    print(f"Dataset loaded. Shape: {df.shape}")
    
    # 3. Clean dataset
    print("Cleaning dataset...")
    df_clean = clean_data(df)
    
    # 4. Separate features and target
    X = df_clean[NUMERICAL_FEATURES + CATEGORICAL_FEATURES]
    y = df_clean[TARGET_COL]
    
    # 5. Split train/test
    print("Splitting into train and test sets (80/20)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # 6. Fit preprocessing pipeline
    print("Fitting preprocessing pipeline...")
    pipeline = get_preprocessing_pipeline()
    X_train_processed = pipeline.fit_transform(X_train)
    X_test_processed = pipeline.transform(X_test)
    
    # Get feature names after one-hot encoding for feature importance reference
    try:
        # Access the categorical onehot encoder from column transformer
        cat_encoder = pipeline.named_transformers_['cat'].named_steps['onehot']
        onehot_features = cat_encoder.get_feature_names_out(CATEGORICAL_FEATURES).tolist()
        feature_names = NUMERICAL_FEATURES + onehot_features
    except Exception as e:
        print(f"Could not extract feature names: {e}")
        # fallback feature names
        feature_names = [f"feature_{i}" for i in range(X_train_processed.shape[1])]
        
    # Save the pipeline
    pipeline_path = os.path.join(MODELS_DIR, "preprocessing_pipeline.joblib")
    save_pipeline(pipeline, pipeline_path)
    print(f"Preprocessing pipeline saved to {pipeline_path}")
    
    # Save feature names list for UI model explainability
    feature_names_path = os.path.join(MODELS_DIR, "feature_names.json")
    with open(feature_names_path, 'w') as f:
        json.dump(feature_names, f)
    print(f"Feature names saved to {feature_names_path}")
    
    # 7. Train and compare models
    print("Training models...")
    trained_models, metrics_summary = train_and_compare_models(
        X_train_processed, y_train.values, X_test_processed, y_test.values
    )
    
    # Print metrics table
    print("\nModel Training Results:")
    print(f"{'Model Name':<25} | {'Accuracy':<8} | {'Precision':<9} | {'Recall':<8} | {'F1-Score':<8} | {'ROC-AUC':<8}")
    print("-" * 80)
    for name, metrics in metrics_summary.items():
        print(f"{name:<25} | {metrics['accuracy']:.4f}   | {metrics['precision']:.4f}    | {metrics['recall']:.4f} | {metrics['f1']:.4f}   | {metrics['roc_auc']:.4f}")
    
    # Save comparison metrics
    comparison_path = os.path.join(MODELS_DIR, "model_comparison.json")
    with open(comparison_path, 'w') as f:
        json.dump(metrics_summary, f, indent=4)
    print(f"\nModel metrics comparison saved to {comparison_path}")
    
    # 8. Select best model based on F1-score
    best_name, best_model, best_f1 = select_best_model(trained_models, metrics_summary, primary_metric='f1')
    print(f"\nAutomatically selected Best Model: {best_name} (F1-Score: {best_f1:.4f})")
    
    # Save best model
    best_model_path = os.path.join(MODELS_DIR, "best_model.joblib")
    save_model(best_model, best_model_path)
    print(f"Best model saved to {best_model_path}")
    
    # Save details of the best model
    best_details = {
        'name': best_name,
        'metrics': metrics_summary[best_name]
    }
    best_details_path = os.path.join(MODELS_DIR, "best_model_details.json")
    with open(best_details_path, 'w') as f:
        json.dump(best_details, f, indent=4)
        
    print("Model training pipeline finished successfully!")

if __name__ == "__main__":
    main()
