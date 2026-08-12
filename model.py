import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report
)
import joblib
import os
from typing import Tuple, Dict, Any

def get_models() -> Dict[str, Any]:
    """
    Returns a dictionary of initialized models to train.
    """
    return {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced'),
        'Decision Tree': DecisionTreeClassifier(max_depth=6, random_state=42, class_weight='balanced'),
        'Random Forest': RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42, class_weight='balanced', n_jobs=-1),
        'XGBoost': XGBClassifier(
            n_estimators=150, 
            max_depth=4, 
            learning_rate=0.05, 
            random_state=42, 
            eval_metric='logloss',
            scale_pos_weight=3.0 # Approx churn imbalance ratio (approx 73% No vs 27% Yes)
        ),
        'Support Vector Machine': SVC(probability=True, random_state=42, class_weight='balanced')
    }

def evaluate_model(model: Any, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    """
    Evaluates a model and returns standard metrics.
    """
    preds = model.predict(X)
    
    # Get probabilities for ROC-AUC
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[:, 1]
    elif hasattr(model, "decision_function"):
        probs = model.decision_function(X)
    else:
        probs = preds
        
    return {
        'accuracy': float(accuracy_score(y, preds)),
        'precision': float(precision_score(y, preds, zero_division=0)),
        'recall': float(recall_score(y, preds, zero_division=0)),
        'f1': float(f1_score(y, preds, zero_division=0)),
        'roc_auc': float(roc_auc_score(y, probs))
    }

def train_and_compare_models(
    X_train: np.ndarray, 
    y_train: np.ndarray, 
    X_test: np.ndarray, 
    y_test: np.ndarray
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, float]]]:
    """
    Trains all models and evaluates them, returning the trained models and their test set metrics.
    """
    models = get_models()
    trained_models = {}
    metrics_summary = {}
    
    for name, model in models.items():
        # Fit model
        model.fit(X_train, y_train)
        trained_models[name] = model
        
        # Evaluate model on test data
        metrics = evaluate_model(model, X_test, y_test)
        metrics_summary[name] = metrics
        
    return trained_models, metrics_summary

def select_best_model(
    trained_models: Dict[str, Any], 
    metrics_summary: Dict[str, Dict[str, float]], 
    primary_metric: str = 'f1'
) -> Tuple[str, Any, float]:
    """
    Automatically selects the best model based on a primary evaluation metric (default: F1 score).
    """
    best_name = None
    best_score = -1.0
    
    for name, metrics in metrics_summary.items():
        score = metrics.get(primary_metric, 0.0)
        if score > best_score:
            best_score = score
            best_name = name
            
    return best_name, trained_models[best_name], best_score

def save_model(model: Any, filepath: str) -> None:
    """
    Saves a trained model to a joblib file.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    joblib.dump(model, filepath)

def load_model(filepath: str) -> Any:
    """
    Loads a trained model from a joblib file.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Model not found at: {filepath}")
    return joblib.load(filepath)
