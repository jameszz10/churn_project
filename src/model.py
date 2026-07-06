# ============================================
# MODELO - XGBoost
# ============================================

import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
import joblib
import json
import numpy as np

def define_xgboost_model(params=None):
    """Define el modelo XGBoost con parámetros específicos"""
    
    if params is None:
        params = {
            'n_estimators': 100,
            'max_depth': 3,
            'learning_rate': 0.1,
            'min_child_weight': 3,
            'subsample': 0.8,
            'colsample_bytree': 0.6,
            'random_state': 42,
            'eval_metric': 'logloss'
        }
    
    return xgb.XGBClassifier(**params)

def define_random_forest_model(params=None):
    """Define el modelo Random Forest con parámetros específicos"""
    
    if params is None:
        params = {
            'n_estimators': 100,
            'max_depth': 5,
            'min_samples_split': 2,
            'min_samples_leaf': 1,
            'random_state': 42,
            'n_jobs': -1
        }
    
    return RandomForestClassifier(**params)

def train_model(X_train, y_train, model):
    """Entrena el modelo con datos de entrenamiento"""
    model.fit(X_train, y_train)
    print("✅ Modelo entrenado")
    return model

def evaluate_model(model, X_test, y_test, umbral=0.30):
    """Evalúa el modelo y devuelve métricas"""
    
    # Obtener probabilidades
    y_proba = model.predict_proba(X_test)[:, 1]
    
    # Aplicar umbral
    y_pred = (y_proba >= umbral).astype(int)
    
    # Métricas
    metrics = {
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred),
        'accuracy': accuracy_score(y_test, y_pred),
        'umbral': umbral
    }
    
    return metrics, y_pred, y_proba

def save_model(model, umbral, feature_names, filepath_model=None, filepath_umbral=None, filepath_columns=None):
    """Guarda el modelo y metadatos"""
    
    if filepath_model is None:
        from config import MODEL_FILE, UMBRAL_FILE, COLUMNS_FILE
        filepath_model = MODEL_FILE
        filepath_umbral = UMBRAL_FILE
        filepath_columns = COLUMNS_FILE
    
    # Guardar modelo
    joblib.dump(model, filepath_model)
    print(f" Modelo guardado: {filepath_model}")
    
    # Guardar umbral
    with open(filepath_umbral, 'w') as f:
        json.dump({'umbral': umbral}, f)
    print(f" Umbral guardado: {filepath_umbral}")
    
    # Guardar nombres de columnas
    with open(filepath_columns, 'w') as f:
        json.dump({'columnas': list(feature_names)}, f)
    print(f" Columnas guardadas: {filepath_columns}")

def load_model(filepath_model=None):
    """Carga el modelo guardado"""
    if filepath_model is None:
        from config import MODEL_FILE
        filepath_model = MODEL_FILE
    
    return joblib.load(filepath_model)
