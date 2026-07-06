# ============================================
# PREPROCESAMIENTO - ColumnTransformer
# ============================================

import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

def create_preprocessor(X_train):
    """Crea el ColumnTransformer con las columnas correctas"""
    
    # Identificar columnas numéricas y categóricas
    columnas_numericas = X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()
    columnas_categoricas = X_train.select_dtypes(include=['object']).columns.tolist()
    
    print(f"📊 Columnas numéricas ({len(columnas_numericas)}): {columnas_numericas}")
    print(f"📊 Columnas categóricas ({len(columnas_categoricas)}): {columnas_categoricas}")
    
    # Transformadores con manejo de NaN
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),  # Para numéricas
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),  # Para categóricas
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    # ColumnTransformer
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, columnas_numericas),
            ('cat', categorical_transformer, columnas_categoricas)
        ]
    )
    
    return preprocessor, columnas_numericas, columnas_categoricas

def get_feature_names(preprocessor, X_train):
    """Obtener nombres de características transformadas"""
    return preprocessor.get_feature_names_out()

def clean_feature_names(nombres):
    """Limpiar nombres para mejor visualización"""
    return [n.split('__', 1)[1] if '__' in n else n for n in nombres]