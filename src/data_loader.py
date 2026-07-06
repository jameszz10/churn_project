# ============================================
# DATA LOADER - Cargar datos desde archivos
# ============================================

import pandas as pd
import numpy as np
from config import RAW_DATA_FILE

def load_raw_data(filepath=None):
    """Carga el dataset original desde CSV"""
    if filepath is None:
        filepath = RAW_DATA_FILE
    
    df = pd.read_csv(filepath)
    print(f"✅ Datos cargados: {df.shape[0]} filas, {df.shape[1]} columnas")
    return df

def separate_target(df, target_column='Churn'):
    """Separa X (predictores) e y (variable objetivo)"""
    X = df.drop(columns=[target_column])
    y = df[target_column]
    
    # Convertir Churn a binario (1 = Churn, 0 = No Churn)
    y = y.map({'Yes': 1, 'No': 0})
    
    return X, y

def clean_data(df):
    """Limpieza básica de datos"""
    df = df.copy()
    
    # Convertir TotalCharges a numérico
    if 'TotalCharges' in df.columns:
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
        df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)
    
    #  NUEVO: Reemplazar strings vacíos por NaN en TODAS las columnas
    df = df.replace(r'^\s*$', np.nan, regex=True)
    
    #  NUEVO: Eliminar filas que tengan NaN en columnas críticas
    # (opcional: si quieres eliminar filas con valores faltantes)
    # df = df.dropna()
    
    return df


