# ============================================
# PREDICCIÓN PARA DATOS NUEVOS
# ============================================

import pandas as pd
import numpy as np
import joblib
import json
from pathlib import Path

def cargar_modelo_y_umbral():
    """Carga el modelo y el umbral guardados"""
    
    from config import MODEL_FILE, UMBRAL_FILE
    
    # Cargar modelo
    modelo = joblib.load(MODEL_FILE)
    print(f"✅ Modelo cargado: {MODEL_FILE}")
    
    # Cargar umbral
    with open(UMBRAL_FILE, 'r') as f:
        umbral = json.load(f)['umbral']
    print(f"✅ Umbral cargado: {umbral:.2f}")
    
    return modelo, umbral

def cargar_preprocesador():
    """Carga el preprocesador guardado"""
    
    from config import MODELS_DIR
    preprocessor_path = MODELS_DIR / "preprocessor.pkl"
    preprocessor = joblib.load(preprocessor_path)
    print(f"✅ Preprocesador cargado: {preprocessor_path}")
    
    return preprocessor

def predecir_desde_csv(ruta_csv):
    """Predice churn desde un archivo CSV"""
    
    # 1. Cargar modelo, umbral y preprocesador
    modelo, umbral = cargar_modelo_y_umbral()
    preprocessor = cargar_preprocesador()
    
    # 2. Cargar datos nuevos
    df_nuevos = pd.read_csv(ruta_csv)
    print(f"📂 Datos cargados: {df_nuevos.shape[0]} registros, {df_nuevos.shape[1]} columnas")
    
    # 3. Aplicar preprocesamiento (igual que en entrenamiento)
    X_transformado = preprocessor.transform(df_nuevos)
    
    # 4. Calcular probabilidades
    probabilidades = modelo.predict_proba(X_transformado)[:, 1]
    
    # 5. Aplicar umbral
    predicciones = (probabilidades >= umbral).astype(int)
    
    # 6. Crear resultados
    resultados = df_nuevos.copy()
    resultados['probabilidad_churn'] = probabilidades
    resultados['prediccion_churn'] = predicciones
    resultados['recomendacion'] = resultados['prediccion_churn'].map({
        1: '🔴 OFERTA DE RETENCIÓN',
        0: '🟢 SIN ACCIÓN'
    })
    
    return resultados

def guardar_resultados(resultados, nombre_archivo="predicciones_resultados.csv"):
    """Guarda los resultados en un archivo CSV"""
    resultados.to_csv(nombre_archivo, index=False)
    print(f"✅ Resultados guardados en: {nombre_archivo}")
    return nombre_archivo
def predecir_desde_csv(ruta_csv):
    """Predice churn desde un archivo CSV"""
    
    # 1. Cargar modelo, umbral y preprocesador
    modelo, umbral = cargar_modelo_y_umbral()
    preprocessor = cargar_preprocesador()
    
    # 2. Cargar datos nuevos
    df_nuevos = pd.read_csv(ruta_csv)
    print(f"📂 Datos cargados: {df_nuevos.shape[0]} registros, {df_nuevos.shape[1]} columnas")
    
    # ✅ 3. LIMPIAR DATOS (igual que en entrenamiento)
    print("🔧 Limpiando datos...")
    df_nuevos = df_nuevos.copy()
    
    # Limpiar TotalCharges (convertir a numérico)
    if 'TotalCharges' in df_nuevos.columns:
        df_nuevos['TotalCharges'] = pd.to_numeric(df_nuevos['TotalCharges'], errors='coerce')
        df_nuevos['TotalCharges'].fillna(df_nuevos['TotalCharges'].median(), inplace=True)
    
    # Reemplazar strings vacíos por NaN
    df_nuevos = df_nuevos.replace(r'^\s*$', np.nan, regex=True)
    
    # Llenar NaN en columnas categóricas con la moda
    for col in df_nuevos.select_dtypes(include=['object']).columns:
        if df_nuevos[col].isnull().any():
            moda = df_nuevos[col].mode()[0] if not df_nuevos[col].mode().empty else 'Desconocido'
            df_nuevos[col].fillna(moda, inplace=True)
    
    print("✅ Datos limpios")
    
    # 4. Aplicar preprocesamiento
    X_transformado = preprocessor.transform(df_nuevos)
    
    # 5. Calcular probabilidades
    probabilidades = modelo.predict_proba(X_transformado)[:, 1]
    
    # 6. Aplicar umbral
    predicciones = (probabilidades >= umbral).astype(int)
    
    # 7. Crear resultados
    resultados = df_nuevos.copy()
    resultados['probabilidad_churn'] = probabilidades
    resultados['prediccion_churn'] = predicciones
    resultados['recomendacion'] = resultados['prediccion_churn'].map({
        1: '🔴 OFERTA DE RETENCIÓN',
        0: '🟢 SIN ACCIÓN'
    })
    
    return resultados
# ============================================
# EJECUCIÓN PRINCIPAL (si se corre este script)
# ============================================

if __name__ == "__main__":
    
    # Ruta del archivo CSV con datos nuevos
    # Cambia esto por la ruta de tu archivo
    ruta_csv = "data/raw/Telco_Customer_Churn.csv"
    
    # Predecir
    resultados = predecir_desde_csv(ruta_csv)
    
    # Mostrar resumen
    print("\n" + "="*60)
    print(" RESUMEN DE PREDICCIÓN")
    print("="*60)
    print(f"Total clientes evaluados: {len(resultados)}")
    print(f"Clientes en riesgo: {sum(resultados['prediccion_churn'])}")
    print(f"Porcentaje en riesgo: {sum(resultados['prediccion_churn'])/len(resultados)*100:.1f}%")
    
    # Guardar resultados
    guardar_resultados(resultados)
    
    # Mostrar clientes en riesgo
    clientes_riesgo = resultados[resultados['prediccion_churn'] == 1]
    if len(clientes_riesgo) > 0:
        print(f"\n TOP 10 CLIENTES CON MAYOR RIESGO:")
        top10 = clientes_riesgo.sort_values('probabilidad_churn', ascending=False).head(10)
        for i, row in top10.iterrows():
            print(f"  Cliente {i}: {row['probabilidad_churn']:.2%} → {row['recomendacion']}")
