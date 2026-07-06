# ============================================
# ENTRENAMIENTO COMPLETO
# ============================================

from data_loader import load_raw_data, separate_target, clean_data
from preprocess import create_preprocessor
from model import define_xgboost_model, evaluate_model, save_model
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np
import sys
from pathlib import Path
from config import MODELS_DIR
import joblib

# Agregar src al path para importar config
sys.path.append(str(Path(__file__).parent))

def run_training():
    """Ejecuta todo el flujo de entrenamiento"""
    
    print("="*60)
    print("🚀 ENTRENAMIENTO MODELO CHURN")
    print("="*60)
    
    # 1. Cargar datos
    print("\n📂 Cargando datos...")
    df = load_raw_data()
    df = clean_data(df)
    X, y = separate_target(df)
    
    # 2. Separar train/test
    print("\n📊 Separando train/test...")
    from config import TEST_SIZE, RANDOM_STATE
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")
    
    # 3. Crear preprocesador
    print("\n🔧 Creando preprocesador...")
    preprocessor, _, _ = create_preprocessor(X_train)
    
    # 4. Transformar datos
    X_train_transformed = preprocessor.fit_transform(X_train)
    X_test_transformed = preprocessor.transform(X_test)
    
    # 5. Obtener nombres
    nombres_brutos = preprocessor.get_feature_names_out()
    nombres_limpios = [n.split('__', 1)[1] if '__' in n else n for n in nombres_brutos]
    
    # 6. Definir y entrenar modelo
    print("\n🤖 Entrenando modelo XGBoost...")
    model = define_xgboost_model()
    model.fit(X_train_transformed, y_train)
    print("✅ Modelo entrenado")
    
    # 7. Evaluar
    print("\n📊 Evaluando modelo...")
    from config import UMBRAL_FINAL
    metrics, y_pred, y_proba = evaluate_model(model, X_test_transformed, y_test, umbral=UMBRAL_FINAL)
    
    print(f"\n📈 RESULTADOS:")
    print(f"  Precisión: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  F1:        {metrics['f1']:.4f}")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  Umbral:    {metrics['umbral']:.2f}")
    
    # 8. Guardar modelo
    print("\n💾 Guardando modelo...")
    save_model(model, UMBRAL_FINAL, nombres_limpios)
    
    # ✅ GUARDAR PREPROCESADOR
    joblib.dump(preprocessor, MODELS_DIR / "preprocessor.pkl")
    print(f"✅ Preprocesador guardado: models/preprocessor.pkl")
    
    print("\n✅ Entrenamiento completado!")
    print(f"📁 Modelo guardado en: models/modelo_churn_xgboost.pkl")
    
    return model, preprocessor, metrics

if __name__ == "__main__":
    run_training()