
# ============================================
# MAIN - ORQUESTADOR PRINCIPAL DEL PROYECTO
# ============================================
# 
# Este archivo es el punto de entrada del proyecto.
# Ejecuta el entrenamiento completo del modelo.
#
# Uso desde terminal:
#   python main.py
#
# ============================================

import sys
from pathlib import Path

# Agregar src/ al path para poder importar
sys.path.append(str(Path(__file__).parent / "src"))

from train import run_training

def main():
    """Función principal que orquesta todo el proyecto"""
    
    print("="*60)
    print(" PROYECTO CHURN - PREDICCIÓN DE BAJA DE CLIENTES")
    print("="*60)
    print("\n Iniciando proceso de entrenamiento...\n")
    
    # Ejecutar entrenamiento
    modelo, preprocesador, metricas = run_training()
    
    print("\n" + "="*60)
    print(" PROCESO COMPLETADO")
    print("="*60)
    print("\n RESUMEN FINAL:")
    print(f"  Recall:    {metricas['recall']:.4f}")
    print(f"  Precisión: {metricas['precision']:.4f}")
    print(f"  F1:        {metricas['f1']:.4f}")
    print(f"  Accuracy:  {metricas['accuracy']:.4f}")
    print(f"  Umbral:    {metricas['umbral']:.2f}")
    
    print("\n ARCHIVOS GENERADOS:")
    print("   models/modelo_churn_xgboost.pkl")
    print("   models/umbral_churn.json")
    print("   models/columnas_entrenamiento.json")
    print("   models/preprocessor.pkl")
    
    print("\n LISTO PARA PRODUCCIÓN")
    print("   Para predecir nuevos datos usa:")
    print("   python predict_new_data.py")

if __name__ == "__main__":
    main()