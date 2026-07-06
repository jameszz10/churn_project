# ============================================
# CONFIGURACIÓN DEL PROYECTO
# ============================================

from pathlib import Path
import os

# Obtener ruta raíz del proyecto (donde está este archivo)
ROOT_DIR = Path(__file__).parent.parent

# Subcarpetas
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
NOTEBOOKS_DIR = ROOT_DIR / "notebooks"

# Archivos específicos
RAW_DATA_FILE = RAW_DATA_DIR / "Telco_Customer_Churn.csv"
PROCESSED_DATA_FILE = PROCESSED_DATA_DIR / "processed_data.csv"
MODEL_FILE = MODELS_DIR / "modelo_churn_xgboost.pkl"
UMBRAL_FILE = MODELS_DIR / "umbral_churn.json"
COLUMNS_FILE = MODELS_DIR / "columnas_entrenamiento.json"
METRICS_FILE = REPORTS_DIR / "metricas_modelo.csv"

# Parámetros del modelo
UMBRAL_FINAL = 0.30
TEST_SIZE = 0.30
RANDOM_STATE = 42
CV_FOLDS = 5

# Crear carpetas si no existen
for folder in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, REPORTS_DIR, NOTEBOOKS_DIR]:
    folder.mkdir(parents=True, exist_ok=True)
