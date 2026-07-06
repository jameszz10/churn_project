
# 🚀 Proyecto Churn - Predicción de Baja de Clientes

Modelo de Machine Learning para predecir qué clientes de una empresa de telecomunicaciones tienen alto riesgo de darse de baja (churn).

---

## 📊 Resultados del Modelo

| Métrica | Valor |
|:---|:---|
| **Recall** | **76.9%** |
| **Precisión** | 51.9% |
| **Accuracy** | 79.7% |
| **F1** | 61.9% |
| **Umbral** | 0.30 |

---

## 📁 Estructura del Proyecto

churn_proyect/
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── src/
├── main.py
└── README.md


---

## 🚀 Instalación

```bash
pip install -r requirements.txt

python main.py

python predict_new_data.py --archivo data/nuevos_clientes.csv
