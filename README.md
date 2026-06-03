# Mangaty Core - Pipeline de Minería de Datos

Este repositorio contiene el pipeline completo de procesamiento, almacenamiento multidimensional y modelado predictivo para la plataforma **Mangaty**.

## Pasos para Reproducir

Sigue este orden exacto para reconstruir los resultados y levantar la aplicación:

### 1. Preparación del Entorno
```bash
pip install pandas numpy duckdb scikit-learn seaborn matplotlib joblib fastapi uvicorn streamlit plotly
```

### 2. Construcción del Data Warehouse (Capa de Datos)
Este script limpia los datos crudos y genera un modelo estrella en DuckDB.
```bash
python scripts/01_build_warehouse.py
```

### 3. Ejecución del EDA (Capa de Análisis)
Genera estadísticas descriptivas y gráficas de soporte analítico en `data/exports/`.
```bash
python scripts/00_run_eda.py
```

### 4. Entrenamiento y Comparación (Capa de Modelado)
Entrena modelos de regresión y clasificación, comparando algoritmos para seleccionar el mejor.
```bash
python scripts/02_train_models.py
```

### 5. Lanzamiento de la Aplicación (Capa de Presentación)
Primero, levanta el backend (API) y luego el frontend:
```bash
# Terminal 1 (Backend)
uvicorn app.main:app --reload
# Terminal 2 (Frontend)
streamlit run app/frontend.py
```