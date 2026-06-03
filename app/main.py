import os
import duckdb
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# Inicializar aplicación FastAPI
app = FastAPI(
    title="Mangaty Analytics & AI Core API",
    description="Backend de IA local y consultas transaccionales/OLAP para el sistema integrador Mangaty.",
    version="1.0.0"
)

# Rutas globales de los artefactos persistidos
MODEL_CLF_PATH = "models/best_classifier_demographic.joblib"
MODEL_REG_PATH = "models/best_regressor_score.joblib"
DB_PATH = "mangaty.duckdb"

# Cargar modelos en memoria al iniciar el servidor para optimizar la latencia
if os.path.exists(MODEL_CLF_PATH) and os.path.exists(MODEL_REG_PATH):
    print("Cargando pipelines de Scikit-Learn en memoria...")
    model_classifier = joblib.load(MODEL_CLF_PATH)
    model_regressor = joblib.load(MODEL_REG_PATH)
else:
    print("Alerta: Los archivos binarios de los modelos (.joblib) no fueron encontrados.")
    model_classifier = None
    model_regressor = None

# Modelo de datos de entrada (Pydantic) para el Smart-Tagging automático
class MangaSubmission(BaseModel):
    title: str
    synopsis: str
    release_year: int = 2026

@app.get("/")
def root():
    return {
        "status": "online",
        "system": "Mangaty Core",
        "features": ["OLAP Aggregations via DuckDB", "NLP Inference via Scikit-Learn"]
    }

# =========================================================================
# ENDPOINT IA: Inferencia Predictiva Semántica (Dualidad del Proyecto)
# =========================================================================
@app.post("/ia/predict-manga")
def predict_manga_attributes(manga: MangaSubmission):
    if not model_classifier or not model_regressor:
        raise HTTPException(status_code=500, detail="Modelos de IA no inicializados en el servidor.")
    
    if not manga.synopsis.strip():
        raise HTTPException(status_code=400, detail="La sinopsis de la obra no puede estar vacía.")
    
    try:
        # 1. Ejecutar Inferencia de Clasificación (Smart-Tagging Automatizado)
        # Pasamos el texto plano directamente ya que el Pipeline de sklearn incluye el TfidfVectorizer
        pred_genre = model_classifier.predict([manga.synopsis])[0]
        
        # 2. Ejecutar Inferencia de Regresión (Predicción de Popularidad Teórica)
        # Construimos el DataFrame con las columnas exactas que espera el ColumnTransformer del pipeline de regresión
        input_data = pd.DataFrame([{
            "synopsis": manga.synopsis,
            "demographic": pred_genre, # Inyectamos la predicción anterior como feature estructural
            "release_year": manga.release_year
        }])
        
        pred_followers = model_regressor.predict(input_data)[0]
        
        # Formatear la respuesta de negocio para el Frontend (React/Go)
        return {
            "title": manga.title,
            "inferred_genre": pred_genre,
            "predicted_followers_baseline": max(0, int(round(pred_followers))),
            "system_recommendation_action": "Promocionar en Feed Emergente" if pred_followers > 10000 else "Indexación Estándar"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error interno en la inferencia: {str(e)}")

# =========================================================================
# ENDPOINT OLAP: Consultas de Negocio de Alta Velocidad (Métricas de Salud)
# =========================================================================
@app.get("/analytics/summary")
def get_platform_analytics():
    if not os.path.exists(DB_PATH):
        raise HTTPException(status_code=500, detail="Data Warehouse (DuckDB) no disponible.")
        
    try:
        con = duckdb.connect(DB_PATH, read_only=True)
        
        # Consulta OLAP 1: Volúmenes globales agregados en la tabla de hechos
        metrics = con.execute("""
            SELECT 
                COUNT(*) as total_transactions,
                SUM(tycoins_spent) as total_tycoins_volume,
                SUM(chapters_read) as total_chapters_consumed
            FROM fact_interactions
        """).fetchone()
        
        # Consulta OLAP 2: Agregación de transacciones financieras distribuidas por país del lector
        country_distribution = con.execute("""
            SELECT 
                u.country,
                ROUND(SUM(f.tycoins_spent), 2) as tycoins_revenue,
                COUNT(f.interaction_id) as total_reads
            FROM fact_interactions f
            JOIN dim_user u ON f.user_id = u.user_id
            GROUP BY u.country
            ORDER BY tycoins_revenue DESC
        """).df().to_dict(orient="records")
        
        con.close()
        
        return {
            "warehouse_status": "synced",
            "global_metrics": {
                "total_microtransacciones": metrics[0],
                "total_tycoins_circulantes": round(float(metrics[1]), 2),
                "total_capitulos_leidos": int(metrics[2])
            },
            "market_demographics": country_distribution
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error en la consulta analítica DuckDB: {str(e)}")