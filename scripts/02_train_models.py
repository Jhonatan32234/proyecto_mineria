import os
import duckdb
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, mean_squared_error, r2_score

def train_mangadex_models():
    print("=== INICIANDO ENTRENAMIENTO DE MODELOS REALES: MANGADEX ===")
    
    # 1. Extracción de características limpias desde DuckDB
    con = duckdb.connect("mangaty.duckdb")
    df_manga = con.execute("SELECT * FROM dim_manga").df()
    
    # Acoplamos los followers y rating reales desde el CSV crudo usando el título
    df_raw_data = pd.read_csv("data/manga_raw.csv")
    df_raw_data = df_raw_data.drop_duplicates(subset=['name'])
    
    df_manga = df_manga.merge(df_raw_data[['name', 'followers', 'rating']], left_on='title', right_on='name', how='left')
    
    # Tratamiento de nulos post-merge
    df_manga['followers'] = df_manga['followers'].fillna(0)
    df_manga['rating'] = df_manga['rating'].fillna(df_manga['rating'].median())
    con.close()
    
    os.makedirs("models", exist_ok=True)
    
    # =========================================================================
    # TAREA 1: CLASIFICACIÓN NLP (Predecir Género Temático por la Sinopsis)
    # =========================================================================
    print("\n--- Ejecutando Tarea 1: Clasificación de Género Semántico ---")
    
    # Filtramos las clases principales para asegurar un entrenamiento estable y balanceado
    df_clf = df_manga[df_manga['demographic'].isin(["Accion/Aventura", "Romance/Comedia", "Misterio/Thriller"])].copy()
    
    print(f"Distribución real de clases encontradas para entrenamiento:")
    print(df_clf['demographic'].value_counts())
    
    X_clf = df_clf["synopsis"]
    y_clf = df_clf["demographic"]
    
    # Partición limpia sin fuga de datos
    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
        X_clf, y_clf, test_size=0.25, random_state=42, stratify=y_clf
    )

    # Comparación de algoritmos (Exigencia de Rúbrica)
    models_to_compare = {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42)
    }

    best_f1 = 0
    best_pipe = None

    for name, model in models_to_compare.items():
        pipe = Pipeline([
            ('tfidf', TfidfVectorizer(max_features=300, stop_words='english')),
            ('model', model)
        ])
        pipe.fit(X_train_c, y_train_c)
        preds = pipe.predict(X_test_c)
        
        report = classification_report(y_test_c, preds, output_dict=True, zero_division=0)
        current_f1 = report['weighted avg']['f1-score']
        
        print(f"\n[Métricas] {name}: F1-Score (Weighted) = {current_f1:.4f}")
        
        if current_f1 > best_f1:
            best_f1 = current_f1
            best_pipe = pipe
            print(f"--> {name} es el nuevo mejor modelo.")

    joblib.dump(best_pipe, "models/best_classifier_demographic.joblib")
    print("--> Guardado exitoso: models/best_classifier_demographic.joblib")
    
    # =========================================================================
    # TAREA 2: REGRESIÓN DE POPULARIDAD (Predecir Followers Esperados)
    # =========================================================================
    print("\n--- Ejecutando Tarea 2: Regresión de Popularidad (Followers) ---")
    
    X_reg = df_manga[["synopsis", "demographic", "release_year"]]
    y_reg = df_manga["followers"]
    
    X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
        X_reg, y_reg, test_size=0.2, random_state=42
    )
    
    # Transformador compuesto para procesamiento en paralelo libre de Data Leakage
    preprocessor = ColumnTransformer(
        transformers=[
            ('text', TfidfVectorizer(max_features=150, stop_words='english'), 'synopsis'),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), ['demographic'])
        ],
        remainder='passthrough'
    )
    
    pipe_reg = Pipeline([
        ('pre', preprocessor),
        ('model', Ridge(alpha=10.0)) # Regularización L2 para controlar la dispersión del texto
    ])
    
    pipe_reg.fit(X_train_r, y_train_r)
    preds_reg = pipe_reg.predict(X_test_r)
    
    print(f"\n[Métricas] Evaluación del Error de Regresión (Ridge):")
    print(f"--> R² final en Prueba: {r2_score(y_test_r, preds_reg):.4f}")
    print(f"--> RMSE: {np.sqrt(mean_squared_error(y_test_r, preds_reg)):.2f} followers")
    
    joblib.dump(pipe_reg, "models/best_regressor_score.joblib")
    print("--> Guardado exitoso: models/best_regressor_score.joblib")
    print("\n=== PIPELINE DE MINERÍA DE DATOS COMPLETO Y CORREGIDO ===")

if __name__ == "__main__":
    train_mangadex_models()