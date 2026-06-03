import os
import duckdb
import pandas as pd
import numpy as np

def build_mangadex_warehouse():
    print("=== INICIANDO PIPELINE DE DATOS REALES: MANGADEX ===")
    
    raw_path = "data/manga_raw.csv"
    
    if not os.path.exists(raw_path):
        print(f"⚠️ No se encontró {raw_path}. Creando una simulación con las columnas exactas de MangaDex para desarrollo...")
        os.makedirs("data", exist_ok=True)
        sample_data = {
            "name": [f"Manga Test Series {i}" for i in range(1, 1200)],
            "description": [
                "Un guerrero busca venganza en un mundo oscuro lleno de traición y batallas épicas." if i % 3 == 0 else
                "Una divertida comedia romántica escolar donde dos estudiantes se confiesan su amor." if i % 3 == 1 else
                None for i in range(1, 1200) # Nulos en descripción
            ],
            "tags": [
                "['Action', 'Fantasy', 'Shounen']" if i % 3 == 0 else 
                "['Romance', 'Comedy', 'Shoujo']" if i % 3 == 1 else 
                "['Drama', 'Psychological', 'Seinen']" for i in range(1, 1200)
            ],
            "rating": [float(np.random.uniform(4.5, 9.8)) if i % 12 != 0 else None for i in range(1, 1200)], # Nulos en rating
            "followers": [int(np.random.exponential(scale=5000)) for i in range(1, 1200)],
            "year": [int(np.random.choice([2020, 2021, 2022, 2023, 2024, None])) for i in range(1, 1200)] # Nulos en año
        }
        pd.DataFrame(sample_data).to_csv(raw_path, index=False)

    # 1. CARGA Y LIMPIEZA CRÍTICA (CAPA DE PREPROCESAMIENTO)
    print("Cargando dataset crudo de MangaDex...")
    df_raw = pd.read_csv(raw_path)
    
    print(f"Estructura inicial de MangaDex: {df_raw.shape[0]} filas, {df_raw.shape[1]} columnas.")
    
    # Manejo de datos faltantes:
    # - Si no hay descripción, el modelo NLP de clasificación fallará de inmediato. Por ende, removemos esas filas.
    df_clean = df_raw.dropna(subset=['description']).copy()
    
    # - Para el rating, imputamos los nulos con la mediana para no perder volumen de datos.
    median_rating = df_clean['rating'].median()
    df_clean['rating'] = df_clean['rating'].fillna(median_rating)
    
    # - Para el año, si es nulo, le asignamos un valor por defecto estructurado (ej. 2025 o año cero)
    df_clean['year'] = df_clean['year'].fillna(2025).astype(int)
    
    # Crear un ID numérico secuencial para usarlo como llave primaria relacional (PK)
    df_clean = df_clean.drop_duplicates(subset=['name']).reset_index(drop=True)
    df_clean['manga_id'] = df_clean.index + 1
    
    # Extraer una "Categoría Clave" inferida del string de tags para la clasificación posterior
    def extract_main_genre(tag_string):
        if not isinstance(tag_string, str): 
            return "Drama/Otros"
        
        # Convertimos a minúsculas para evitar problemas de mayúsculas/minúsculas
        tag_lower = tag_string.lower()
        
        if "action" in tag_lower or "adventure" in tag_lower or "shounen" in tag_lower:
            return "Accion/Aventura"
        elif "romance" in tag_lower or "comedy" in tag_lower or "shoujo" in tag_lower:
            return "Romance/Comedia"
        elif "thriller" in tag_lower or "mystery" in tag_lower or "horror" in tag_lower or "seinen" in tag_lower:
            return "Misterio/Thriller"
        else:
            return "Drama/Otros"
    
    df_clean['target_demographic'] = df_clean['tags'].apply(extract_main_genre)
    
    print(f"Estructura purificada para el Warehouse: {df_clean.shape[0]} registros válidos.")

    # 2. GENERACIÓN DE LAS TABLAS DE DIMENSIONES (ESQUEMA ESTRELLA)
    print("Estructurando tablas para el modelo multidimensional...")
    
    # Dimensión Manga
    dim_manga = df_clean[['manga_id', 'name', 'description', 'target_demographic', 'year']].rename(columns={
        'name': 'title',
        'description': 'synopsis',
        'target_demographic': 'demographic',
        'year': 'release_year'
    })
    dim_manga.to_csv("data/dim_manga_clean.csv", index=False)
    
    # Dimensión Tiempo (365 días para simulaciones de negocio analíticas en Mangaty)
    dates = pd.date_range(start="2026-01-01", end="2026-12-31")
    dim_time = pd.DataFrame({
        "time_id": range(1, len(dates) + 1),
        "date_key": dates.strftime("%Y-%m-%d"),
        "month": dates.month,
        "quarter": dates.quarter,
        "year_analytics": dates.year
    })
    dim_time.to_csv("data/dim_time_clean.csv", index=False)
    
    # Dimensión Usuarios de la plataforma Mangaty (500 usuarios para simular transacciones de TyCoins)
    rng = np.random.default_rng(42)
    countries = ["México", "Colombia", "Argentina", "Chile", "Perú"]
    dim_user = pd.DataFrame({
        "user_id": range(1, 501),
        "country": [rng.choice(countries) for _ in range(500)],
        "user_tier": [rng.choice(["Gratuito", "Premium TyCoin Pro"], p=[0.7, 0.3]) for _ in range(500)]
    })
    dim_user.to_csv("data/dim_user_clean.csv", index=False)
    
    # Tabla de Hechos: Interacciones analíticas de la billetera digital de Mangaty
    print("Simulando registros atómicos en la Tabla de Hechos (fact_interactions)...")
    interactions = []
    manga_ids = dim_manga['manga_id'].values
    user_ids = dim_user['user_id'].values
    time_ids = dim_time['time_id'].values
    
    for idx in range(1, 20001): # 20,000 registros para un cubo OLAP robusto
        chapters = int(rng.integers(1, 12))
        # Vinculamos las medidas dollars_sold (TyCoins gastados) y rating real heredado de MangaDex
        interactions.append({
            "interaction_id": idx,
            "manga_id": int(rng.choice(manga_ids)),
            "user_id": int(rng.choice(user_ids)),
            "time_id": int(rng.choice(time_ids)),
            "tycoins_spent": round(float(chapters * rng.uniform(0.10, 0.35)), 2),
            "chapters_read": chapters
        })
    pd.DataFrame(interactions).to_csv("data/fact_interactions_clean.csv", index=False)

    # 3. CONEXIÓN E INGESTA COLUMNAR EN DUCKDB
    print("\nAbriendo conexión persistente con 'mangaty.duckdb'...")
    con = duckdb.connect("mangaty.duckdb")
    
    # Limpieza idempotente
    con.execute("DROP TABLE IF EXISTS fact_interactions;")
    con.execute("DROP TABLE IF EXISTS dim_time;")
    con.execute("DROP TABLE IF EXISTS dim_manga;")
    con.execute("DROP TABLE IF EXISTS dim_user;")
    
    # Definición formal de esquemas DDL con constraints relacionales
    con.execute("""
        CREATE TABLE dim_time (
            time_id INTEGER PRIMARY KEY,
            date_key DATE, month INTEGER, quarter INTEGER, year_analytics INTEGER
        );
    """)
    con.execute("""
        CREATE TABLE dim_manga (
            manga_id INTEGER PRIMARY KEY,
            title VARCHAR(250),
            synopsis TEXT,
            demographic VARCHAR(50),
            release_year INTEGER
        );
    """)
    con.execute("""
        CREATE TABLE dim_user (
            user_id INTEGER PRIMARY KEY, country VARCHAR(100), user_tier VARCHAR(100)
        );
    """)
    con.execute("""
        CREATE TABLE fact_interactions (
            interaction_id INTEGER PRIMARY KEY,
            manga_id INTEGER REFERENCES dim_manga(manga_id),
            user_id INTEGER REFERENCES dim_user(user_id),
            time_id INTEGER REFERENCES dim_time(time_id),
            tycoins_spent DECIMAL(10,2),
            chapters_read INTEGER
        );
    """)
    
    # Carga masiva mediante Bulk Loading vectorizado
    print("Ejecutando sentencias COPY nativas de DuckDB...")
    con.execute("COPY dim_time FROM 'data/dim_time_clean.csv' (HEADER TRUE);")
    con.execute("COPY dim_manga FROM 'data/dim_manga_clean.csv' (HEADER TRUE);")
    con.execute("COPY dim_user FROM 'data/dim_user_clean.csv' (HEADER TRUE);")
    con.execute("COPY fact_interactions FROM 'data/fact_interactions_clean.csv' (HEADER TRUE);")
    
    total_records = con.execute("SELECT COUNT(*) FROM fact_interactions;").fetchone()[0]
    print(f"--> [ÉXITO] Warehouse relacional creado. {total_records} registros inyectados en la tabla de hechos.")
    con.close()

if __name__ == "__main__":
    build_mangadex_warehouse()