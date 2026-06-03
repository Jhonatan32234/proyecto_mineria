import os
import duckdb
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def execute_mangaty_eda():
    print("=== INICIANDO ANÁLISIS EXPLORATORIO DE DATOS (EDA) ===")
    
    # Conectar al almacén relacional creado en el Paso 1
    if not os.path.exists("mangaty.duckdb"):
        print("⚠️ Error: El archivo mangaty.duckdb no existe. Ejecuta primero 01_build_warehouse.py")
        return
        
    con = duckdb.connect("mangaty.duckdb")
    df_manga = con.execute("SELECT * FROM dim_manga").df()
    
    # Acoplar popularidad continua para análisis de correlación y distribución
    df_raw = pd.read_csv("data/manga_raw.csv").drop_duplicates(subset=['name'])
    df_manga = df_manga.merge(df_raw[['name', 'followers']], left_on='title', right_on='name', how='left')
    df_manga['followers'] = df_manga['followers'].fillna(0)
    con.close()

    # Justificación de limpieza (para el reporte PDF)
    print("\n[Estadísticas] Conteo de valores nulos por columna:")
    print(df_manga.isnull().sum())

    os.makedirs("data/exports", exist_ok=True)
    sns.set_theme(style="darkgrid")
    
    # Gráfica 1: Distribución del Target de Clasificación (Sustento del desbalance)
    plt.figure(figsize=(10, 5))
    sns.countplot(
        data=df_manga, 
        y="demographic", 
        order=df_manga["demographic"].value_counts().index, 
        hue="demographic",
        palette="viridis",
        legend=False
    )
    plt.title("Distribución de Clases Semánticas en el Dataset Purificado")
    plt.xlabel("Cantidad de Obras")
    plt.ylabel("Géneros Inferidos")
    plt.tight_layout()
    plt.savefig("data/exports/eda_classification_target.png")
    plt.close()
    
    # Gráfica 2: Distribución de la Variable Continua (Sustento del comportamiento de la Regresión)
    plt.figure(figsize=(10, 5))
    sns.histplot(df_manga["followers"], bins=40, kde=True, color="crimson")
    plt.title("Distribución Asimétrica de Popularidad (Followers)")
    plt.xlabel("Número de Seguidores")
    plt.ylabel("Frecuencia de Mangas")
    plt.tight_layout()
    plt.savefig("data/exports/eda_regression_target.png")
    plt.close()
    
    # Gráfica 3: Relación Género vs Popularidad (Justifica usar el género como feature en la regresión)
    plt.figure(figsize=(10, 5))
    sns.boxplot(data=df_manga, x="followers", y="demographic", palette="magma", hue="demographic", legend=False)
    plt.xscale('log') # Escala logarítmica para ver mejor la dispersión
    plt.title("Dispersión de Popularidad por Género (Escala Log)")
    plt.xlabel("Seguidores (Log Scale)")
    plt.ylabel("Género")
    plt.tight_layout()
    plt.savefig("data/exports/eda_feature_relation.png")
    plt.close()

    print("--> [ÉXITO] Gráficas de soporte analítico exportadas a 'data/exports/'")
    print("    1. eda_classification_target.png")
    print("    2. eda_regression_target.png")
    print("    3. eda_feature_relation.png")

if __name__ == "__main__":
    execute_mangaty_eda()