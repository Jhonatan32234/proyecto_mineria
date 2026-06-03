
import streamlit as st
import requests
import pandas as pd
import plotly.express as px

# Configuración de la página estilo Dark Mode Manga
st.set_page_config(
    page_title="Mangaty - Dashboard Core",
    page_icon="",
    layout="wide"
)

API_URL = "http://127.0.0.1:8000"

st.title("Mangaty: Plataforma de Monetización e IA para Autores")
st.caption("Interfaz de Usuario Integrada - Control de Analíticas y Modelos Predictivos")
st.markdown("---")

# Crear pestañas para separar los roles de la aplicación
tab1, tab2 = st.tabs(["Panel del Autor (Predicción IA)", "Panel de Negocio (Métricas OLAP)"])

# =========================================================================
# PESTAÑA 1: INFERENCIA DE IA
# =========================================================================
with tab1:
    st.header("Publicación Inteligente (Smart-Tagging)")
    st.subheader("Sube tu obra y nuestra IA estimará su nicho de mercado")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        title = st.text_input("Título de la obra", placeholder="Ej. Love and Music")
        synopsis = st.text_area(
            "Sinopsis / Descripción Breve (en Inglés para coincidir con la base de MangaDex)", 
            placeholder="Ej. A high school girl falls in love with a secret musician...",
            height=150
        )
        year = st.number_input("Año de publicación", min_value=2000, max_value=2030, value=2026)
        
        btn_predict = st.button("Analizar con Inteligencia Artificial")
        
    with col2:
        if btn_predict:
            if not synopsis.strip() or not title.strip():
                st.error("Por favor, completa el título y la sinopsis antes de continuar.")
            else:
                with st.spinner("Procesando embeddings y texto semántico..."):
                    try:
                        # Petición HTTP POST al microservicio de FastAPI
                        payload = {"title": title, "synopsis": synopsis, "release_year": year}
                        response = requests.post(f"{API_URL}/ia/predict-manga", json=payload)
                        
                        if response.status_code == 200:
                            data = response.json()
                            
                            st.success("¡Análisis finalizado con éxito!")
                            
                            # Mostrar métricas en formato KPI Card visual
                            st.metric(label="Género Inferido por NLP", value=data["inferred_genre"])
                            st.metric(label="Base de Followers Estimada", value=f"{data['predicted_followers_baseline']:,} fans")
                            
                            # Alerta de acción recomendada por el sistema
                            action = data["system_recommendation_action"]
                            if "Promocionar" in action:
                                st.info(f"**Acción Automática:** {action}")
                            else:
                                st.warning(f"**Acción Automática:** {action}")
                                
                        else:
                            st.error(f"Error en la API: {response.json().get('detail')}")
                    except Exception as e:
                        st.error(f"No se pudo conectar con el Backend en {API_URL}. ¿Está encendido uvicorn? ({str(e)})")

# =========================================================================
# PESTAÑA 2: ANALÍTICAS OLAP
# =========================================================================
with tab2:
    st.header("Consola Analítica del Almacén de Datos (DuckDB)")
    st.subheader("Monitoreo de microtransacciones en el ecosistema de TyCoins")
    
    if st.button("Actualizar Métricas en Tiempo Real"):
        try:
            response = requests.get(f"{API_URL}/analytics/summary")
            if response.status_code == 200:
                res_data = response.json()
                metrics = res_data["global_metrics"]
                market = res_data["market_demographics"]
                
                # Renderizar tarjetas con las métricas acumuladas de la tabla de hechos
                kpi1, kpi2, kpi3 = st.columns(3)
                kpi1.dataframe(pd.DataFrame([metrics]).rename(columns={
                    "total_microtransacciones": "Operaciones Totales",
                    "total_tycoins_circulantes": "Volumen TyCoins",
                    "total_capitulos_leidos": "Capítulos Leídos"
                }))
                
                # Transformar distribución de países a DataFrame para graficar con Plotly
                df_market = pd.DataFrame(market)
                
                col_g1, col_g2 = st.columns(2)
                
                with col_g1:
                    st.write("####Ingresos Brutos por Mercado (TyCoins)")
                    fig_bar = px.bar(
                        df_market, 
                        x="country", 
                        y="tycoins_revenue", 
                        color="country",
                        labels={"country": "País", "tycoins_revenue": "Total TyCoins"},
                        template="plotly_dark"
                    )
                    st.plotly_chart(fig_bar, use_container_width=True)
                    
                with col_g2:
                    st.write("#### Distribución de Lectura (Capítulos)")
                    fig_pie = px.pie(
                        df_market, 
                        values="total_reads", 
                        names="country",
                        hole=0.4,
                        template="plotly_dark"
                    )
                    st.plotly_chart(fig_pie, use_container_width=True)
                    
            else:
                st.error("No se pudieron extraer las métricas del almacén de datos.")
        except Exception as e:
            st.error(f"Error de conexión: {str(e)}")