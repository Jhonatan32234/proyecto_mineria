# Declaración de Uso de Inteligencia Artificial Generativa

**Curso:** Minería de Datos — 9.° Cuatrimestre (UPCH 2026)  
**Profesor:** Ramses Camas Nájera  
**Alumno:** Jhonatan de Jesus Zuñiga Castro  
**Proyecto:** Mangaty Core Backend (Corte 1)

---

## Herramientas Utilizadas
- **Gemini / Claude:** Utilizados como copilotos de desarrollo para la estructuración de la arquitectura de software, refinamiento de expresiones regulares NLP y depuración de pipelines de Scikit-Learn.

## Componentes Generados o Sugeridos por la IA
1. **Esquema de Ingesta OLAP:** Estructura base de las sentencias `COPY` vectorizadas para DuckDB y simulación de transacciones atómicas en la tabla de hechos.
2. **Estructura del Microservicio:** Configuración de los endpoints asíncronos en FastAPI y el mapeo de tipos con Pydantic.
3. **Plantilla de UI Reactiva:** Lógica de componentes web y renderizado de gráficos de Plotly dentro de Streamlit.

## Mis Ajustes y Modificaciones
1. **Detección y Corrección de Quiebres Algorítmicos:** Durante las pruebas del pipeline de Machine Learning, detecté un quiebre crítico (`ValueError: This solver needs samples of at least 2 classes`). Identifiqué que la función sugerida inicialmente por la IA fallaba debido a la sensibilidad de mayúsculas/minúsculas en las etiquetas crudas de MangaDex, lo que provocaba que el 100% de los datos se categorizaran como 'Otros'. Modifiqué la lógica de preprocesamiento para estandarizar cadenas y filtrar las tres clases competitivas reales.
2. **Mitigación del Incumplimiento de Rúbrica:** Evalué críticamente que la primera versión del script solo entrenaba un algoritmo. Reescribí la sección de modelado construyendo un bucle iterativo para comparar `LogisticRegression` contra `RandomForestClassifier`, aplicando selección automatizada basada en la métrica adaptada `F1-Score (Weighted)`.
3. **Análisis Crítico de Métricas Imperfectas:** Comprendo y defiendo que el F1-Score de 0.00 en *Misterio/Thriller* se debe al desbalance severo intrínseco del dataset real (apenas 183 registros), y que el $R^2$ de 0.1449 en la regresión Ridge refleja la alta entropía de intentar predecir el éxito de mercado basándose exclusivamente en texto plano.

## Aspectos Técnicos No Dominados en su Totalidad
1. **Matriz de Características Dispersas (TF-IDF):** Aunque entiendo el cálculo matemático de la frecuencia de término e inversa de documento, me resulta complejo visualizar algebraicamente cómo interactúa el espacio multidimensional disperso (300 columnas de texto) al combinarse con las variables categóricas transformadas por el `OneHotEncoder` dentro del `ColumnTransformer` antes de pasar al estimador Ridge.
2. **Criterio de Impureza de Gini en Texto:** En el modelo RandomForestClassifier, entiendo conceptualmente la partición de árboles basada en la ganancia de información, pero me cuesta derivar matemáticamente cómo se calcula la reducción de impureza cuando la división se ejecuta sobre frecuencias decimales continuas de vectores TF-IDF en lugar de variables binarias tradicionales.