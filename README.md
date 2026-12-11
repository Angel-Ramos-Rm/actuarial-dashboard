# Actuarial Dashboard

Plataforma analítica multipágina desarrollada en **Python** y **Streamlit** que unifica ingeniería de datos, inferencia estadística, aprendizaje automático supervisado y no supervisado, modelado actuarial (no vida, vida, solvencia, reservas y credibilidad) y análisis topológico de datos (TDA) con generación de reportes reproducibles.

---

## Tabla de contenidos

- [Características principales](#características-principales)
- [Arquitectura del proyecto](#arquitectura-del-proyecto)
- [Catálogo de módulos](#catálogo-de-módulos)
- [Instalación y ejecución](#instalación-y-ejecución)
- [Despliegue con Docker](#despliegue-con-docker)
- [Pruebas e integración continua](#pruebas-e-integración-continua)
- [Consideraciones técnicas](#consideraciones-técnicas)

---

## Características principales

* **Flujo analítico de extremo a extremo:** Ingesta de datos desde archivos planos o bases relacionales, limpieza interactiva, exploración estadística, modelado predictivo/actuarial y exportación de hallazgos en un mismo entorno.
* **Rigor cuantitativo y actuarial:** Implementación directa de estimadores clásicos y modernos (máxima verosimilitud, Cramér-Lundberg, Bühlmann-Straub, Chain-Ladder con error de Mack, GLM de frecuencia/severidad, cópulas y tablas de mortalidad).
* **Datasets sintéticos integrados:** Cada bloque analítico incluye generadores de datos sintéticos realistas (carteras de seguros, reclamaciones, triángulos de desarrollo, trayectorias de crédito y supervivencia) para probar cualquier módulo sin depender de archivos externos.
* **Reportes dinámicos:** Sistema transversal de captura de tablas, métricas y gráficos interactivos con exportación consolidada a HTML y PDF.

---

## Estructura del repositorio

```text
actuarial-dashboard/
├── app.py                              # Punto de entrada y portada principal de Streamlit
├── Dockerfile                          # Definición de imagen Docker para despliegue reproducible
├── README.md                           # Documentación general del proyecto
├── requirements.txt                    # Dependencias de producción
├── requirements-dev.txt                # Dependencias de desarrollo y testing
├── .gitignore                          # Exclusiones de control de versiones (cachés, entornos, datos y reportes)
├── .github/
│   └── workflows/
│       └── ci.yml                      # Pipeline de integración continua (pytest en GitHub Actions)
├── .streamlit/
│   └── config.toml                     # Configuración de tema visual y límites de carga
├── docs/
│   └── documento_te_rico_y_metodol_gico_actuarial_dashboard.md  # Fundamentación teórica y matemática
├── pages/                              # Módulos analíticos independientes (Streamlit multipágina)
│   ├── 01_Datos.py                     # Ingestión (CSV, Excel, JSON, Parquet, SQL), limpieza y sesiones
│   ├── 02_EDA.py                       # Análisis exploratorio y pruebas de hipótesis
│   ├── 03_Correlacion_Regresion.py     # Matrices de correlación y regresión OLS con diagnósticos
│   ├── 04_ML_Supervisado.py            # Clasificación, regresión, SHAP, SMOTE, AutoML y exportación .joblib
│   ├── 05_Clustering_PCA.py            # Reducción dimensional (PCA) y clustering (K-Means, Jerárquico, DBSCAN, GMM)
│   ├── 06_Distribuciones.py            # Ajuste de severidad/frecuencia y estimación de densidad por kernel (KDE)
│   ├── 07_Riesgo_MonteCarlo.py         # VaR, TVaR, Teoría de Valores Extremos (POT/GPD) y pérdida agregada
│   ├── 08_Copulas.py                   # Dependencia multivariada y de colas (Gaussiana, t-Student, Clayton)
│   ├── 09_GLM_Tarificacion.py          # Modelos Lineales Generalizados (frecuencia/severidad) y prima pura
│   ├── 10_Ruina.py                     # Modelo de Cramér-Lundberg, probabilidad de ruina y coeficiente de ajuste
│   ├── 11_Credibilidad.py              # Credibilidad de Bühlmann-Straub y sistemas Bonus-Malus Poisson-Gamma
│   ├── 12_Chain_Ladder.py              # Triángulos de desarrollo, reservas IBNR y error estándar de Mack
│   ├── 13_Markov.py                    # Cadenas de Markov discretas: transición, estacionariedad y absorción
│   ├── 14_Supervivencia.py             # Kaplan-Meier, Cox PH, ley de Gompertz-Makeham y funciones actuariales
│   ├── 15_Series_Tiempo.py             # Descomposición, pruebas ADF, SARIMA y suavizamiento Holt-Winters
│   ├── 16_Anomalias.py                 # Detección de atípicos con Isolation Forest y Local Outlier Factor (LOF)
│   ├── 17_TDA.py                       # Homología persistente (diagramas/barcodes) y embebido de Takens
│   └── 18_Reporte.py                   # Compilación de hallazgos y exportación de reporte HTML/PDF
├── tests/                              # Suite de pruebas automatizadas (pytest)
│   ├── conftest.py                     # Fixtures compartidos para las pruebas
│   ├── test_actuarial.py               # Pruebas unitarias de funciones matemáticas y actuariales
│   └── test_pages.py                   # Smoke tests de renderizado para los 18 módulos
└── utils/                              # Núcleo matemático, estadístico y de interfaz
    ├── __init__.py
    ├── actuarial.py                    # Implementaciones actuariales puras y simulación estocástica
    ├── copulas.py                      # Estimación y simulación de cópulas bivariadas
    ├── data.py                         # Pipeline de carga, validación, limpieza y datasets sintéticos
    ├── tda.py                          # Cálculo de complejos simpliciales y homología persistente
    └── ui.py                           # Componentes reutilizables y gestor de reporte en sesión
```
---

## Catálogo de módulos

### 1. Ciencia de Datos, Estadística y Aprendizaje Automático

| Módulo | Alcance metodológico |
| :--- | :--- |
| **01. Datos** | Carga desde CSV, Excel, JSON, Parquet o SQL (`SQLAlchemy`), tipado automático, imputación, tratamiento de atípicos y gestión de sesiones. |
| **02. EDA e Inferencia** | Estadística descriptiva, contraste de normalidad (Shapiro-Wilk), pruebas paramétricas y no paramétricas ($t$ de Welch, Mann-Whitney $U$, ANOVA, Kruskal-Wallis) y tablas de contingencia ($\chi^2$). |
| **03. Correlación y Regresión** | Matrices de correlación (Pearson, Spearman, Kendall) y regresión OLS con errores robustos, VIF, Breusch-Pagan y Durbin-Watson. |
| **04. ML Supervisado** | Entrenamiento y validación cruzada para clasificación y regresión (Lineales regularizados, Árboles, Random Forest, Gradient Boosting, XGBoost, KNN), balanceo con SMOTE, explicabilidad (permutación y SHAP), AutoML y serialización `.joblib`. |
| **05. Clustering y PCA** | Reducción de dimensionalidad mediante Análisis de Componentes Principales (PCA) y segmentación con K-Means, agrupamiento jerárquico aglomerativo, DBSCAN y Mezclas Gaussianas (GMM). |
| **15. Series de Tiempo** | Descomposición estacional, pruebas de estacionariedad (ADF), pronóstico con modelos SARIMA y suavizamiento exponencial Holt-Winters con evaluación *hold-out*. |
| **16. Detección de Anomalías** | Identificación no supervisada de observaciones atípicas mediante *Isolation Forest* y *Local Outlier Factor* (LOF). |
| **17. TDA** | Reconstrucción de espacios de fases mediante embebido de Takens y cálculo de homología persistente ($H_0, H_1$) con diagramas de persistencia y *barcodes*. |

### 2. Modelado Actuarial y Cuantitativo

| Módulo | Alcance metodológico |
| :--- | :--- |
| **06. Distribuciones** | Ajuste por máxima verosimilitud (Lognormal, Gamma, Weibull, Pareto, Poisson, Binomial Negativa) comparado mediante AIC, BIC y Kolmogorov-Smirnov, más estimación no paramétrica KDE. |
| **07. Riesgo y Monte Carlo** | Cálculo de $\text{VaR}_\alpha$ y $\text{TVaR}_\alpha$, Teoría de Valores Extremos mediante excesos sobre umbral (POT / Distribución Pareto Generalizada) y simulación del modelo colectivo $S = \sum_{i=1}^N X_i$ con deducibles y límites. |
| **08. Cópulas** | Modelado de estructura de dependencia no lineal y dependencia en colas mediante cópulas Gaussiana, $t$-Student y Clayton. |
| **09. GLM y Tarificación** | Modelos Lineales Generalizados para frecuencia (Poisson / Binomial Negativa con *offset* de exposición) y severidad (Gamma), extracción de relatividades y cálculo de prima pura. |
| **10. Teoría de la Ruina** | Proceso de excedente de Cramér-Lundberg, estimación del coeficiente de ajuste $R$ y cálculo/simulación de la probabilidad de ruina $\psi(u)$. |
| **11. Credibilidad** | Tarificación *a posteriori* mediante el modelo de credibilidad de Bühlmann-Straub y construcción de sistemas Bonus-Malus bajo esquema Poisson-Gamma. |
| **12. Chain-Ladder** | Triángulos de desarrollo incrementales/acumulados, proyección de reservas IBNR y cálculo del error cuadrático medio de predicción mediante el método de Mack. |
| **13. Cadenas de Markov** | Estimación de matrices de transición $P = (p_{ij})$, cálculo de distribución estacionaria $\pi P = \pi$, análisis de estados absorbentes y evolución temporal. |
| **14. Supervivencia y Vida** | Estimador de Kaplan-Meier, regresión de riesgos proporcionales de Cox, ajuste de mortalidad de Gompertz-Makeham y cálculo de valores actuariales presentes ($A_x$, $\ddot{a}_x$, $e_x$). |
| **18. Reporte Ejecutivo** | Consolidación interactiva de resultados seleccionados a lo largo de la sesión y exportación a HTML/PDF. |

---

## Instalación y ejecución

### Requisitos previos
* **Python 3.11** o superior.
* Se recomienda utilizar un entorno virtual (`venv`).

### Ejecución local

```bash
# 1. Clonar el repositorio
git clone https://github.com/Angel-Ramos-Rm/actuarial-dashboard.git
cd actuarial-dashboard

# 2. Crear y activar el entorno virtual
python -m venv .venv
source .venv/bin/activate        # En Windows: .venv\Scripts\activate

# 3. Instalar dependencias y ejecutar la aplicación
pip install -r requirements.txt
streamlit run app.py
```

La interfaz se abrirá automáticamente en `http://localhost:8501`.

---

## Despliegue con Docker

Para ejecutar el entorno de forma aislada y reproducible:

```bash
docker build -t actuarial-dashboard .
docker run -p 8501:8501 actuarial-dashboard
```

---

## Pruebas e integración continua

El repositorio incluye una batería de pruebas unitarias sobre las funciones actuariales y pruebas de humo sobre el renderizado de las páginas en `tests/`, ejecutadas automáticamente en cada *push* o *pull request* mediante GitHub Actions (`.github/workflows/ci.yml`).

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

---

## Consideraciones técnicas

* **Degradación elegante de dependencias:** Paquetes opcionales como `xgboost`, `shap`, `imbalanced-learn` y `ripser` están incluidos en `requirements.txt`. Si alguno no está presente en el entorno, el sistema deshabilita únicamente la funcionalidad específica sin afectar el resto de la plataforma.
* **Privacidad de datos:** Los datos cargados por el usuario permanecen exclusivamente en la memoria de sesión de Streamlit (`st.session_state`) y no se almacenan en disco ni se transmiten a servicios externos.




