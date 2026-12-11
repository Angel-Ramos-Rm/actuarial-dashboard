# Documento Teórico y Metodológico: Plataforma Analítica Actuarial y Cuantitativa (*Actuarial Dashboard*)

**Autor:** Angel Gabriel Ramos Mendoza 

---

## Resumen Ejecutivo

El presente tratado constituye el marco de referencia teórico, matemático, estadístico y metodológico de **Actuarial Dashboard**, una arquitectura computacional modular desarrollada en Python y Streamlit para el análisis cuantitativo integral de riesgos aseguradores, financieros, crediticios y demográficos.

A través de dieciocho módulos analíticos interconectados (`pages/01_Datos.py` a `pages/18_Reporte.py`) y un núcleo de cálculo científico desacoplado (`utils/`), la plataforma articula el ciclo de vida completo de la ciencia de datos aplicada a la actuaría: desde la ingestión, validación tipológica y depuración de estructuras de datos hasta la inferencia estadística, el aprendizaje automático supervisado y no supervisado con explicabilidad matemática, la tarificación *a priori* y *a posteriori*, el cálculo de reservas técnicas y su incertidumbre, la teoría clásica y moderna de la ruina, la modelación de dependencia no lineal mediante cópulas, los procesos estocásticos de Markov, las matemáticas actuariales de contingencias de vida y el análisis topológico de datos (TDA).

Este documento justifica formalmente el **porqué** (problemática estructural y limitaciones de los enfoques tradicionales), el **para qué** (objetivos científicos, pedagógicos y operativos, así como su impacto) y el **cómo** (derivaciones matemáticas, supuestos probabilísticos, algoritmos de estimación, protocolos de validación y metodología paso a paso de cada componente del sistema).

---

## Tabla de Contenidos

1. [El Porqué: Problemática, Brechas Epistemológicas y Contexto Operativo](#1-el-porqué-problemática-brechas-epistemológicas-y-contexto-operativo)
2. [El Para Qué: Objetivos, Alcance e Impacto Multidimensional](#2-el-para-qué-objetivos-alcance-e-impacto-multidimensional)
3. [El Cómo: Arquitectura Metodológica y Flujo de Trabajo Paso a Paso](#3-el-cómo-arquitectura-metodológica-y-flujo-de-trabajo-paso-a-paso)
4. [Fundamentos de Etapa I: Ingeniería de Datos, Inferencia Estadística y Econometría Lineal](#4-fundamentos-de-etapa-i-ingeniería-de-datos-inferencia-estadística-y-econometría-lineal)
5. [Fundamentos de Etapa II: Aprendizaje Estadístico, Reducción Dimensional y Detección de Anomalías](#5-fundamentos-de-etapa-ii-aprendizaje-estadístico-reducción-dimensional-y-detección-de-anomalías)
6. [Fundamentos de Etapa III: Teoría del Riesgo, Valores Extremos, Cópulas y Tarificación GLM](#6-fundamentos-de-etapa-iii-teoría-del-riesgo-valores-extremos-cópulas-y-tarificación-glm)
7. [Fundamentos de Etapa IV: Solvencia, Credibilidad, Reservas, Procesos de Markov y Contingencias de Vida](#7-fundamentos-de-etapa-iv-solvencia-credibilidad-reservas-procesos-de-markov-y-contingencias-de-vida)
8. [Fundamentos de Etapa V: Series Temporales y Análisis Topológico de Datos (TDA)](#8-fundamentos-de-etapa-v-series-temporales-y-análisis-topológico-de-datos-tda)
9. [Generación de Datos Sintéticos y Diseño Experimental](#9-generación-de-datos-sintéticos-y-diseño-experimental)
10. [Ingeniería de Software, Trazabilidad y Protocolos de Validación Matemática](#10-ingeniería-de-software-trazabilidad-y-protocolos-de-validación-matemática)
11. [Limitaciones Metodológicas y Líneas de Extensión Futura](#11-limitaciones-metodológicas-y-líneas-de-extensión-futura)
12. [Referencias Bibliográficas](#12-referencias-bibliográficas)

---

## 1. El Porqué: Problemática, Brechas Epistemológicas y Contexto Operativo

### 1.1 Fragmentación tecnológica y riesgo operativo en la práctica actuarial

En las instituciones aseguradoras, entidades de crédito, fondos de pensiones y consultorías actuariales, la modelación cuantitativa suele sufrir una severa fragmentación operativa y metodológica:

1. **Dependencia de hojas de cálculo no auditables:** Gran parte del cálculo de reservas, tablas de mortalidad y tarifas se ejecuta en libros de cálculo planos donde la lógica matemática está mezclada con los datos brutos. Esta práctica carece de control de versiones, dificulta la reproducibilidad y expone a las entidades a riesgos operativos críticos derivados de referencias rotas o errores silenciosos.
2. **Silos entre la estadística actuarial y la ciencia de datos moderna:** Tradicionalmente, las herramientas actuariales clásicas (triángulos de desarrollo, modelos de credibilidad, tablas de vida) residen en software propietario cerrado, mientras que el aprendizaje automático (*Machine Learning*), el análisis de series de tiempo y la geometría de datos se desarrollan en scripts aislados en Python o R sin comunicación con el flujo de negocio.
3. **Falta de trazabilidad entre diagnóstico y decisión:** Cuando un analista ejecuta múltiples pruebas estadísticas, ajustes de distribuciones y simulaciones de Monte Carlo en entornos inconexos, la consolidación de resultados en un informe técnico requiere transcripción manual, introduciendo sesgos de selección y pérdida de metadatos sobre los parámetros empleados.

### 1.2 Insuficiencia de los supuestos gaussianos y lineales ante el riesgo real

Desde el punto de vista estrictamente matemático, los fenómenos financieros, crediticios y siniestrales violan sistemáticamente los supuestos clásicos de normalidad, homocedasticidad e independencia lineal:

* **Asimetría extrema y colas pesadas (*heavy tails*):** Las severidades de siniestros (incendios, responsabilidad civil, gastos médicos mayores) y las pérdidas por incumplimiento crediticio presentan coeficientes de asimetría positivos elevados y decaimiento subexponencial o potencial (tipo Pareto). Aplicar estimadores basados en varianza muestral o cuantiles normales subestima dramáticamente el capital económico necesario para absorber eventos extremos.
* **Dependencia no lineal y contagio en colas (*tail dependence*):** Durante crisis financieras o eventos catastróficos simultáneos, activos o líneas de negocio que muestran baja correlación lineal en periodos normales exhiben una fuerte co-movilidad en los extremos. El coeficiente de correlación de Pearson $\rho$ es invariante únicamente bajo transformaciones afines crecientes y resulta ciego ante estructuras de dependencia asimétricas.
* **Heterogeneidad no observable y censura:** En carteras de crédito y seguros de vida, los individuos difieren en su propensión intrínseca al riesgo (fragilidad o heterogeneidad latente) y sus tiempos de permanencia están sujetos a censura por la derecha, lo que invalida promedios simples y exige modelos de credibilidad, supervivencia y cadenas de Markov.

### 1.3 Tensión entre capacidad predictiva e interpretabilidad regulatoria

En sectores altamente regulados (bajo marcos prudenciales como Solvencia II, IFRS 17 o normativas bancarias de reservas preventivas), los modelos deben ser explicables, monotónicos respecto a factores de riesgo clave y auditables por comités técnicos y reguladores. Adoptar algoritmos de caja negra sin mecanismos formales de atribución (como los valores de Shapley) o sin contraste contra modelos paramétricos interpretables (GLM) genera un vacío de gobernanza.

---

## 2. El Para Qué: Objetivos, Alcance e Impacto Multidimensional

### 2.1 Objetivo General

Diseñar, fundamentar e implementar una plataforma analítica multipágina abierta, reproducible y autocontenida que integre el preprocesamiento de datos, la inferencia estadística, el aprendizaje automático interpretable y la modelación actuarial estocástica en un flujo coherente, permitiendo transformar datos heterogéneos en métricas de riesgo, tarifas técnicas, reservas estocásticas y reportes ejecutivos auditables.

### 2.2 Objetivos Específicos

1. **Establecer un pipeline estandarizado de ingestión y depuración (`01_Datos` – `03_Correlacion_Regresion`):** Proveer herramientas interactivas de tipado, imputación estadística, tratamiento de valores atípicos, contraste de hipótesis paramétricas/no paramétricas y diagnóstico econométrico completo de modelos lineales.
2. **Integrar aprendizaje automático supervisado y no supervisado con explicabilidad formal (`04_ML_Supervisado`, `05_Clustering_PCA`, `16_Anomalias`):** Implementar flujos de validación cruzada, balanceo sintético de clases (SMOTE), segmentación multivariante, detección de anomalías y descomposición aditiva de predicciones mediante valores SHAP.
3. **Consolidar los pilares cuantitativos del seguro de No Vida, Vida y Solvencia (`06_Distribuciones` – `14_Supervivencia`):** Implementar estimación por máxima verosimilitud (MLE), estimación no paramétrica por núcleos (KDE), medidas coherentes de riesgo ($\text{VaR}$, $\text{TVaR}$), teoría de valores extremos (POT/GPD), cópulas paramétricas, tarificación mediante Modelos Lineales Generalizados (GLM), teoría de la ruina de Cramér-Lundberg, credibilidad de Bühlmann-Straub, reservas IBNR con error de Mack, cadenas de Markov discretas y cálculo actuarial de vida.
4. **Extender el análisis hacia dinámicas temporales y topología algebraica (`15_Series_Tiempo`, `17_TDA`):** Incorporar modelos estacionales SARIMA y Holt-Winters junto con reconstrucción de espacios de fases (embebido de Takens) y homología persistente para detectar estructuras geométricas y ciclos en datos complejos.
5. **Asegurar trazabilidad, privacidad y reproducibilidad (`18_Reporte`, `tests/`, `Dockerfile`):** Garantizar que todo análisis permanezca en memoria volátil de sesión sin exposición externa de datos, sea verificable mediante pruebas unitarias automatizadas y pueda compilarse en reportes estructurados HTML/PDF.

### 2.3 Impacto Académico, Científico y Profesional

* **Impacto formativo y académico:** Constituye un entorno experimental donde las demostraciones teóricas de probabilidad, estadística matemática, procesos estocásticos y cálculo actuarial cobran vida mediante simulación numérica y visualización interactiva, permitiendo contrastar resultados asintóticos frente a muestras finitas.
* **Impacto metodológico:** Demuestra cómo el desacoplamiento entre la capa matemática pura (`utils/`) y la interfaz declarativa (`pages/`) permite construir software científico mantenible, extensible y susceptible de verificación formal.
* **Impacto operativo:** Ofrece a analistas actuariales y de riesgo una estación de trabajo portátil capaz de ejecutar auditorías rápidas de carteras, calibrar distribuciones de pérdida, estimar suficiencia de capital y documentar hallazgos con rigor técnico.

---

## 3. El Cómo: Arquitectura Metodológica y Flujo de Trabajo Paso a Paso

### 3.1 Paradigma de diseño y separación de responsabilidades

La plataforma se estructura bajo una arquitectura de tres capas claramente delimitadas:

1. **Capa de Núcleo Matemático y Estadístico (`utils/actuarial.py`, `utils/copulas.py`, `utils/tda.py`):** Contiene exclusivamente funciones puras deterministas o estocásticas (con semilla controlable) que operan sobre estructuras vectorizadas de NumPy, SciPy y pandas, sin dependencias de interfaz gráfica.
2. **Capa de Gestión de Datos y Estado (`utils/data.py`, `utils/ui.py`):** Administra la ingestión multi-formato, la validación de esquemas, la generación de conjuntos de datos sintéticos, la persistencia en memoria de sesión (`st.session_state`) y el acumulador transversal de artefactos para el reporte ejecutivo.
3. **Capa de Presentación Analítica (`app.py`, `pages/01_*.py` – `pages/18_*.py`):** Implementa dieciocho módulos especializados que guían al usuario mediante controles paramétricos validados, advertencias sobre violación de supuestos y visualizaciones interactivas en Plotly.

### 3.2 Metodología operativa paso a paso

El flujo de trabajo recomendado dentro de la plataforma sigue una secuencia lógica de cinco fases:

* **Paso 1 — Ingestión y Gobernanza del Dato (`01_Datos`):** El usuario carga una fuente externa (CSV, Excel, JSON, Parquet o consulta SQL) o selecciona uno de los generadores sintéticos actuariales. Se inspeccionan tipos de datos, cardinalidad, porcentajes de valores faltantes y distribuciones marginales, aplicando transformaciones reproducibles antes de fijar el conjunto de trabajo activo.
* **Paso 2 — Diagnóstico Exploratorio e Inferencia (`02_EDA`, `03_Correlacion_Regresion`):** Se contrastan hipótesis sobre normalidad, igualdad de medias/medianas entre segmentos y asociación entre variables, identificando multicolinealidad, heterocedasticidad o relaciones no lineales que condicionarán la elección de modelos posteriores.
* **Paso 3 — Modelación Predictiva y Segmentación (`04_ML_Supervisado`, `05_Clustering_PCA`, `16_Anomalias`):** Si el problema requiere predicción supervisada (por ejemplo, probabilidad de incumplimiento o severidad esperada) o segmentación no supervisada de perfiles de riesgo, se entrenan y validan modelos con métricas fuera de muestra y explicación SHAP.
* **Paso 4 — Calibración Actuarial y Estocástica (`06_Distribuciones` – `15_Series_Tiempo`, `17_TDA`):** De acuerdo con la naturaleza del fenómeno (severidad individual, pérdida agregada, dependencia entre ramos, tarificación, solvencia, experiencia histórica de siniestros, reservas en triángulos, transiciones de estado crediticio, mortalidad o evolución temporal), se ejecutan los módulos especializados correspondientes.
* **Paso 5 — Síntesis y Comunicación Ejecutiva (`18_Reporte`):** A lo largo de cada etapa, el usuario anexa tablas, indicadores y gráficos relevantes al gestor de reporte mediante el componente `ui.add_to_report()`, consolidando al final un documento autocontenido exportable en HTML o PDF.

---

## 4. Fundamentos de Etapa I: Ingeniería de Datos, Inferencia Estadística y Econometría Lineal

### 4.1 Tratamiento matemático de datos faltantes y valores atípicos (`01_Datos.py`)

Sea $\mathbf{X} \in \mathbb{R}^{n \times p}$ una matriz de datos con posibles entradas faltantes codificadas bajo el mecanismo MCAR (*Missing Completely at Random*) o MAR (*Missing at Random*).

* **Imputación univariada:** Para una variable continua $X_j$, la imputación por mediana $\tilde{x}_j = F_{n,j}^{-1}(0.5)$ preserva la robustez frente a asimetría y colas pesadas en comparación con la media muestral $\bar{x}_j = \frac{1}{n_{\text{obs}}}\sum_{i \in \text{obs}} x_{ij}$, cuya varianza se infla ante valores extremos.
* **Detección de atípicos mediante cercas de Tukey y puntuación estándar:**
  * *Método no paramétrico (IQR):* Definidos los cuartiles muestrales $Q_1 = \hat{F}^{-1}(0.25)$ y $Q_3 = \hat{F}^{-1}(0.75)$, con $\text{IQR} = Q_3 - Q_1$, se consideran atípicas las observaciones fuera del intervalo:
    $$I_{\text{Tukey}} = \left[Q_1 - k \cdot \text{IQR},\; Q_3 + k \cdot \text{IQR}\right], \quad k = 1.5 \text{ (moderado) o } k = 3.0 \text{ (extremo)}$$
  * *Método paramétrico ($z$-score):* Bajo supuesto de localización-escala, $z_i = \frac{x_i - \bar{x}}{s}$, señalando observaciones con $|z_i| > \tau$ (típicamente $\tau = 3$).
* **Transformaciones de estabilización de varianza:** Para variables estrictamente positivas con sesgo derecho, se aplica $\tilde{x}_i = \ln(1 + x_i)$ o escalamiento afín min-max $x_i' = \frac{x_i - x_{\min}}{x_{\max} - x_{\min}} \in [0,1]$.

### 4.2 Contrastes de hipótesis paramétricos y no paramétricos (`02_EDA.py`)

Para evitar decisiones basadas en inspección visual subjetiva, el módulo implementa contrastes formales con cálculo exacto o asintótico del $p$-valor:

1. **Prueba de normalidad de Shapiro-Wilk:** Evalúa $H_0: X \sim \mathcal{N}(\mu, \sigma^2)$ mediante el cociente entre el estimador lineal insesgado óptimo de la varianza basado en estadísticos de orden $x_{(1)} \le \dots \le x_{(n)}$ y la varianza muestral:
   $$W = \frac{\left(\sum_{i=1}^n a_i x_{(i)}\right)^2}{\sum_{i=1}^n (x_i - \bar{x})^2}, \quad \mathbf{a}^\top = \frac{\mathbf{m}^\top \mathbf{V}^{-1}}{\left(\mathbf{m}^\top \mathbf{V}^{-1}\mathbf{V}^{-1}\mathbf{m}\right)^{1/2}}$$
   donde $\mathbf{m}$ y $\mathbf{V}$ son el vector de esperanzas y la matriz de covarianzas de los estadísticos de orden de una normal estándar.

2. **Comparación de dos muestras independientes:**
   * *Prueba $t$ de Welch (paramétrica sin igualdad de varianzas):* Contrasta $H_0: \mu_1 = \mu_2$ mediante:
     $$t = \frac{\bar{X}_1 - \bar{X}_2}{\sqrt{\frac{s_1^2}{n_1} + \frac{s_2^2}{n_2}}}, \qquad \nu \approx \frac{\left(\frac{s_1^2}{n_1} + \frac{s_2^2}{n_2}\right)^2}{\frac{(s_1^2/n_1)^2}{n_1 - 1} + \frac{(s_2^2/n_2)^2}{n_2 - 1}}$$
   * *Prueba $U$ de Mann-Whitney (no paramétrica):* Contrasta igualdad estocástica $\mathbb{P}(X_1 > X_2) = 0.5$ sumando los rangos $R_1$ de la primera muestra:
     $$U_1 = n_1 n_2 + \frac{n_1(n_1 + 1)}{2} - R_1$$

3. **Comparación de $k \ge 3$ grupos:**
   * *ANOVA de un factor:* Descompone la suma de cuadrados total $\text{SST} = \text{SSB} + \text{SSW}$, evaluando $F = \frac{\text{SSB}/(k-1)}{\text{SSW}/(N-k)} \sim F_{k-1, N-k}$ bajo $H_0$.
   * *Prueba de Kruskal-Wallis:* Extensión multivariante basada en rangos medios $\bar{R}_j$:
     $$H = \frac{12}{N(N+1)} \sum_{j=1}^k n_j \left(\bar{R}_j - \frac{N+1}{2}\right)^2 \xrightarrow{d} \chi^2_{k-1}$$

4. **Asociación entre variables categóricas:** Prueba $\chi^2$ de Pearson sobre tablas de contingencia $R \times C$ con frecuencias observadas $O_{rc}$ y esperadas bajo independencia $E_{rc} = \frac{O_{r\bullet} O_{\bullet c}}{N}$:
   $$\chi^2 = \sum_{r=1}^R \sum_{c=1}^C \frac{(O_{rc} - E_{rc})^2}{E_{rc}} \xrightarrow{d} \chi^2_{(R-1)(C-1)}$$

### 4.3 Correlación y Econometría de Regresión Lineal (`03_Correlacion_Regresion.py`)

#### Medidas de dependencia bivariada
* **Correlación lineal de Pearson:** $r_{XY} = \frac{\sum_{i=1}^n (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum_{i=1}^n (x_i - \bar{x})^2}\sqrt{\sum_{i=1}^n (y_i - \bar{y})^2}}$.
* **Correlación de rangos de Spearman:** $\rho_S = r_{\text{rg}(X), \text{rg}(Y)}$, invariante bajo cualquier transformación estrictamente monótona creciente.
* **Tau de Kendall:** $\tau_K = \frac{2}{n(n-1)} \sum_{i < j} \text{sgn}(x_i - x_j)\text{sgn}(y_i - y_j)$, medida de concordancia directamente vinculada a la calibración de cópulas.

#### Regresión Lineal Múltiple (MCO) y diagnósticos de Gauss-Markov
Dado el modelo lineal $\mathbf{y} = \mathbf{X}\boldsymbol{\beta} + \boldsymbol{\varepsilon}$ con $\text{rg}(\mathbf{X}) = p$:
$$\hat{\boldsymbol{\beta}} = (\mathbf{X}^\top \mathbf{X})^{-1}\mathbf{X}^\top \mathbf{y}, \qquad \mathbf{e} = \mathbf{y} - \mathbf{X}\hat{\boldsymbol{\beta}}$$

Para verificar el cumplimiento de los supuestos clásicos y corregir desviaciones:
1. **Multicolinealidad (VIF):** Para cada regresor $j$, se ajusta una regresión auxiliar sobre los $p-1$ regresores restantes obteniendo $R_j^2$, y se calcula $\text{VIF}_j = \frac{1}{1 - R_j^2}$. Valores $\text{VIF}_j > 10$ indican inflación severa de la varianza de $\hat{\beta}_j$.
2. **Heterocedasticidad (Breusch-Pagan y errores robustos HC3):** Se regresa el cuadrado de los residuos estandarizados $e_i^2 / \hat{\sigma}^2$ sobre $\mathbf{X}$; bajo $H_0$ de homocedasticidad, $\text{LM} = \frac{1}{2}\text{ESS}_{\text{aux}} \xrightarrow{d} \chi^2_{p-1}$. Cuando existe heterocedasticidad, se emplea el estimador consistente de MacKinnon-White (HC3):
   $$\widehat{\text{Var}}_{\text{HC3}}(\hat{\boldsymbol{\beta}}) = (\mathbf{X}^\top \mathbf{X})^{-1} \left(\sum_{i=1}^n \frac{e_i^2}{(1 - h_{ii})^2} \mathbf{x}_i \mathbf{x}_i^\top\right) (\mathbf{X}^\top \mathbf{X})^{-1}$$
   donde $h_{ii} = \mathbf{x}_i^\top (\mathbf{X}^\top \mathbf{X})^{-1} \mathbf{x}_i$ es el elemento diagonal de la matriz proyección (*hat matrix*).
3. **Autocorrelación serial (Durbin-Watson):** $d = \frac{\sum_{t=2}^n (e_t - e_{t-1})^2}{\sum_{t=1}^n e_t^2} \approx 2(1 - \hat{\rho}_1)$.

---

## 5. Fundamentos de Etapa II: Aprendizaje Estadístico, Reducción Dimensional y Detección de Anomalías

### 5.1 Aprendizaje Supervisado, Regularización y Explicabilidad (`04_ML_Supervisado.py`)

El módulo aborda problemas de **regresión** ($\mathcal{Y} \subseteq \mathbb{R}$) y **clasificación** ($\mathcal{Y} = \{0, 1, \dots, K-1\}$) mediante minimización del riesgo empírico regularizado:
$$\hat{f} = \arg\min_{f \in \mathcal{H}} \frac{1}{n} \sum_{i=1}^n \mathcal{L}(y_i, f(\mathbf{x}_i)) + \Omega(f)$$

#### Familias de algoritmos y regularización
* **Modelos lineales penalizados (Ridge / Lasso / Regresión Logística):**
  $$\Omega_{\text{Ridge}}(\boldsymbol{\beta}) = \lambda \Vert\boldsymbol{\beta}\Vert_2^2, \qquad \Omega_{\text{Lasso}}(\boldsymbol{\beta}) = \lambda \Vert\boldsymbol{\beta}\Vert_1$$
  La penalización $\ell_1$ induce esparsidad exacta ($\hat{\beta}_j = 0$) realizando selección automática de variables, mientras que $\ell_2$ estabiliza la inversión matricial en presencia de colinealidad.
* **Ensambles basados en árboles (Random Forest, Gradient Boosting, XGBoost):**
  * *Bagging (Random Forest):* Reduce la varianza de árboles profundos mediante promediado de $B$ estimadores entrenados sobre muestras *bootstrap* con subconjuntos aleatorios de $m \approx \sqrt{p}$ variables en cada división.
  * *Gradient Boosting / XGBoost:* Construcción aditiva $F_M(\mathbf{x}) = F_0(\mathbf{x}) + \eta \sum_{m=1}^M h_m(\mathbf{x})$, donde cada árbol $h_m$ ajusta el gradiente negativo de la función de pérdida $-\frac{\partial \mathcal{L}(y_i, F_{m-1}(\mathbf{x}_i))}{\partial F_{m-1}(\mathbf{x}_i)}$ con regularización sobre el número de hojas y pesos terminales.

#### Tratamiento de desbalanceo de clases (SMOTE)
En carteras de crédito o detección de fraude, la clase positiva (siniestro grave o impago) suele representar una fracción pequeña ($< 5\%$). Para evitar clasificadores triviales sesgados hacia la clase mayoritaria, SMOTE genera instancias sintéticas en la clase minoritaria seleccionando un vecino aleatorio $\mathbf{x}_{zi}$ entre los $k$ vecinos más cercanos de $\mathbf{x}_i$ y tomando combinaciones convexas:
$$\mathbf{x}_{\text{sint}} = \mathbf{x}_i + \lambda (\mathbf{x}_{zi} - \mathbf{x}_i), \quad \lambda \sim \mathcal{U}(0, 1)$$
aplicado estrictamente dentro de cada pliegue de entrenamiento durante la validación cruzada para impedir fuga de datos (*data leakage*).

#### Explicabilidad local y global mediante valores SHAP
Inspirado en la teoría de juegos cooperativos de Lloyd Shapley, el método SHAP (*SHapley Additive exPlanations*) expresa la desviación de la predicción respecto al valor esperado base $\phi_0 = \mathbb{E}[f(\mathbf{X})]$ como suma exacta de atribuciones individuales:
$$f(\mathbf{x}) = \phi_0 + \sum_{j=1}^p \phi_j(\mathbf{x}), \qquad \phi_j(\mathbf{x}) = \sum_{S \subseteq \{1,\dots,p\}\setminus\{j\}} \frac{|S|!\,(p - |S| - 1)!}{p!} \left[ \mathbb{E}[f(\mathbf{X}) \mid \mathbf{X}_{S \cup \{j\}} = \mathbf{x}_{S \cup \{j\}}] - \mathbb{E}[f(\mathbf{X}) \mid \mathbf{X}_S = \mathbf{x}_S] \right]$$
Esta descomposición satisface las propiedades axiomáticas de **eficiencia**, **simetría**, **nulidad** (*dummy*) y **aditividad**, permitiendo auditar qué factores impulsan individualmente la prima o el puntaje de riesgo de un asegurado o acreditado.

### 5.2 Reducción Dimensional y Segmentación No Supervisada (`05_Clustering_PCA.py`)

1. **Análisis de Componentes Principales (PCA):** Dada la matriz centrada y estandarizada $\mathbf{Z} \in \mathbb{R}^{n \times p}$ con matriz de correlación $\mathbf{R} = \frac{1}{n-1}\mathbf{Z}^\top \mathbf{Z}$, la descomposición espectral $\mathbf{R} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$ proporciona componentes ortogonales $\mathbf{T} = \mathbf{Z}\mathbf{V}$. La proporción de varianza explicada por los primeros $q$ componentes es $\frac{\sum_{j=1}^q \lambda_j}{\sum_{j=1}^p \lambda_j}$.
2. **K-Means:** Particiona $\mathbb{R}^p$ en $K$ celdas de Voronoi minimizando la inercia intra-cluster:
   $$\min_{\{C_k\}_{k=1}^K} \sum_{k=1}^K \sum_{\mathbf{x}_i \in C_k} \Vert\mathbf{x}_i - \boldsymbol{\mu}_k\Vert_2^2$$
3. **Agrupamiento Jerárquico Aglomerativo (Ward):** Fusiona iterativamente los pares de clusters $A, B$ que minimizan el incremento en la suma de cuadrados de error:
   $$\Delta(A, B) = \frac{|A|\,|B|}{|A| + |B|} \Vert\boldsymbol{\mu}_A - \boldsymbol{\mu}_B\Vert_2^2$$
4. **DBSCAN:** Clasifica puntos en núcleo, frontera y ruido según la cardinalidad de su vecindad $N_\varepsilon(\mathbf{x}) = \{\mathbf{y} : d(\mathbf{x}, \mathbf{y}) \le \varepsilon\} \ge \text{MinPts}$, descubriendo segmentos de forma arbitraria sin fijar $K$ *a priori*.
5. **Modelos de Mezclas Gaussianas (GMM):** Modela la densidad conjunta como combinación convexa de $K$ distribuciones normales multivariantes $p(\mathbf{x}) = \sum_{k=1}^K \pi_k \mathcal{N}(\mathbf{x} \mid \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k)$, estimando parámetros mediante el algoritmo Esperanza-Maximización (EM) y asignando probabilidades posteriores de pertenencia $\gamma_{ik} = \mathbb{P}(Z_i = k \mid \mathbf{x}_i)$.

### 5.3 Detección No Supervisada de Anomalías (`16_Anomalias.py`)

* **Isolation Forest:** Explota la propiedad geométrica de que las observaciones atípicas son pocas y distantes del grueso de la masa de probabilidad, por lo que requieren un número menor de cortes aleatorios ortogonales a los ejes para quedar aisladas en hojas de un árbol binario. Dado el número armónico $H(i) \approx \ln(i) + \gamma_{\text{Euler}}$ y la longitud media de búsqueda en un árbol binario de búsqueda $c(n) = 2H(n-1) - \frac{2(n-1)}{n}$, el índice de anomalía es:
  $$s(\mathbf{x}, n) = 2^{-\frac{\mathbb{E}[h(\mathbf{x})]}{c(n)}} \in (0, 1]$$
  donde $s \to 1$ indica anomalía severa, $s \approx 0.5$ observación normal y $s < 0.5$ región densa central.
* **Local Outlier Factor (LOF):** Mide la densidad relativa local comparando la densidad alcanzable local $\text{lrd}_k(\mathbf{x})$ con la de sus $k$ vecinos más cercanos:
  $$\text{LOF}_k(\mathbf{x}) = \frac{1}{|N_k(\mathbf{x})|} \sum_{\mathbf{o} \in N_k(\mathbf{x})} \frac{\text{lrd}_k(\mathbf{o})}{\text{lrd}_k(\mathbf{x})}$$
  permitiendo detectar anomalías locales en carteras con segmentos de distinta dispersión.

---

## 6. Fundamentos de Etapa III: Teoría del Riesgo, Valores Extremos, Cópulas y Tarificación GLM

### 6.1 Modelado de Severidad, Frecuencia y Densidad No Paramétrica (`06_Distribuciones.py`)

#### Estimación por Máxima Verosimilitud (MLE) y selección de modelos
Dada una muestra i.i.d. $x_1, \dots, x_n$ de una variable aleatoria de severidad o frecuencia con función de densidad/masa $f(x \mid \boldsymbol{\theta})$, se maximiza la log-verosimilitud:
$$\ell(\boldsymbol{\theta}) = \sum_{i=1}^n \ln f(x_i \mid \boldsymbol{\theta})$$
Se incluyen familias canónicas de la teoría actuarial:
* **Lognormal($\mu, \sigma$):** $f(x) = \frac{1}{x\sigma\sqrt{2\pi}}\exp\left(-\frac{(\ln x - \mu)^2}{2\sigma^2}\right)$, útil para severidades multiplicativas.
* **Gamma($\alpha, \beta$):** $f(x) = \frac{\beta^\alpha}{\Gamma(\alpha)} x^{\alpha - 1} e^{-\beta x}$, con cola exponencial moderada y familia exponencial natural para GLM.
* **Weibull($k, \lambda$):** $f(x) = \frac{k}{\lambda}\left(\frac{x}{\lambda}\right)^{k-1}\exp\left(-(x/\lambda)^k\right)$, subexponencial cuando $k < 1$.
* **Pareto Tipo II / Lomax($\alpha, \theta$):** $f(x) = \frac{\alpha \theta^\alpha}{(x + \theta)^{\alpha + 1}}$, de cola pesada potencial ($\mathbb{E}[X^m] < \infty \iff \alpha > m$).
* **Poisson($\lambda$) y Binomial Negativa($r, p$):** Modelan conteos de siniestros con equidispersión ($\text{Var}(N) = \mathbb{E}[N]$) y sobredispersión ($\text{Var}(N) = \mu + \frac{\mu^2}{r} > \mu$), respectivamente.

Para penalizar la sobreparametrización y contrastar el ajuste global, se calculan:
$$\text{AIC} = 2k - 2\ell(\hat{\boldsymbol{\theta}}), \qquad \text{BIC} = k\ln(n) - 2\ell(\hat{\boldsymbol{\theta}}), \qquad D_n = \sup_{x \in \mathbb{R}} |F_n(x) - F(x \mid \hat{\boldsymbol{\theta}})|$$

#### Estimación de Densidad por Kernel (KDE)
Cuando ninguna familia paramétrica captura bimodalidades o estructuras empíricas complejas, se construye el estimador de Parzen-Rosenblatt:
$$\hat{f}_h(x) = \frac{1}{nh} \sum_{i=1}^n K\left(\frac{x - x_i}{h}\right)$$
donde $K(\cdot)$ es un núcleo simétrico no negativo que integra a $1$ y $h > 0$ es el ancho de banda (*bandwidth*) seleccionado mediante la regla óptima de Silverman $h = 0.9 \min\left(\hat{\sigma}, \frac{\text{IQR}}{1.34}\right) n^{-1/5}$.

### 6.2 Medidas Coherentes de Riesgo, Valores Extremos y Modelo Colectivo (`07_Riesgo_MonteCarlo.py`)

#### Valor en Riesgo ($\text{VaR}$) y Valor en Riesgo de Cola ($\text{TVaR}$)
Para una variable aleatoria de pérdida $X$ con función de distribución $F_X$ y nivel de confianza $\alpha \in (0, 1)$:
$$\text{VaR}_\alpha(X) = \inf \{x \in \mathbb{R} : F_X(x) \ge \alpha\}$$
Dado que $\text{VaR}_\alpha$ no satisface el axioma de **subaditividad** ($\text{VaR}_\alpha(X + Y) \le \text{VaR}_\alpha(X) + \text{VaR}_\alpha(Y)$) en distribuciones asimétricas o de cola pesada, incumpliendo los axiomas de coherencia de Artzner et al., la plataforma calcula sistemáticamente el **Tail Value-at-Risk** (o *Expected Shortfall*):
$$\text{TVaR}_\alpha(X) = \frac{1}{1 - \alpha} \int_\alpha^1 \text{VaR}_u(X)\,du$$
que para distribuciones continuas coincide con la esperanza condicional en la cola $\mathbb{E}[X \mid X > \text{VaR}_\alpha(X)]$ y constituye una medida de riesgo plenamente coherente (monótona, invariante por traslación, positivamente homogénea y subaditiva).

#### Teoría de Valores Extremos (POT / Distribución Pareto Generalizada)
De acuerdo con el **Teorema de Pickands-Balkema-de Haan**, para una amplia clase de distribuciones en el dominio de atracción de valores extremos, la función de distribución de los excesos $F_u(y) = \mathbb{P}(X - u \le y \mid X > u)$ converge cuando el umbral $u \to x_F$ a la **Distribución Pareto Generalizada (GPD)**:
$$G_{\xi, \beta}(y) = \begin{cases} 1 - \left(1 + \frac{\xi y}{\beta}\right)^{-1/\xi}, & \xi \neq 0 \\ 1 - \exp\left(-\frac{y}{\beta}\right), & \xi = 0 \end{cases}$$
donde $\xi \in \mathbb{R}$ es el índice de cola (forma) y $\beta > 0$ el parámetro de escala. Estimados $(\hat{\xi}, \hat{\beta})$ por máxima verosimilitud sobre los $N_u$ excesos observados por encima de $u$, los cuantiles extremos para $\alpha > 1 - \frac{N_u}{n}$ se obtienen analíticamente mediante:
$$\widehat{\text{VaR}}_\alpha = u + \frac{\hat{\beta}}{\hat{\xi}}\left[\left(\frac{n}{N_u}(1 - \alpha)\right)^{-\hat{\xi}} - 1\right], \qquad \widehat{\text{TVaR}}_\alpha = \frac{\widehat{\text{VaR}}_\alpha}{1 - \hat{\xi}} + \frac{\hat{\beta} - \hat{\xi} u}{1 - \hat{\xi}} \quad (\xi < 1)$$

#### Modelo Colectivo de Riesgo con Modificaciones de Cobertura
La pérdida agregada de una cartera en un periodo se modela como suma aleatoria compuesta:
$$S = \sum_{i=1}^N Y_i, \qquad N \perp\!\!\!\perp \{Y_i\}_{i \ge 1}$$
Incorporando deducible ordinario $d \ge 0$ y límite máximo de cobertura $L > 0$ por evento, el pago de la aseguradora por cada siniestro bruto $X_i$ es:
$$Y_i = \min\big(\max(X_i - d, 0),\, L\big)$$
Mediante simulación Monte Carlo de $M$ escenarios independientes, se obtiene la distribución empírica completa de $S$, su esperanza $\mathbb{E}[S] = \mathbb{E}[N]\mathbb{E}[Y]$, su varianza $\text{Var}(S) = \mathbb{E}[N]\text{Var}(Y) + \text{Var}(N)(\mathbb{E}[Y])^2$ y el capital económico requerido $\text{VaR}_\alpha(S) - \mathbb{E}[S]$.

### 6.3 Modelado de Dependencia mediante Cópulas (`08_Copulas.py`, `utils/copulas.py`)

El **Teorema de Sklar (1959)** establece que para cualquier vector aleatorio $(X_1, X_2)$ con función de distribución conjunta $H(x_1, x_2)$ y marginales continuas $F_1, F_2$, existe una única función cópula $C : [0, 1]^2 \to [0, 1]$ tal que:
$$H(x_1, x_2) = C\big(F_1(x_1), F_2(x_2)\big)$$
La transformación integral de probabilidad $U_j = F_j(X_j) \sim \mathcal{U}(0,1)$ separa completamente el comportamiento marginal de la estructura pura de dependencia.

#### Calibración y propiedades de dependencia en cola
Los coeficientes de dependencia asintótica en la cola inferior ($\lambda_L$) y superior ($\lambda_U$) se definen como:
$$\lambda_L = \lim_{u \to 0^+} \mathbb{P}(U_2 \le u \mid U_1 \le u) = \lim_{u \to 0^+} \frac{C(u, u)}{u}, \qquad \lambda_U = \lim_{u \to 1^-} \mathbb{P}(U_2 > u \mid U_1 > u) = \lim_{u \to 1^-} \frac{1 - 2u + C(u, u)}{1 - u}$$

La plataforma calibra los parámetros de cada cópula invirtiendo su relación exacta con la $\tau$ de Kendall empírica:
1. **Cópula Gaussiana:** $C_\rho^{\text{Ga}}(u, v) = \Phi_\rho(\Phi^{-1}(u), \Phi^{-1}(v))$, calibrada mediante $\rho = \sin\left(\frac{\pi}{2}\tau\right)$. Presenta $\lambda_L = \lambda_U = 0$ para $|\rho| < 1$ (independencia asintótica extrema).
2. **Cópula $t$-Student:** $C_{\rho, \nu}^t(u, v) = t_{\rho, \nu}(t_\nu^{-1}(u), t_\nu^{-1}(v))$ con $\nu$ grados de libertad y $\rho = \sin\left(\frac{\pi}{2}\tau\right)$. Exhibe dependencia simétrica no nula en ambas colas:
   $$\lambda_L = \lambda_U = 2\, t_{\nu + 1}\left(-\sqrt{\frac{(\nu + 1)(1 - \rho)}{1 + \rho}}\right) > 0$$
3. **Cópula Arquimediana de Clayton:** Generada por $\varphi_\theta(t) = \frac{1}{\theta}(t^{-\theta} - 1)$ ($\theta > 0$):
   $$C_\theta^{\text{Cl}}(u, v) = \left(u^{-\theta} + v^{-\theta} - 1\right)^{-1/\theta}, \qquad \hat{\theta} = \frac{2\tau}{1 - \tau}$$
   Captura asimetría severa con concentración de dependencia en la cola inferior ($\lambda_L = 2^{-1/\theta}$, $\lambda_U = 0$), idónea para modelar incumplimientos conjuntos o caídas simultáneas de activos.

### 6.4 Tarificación *A Priori* mediante Modelos Lineales Generalizados (`09_GLM_Tarificacion.py`)

En la tarificación actuarial de carteras heterogéneas caracterizadas por covariables $\mathbf{x}_i \in \mathbb{R}^p$ y exposición al riesgo $e_i > 0$ (años-póliza), la prima pura se factoriza bajo independencia condicional entre frecuencia y severidad:
$$\Pi(\mathbf{x}_i) = \mathbb{E}[N_i \mid \mathbf{x}_i, e_i = 1] \cdot \mathbb{E}[X_i \mid \mathbf{x}_i]$$

1. **GLM de Frecuencia:** $N_i \sim \text{Poisson}(\mu_i)$ o $\text{Binomial Negativa}(\mu_i, \alpha)$ con enlace logarítmico y *offset* $\ln(e_i)$:
   $$\ln(\mu_i) = \ln(e_i) + \beta_0 + \sum_{j=1}^p x_{ij}\beta_j \implies \frac{\mu_i}{e_i} = \exp(\beta_0) \prod_{j=1}^p \exp(\beta_j)^{x_{ij}}$$
2. **GLM de Severidad:** Para pólizas con $N_i > 0$, la severidad media observada $\bar{X}_i$ se modela bajo distribución Gamma con función de varianza $V(\mu) = \mu^2$, ponderando cada observación por $w_i = N_i$ y enlace logarítmico $\ln(\mathbb{E}[\bar{X}_i]) = \gamma_0 + \mathbf{x}_i^\top \boldsymbol{\gamma}$.

La estructura multiplicativa resultante permite expresar la tarifa como una **tabla de relatividades** $\exp(\hat{\beta}_j + \hat{\gamma}_j)$ respecto al perfil base, garantizando transparencia regulatoria y fácil implementación comercial.

---

## 7. Fundamentos de Etapa IV: Solvencia, Credibilidad, Reservas, Procesos de Markov y Contingencias de Vida

### 7.1 Teoría de la Ruina de Cramér-Lundberg (`10_Ruina.py`)

El proceso estocástico de excedente de una compañía aseguradora en tiempo continuo $t \ge 0$ se define como:
$$U(t) = u + c t - \sum_{i=1}^{N(t)} X_i$$
donde:
* $u = U(0) \ge 0$ es el capital libre inicial (reserva de solvencia).
* $N(t)$ es un proceso de Poisson homogéneo de tasa $\lambda > 0$.
* $\{X_i\}_{i \ge 1}$ son severidades i.i.d. positivas con función de distribución $F_X$, media $\mu = \mathbb{E}[X]$ y función generadora de momentos $M_X(r) = \mathbb{E}[e^{rX}]$.
* $c = (1 + \theta)\lambda \mu$ es la tasa continua de cobro de primas, sujeta a la **condición de ganancia neta** $\theta > 0$.

#### Coeficiente de ajuste $R$ y cotas de ruina
Se define el tiempo de ruina $\tau(u) = \inf\{t \ge 0 : U(t) < 0\}$ y la probabilidad de ruina en horizonte infinito $\psi(u) = \mathbb{P}(\tau(u) < \infty)$. El **coeficiente de ajuste** $R > 0$ (exponente de Lundberg) es la única solución estrictamente positiva de:
$$g(r) = \lambda M_X(r) - \lambda - c r = 0$$
Este parámetro sintetiza el equilibrio entre volatilidad de severidades y margen de recargo $\theta$. Mediante argumentación de martingalas exponenciales ($\mathbb{E}[e^{-R U(t)}]$ es martingala), se demuestra:
1. **Desigualdad de Lundberg:** $\psi(u) \le e^{-Ru}$ para todo $u \ge 0$.
2. **Aproximación asintótica de Cramér-Lundberg:**
   $$\lim_{u \to \infty} e^{Ru} \psi(u) = \frac{\theta \mu}{M_X'(R) - (1 + \theta)\mu}$$
3. **Fórmula cerrada para severidades exponenciales ($X_i \sim \text{Exp}(1/\mu)$):** $R = \frac{\theta}{(1 + \theta)\mu}$ y:
   $$\psi(u) = \frac{1}{1 + \theta} \exp\left(-\frac{\theta}{1 + \theta}\frac{u}{\mu}\right)$$
4. **Simulación en horizonte finito $\psi(u, T) = \mathbb{P}(\tau(u) \le T)$:** La plataforma simula trayectorias exactas salto a salto (tiempos entre llegadas $\Delta T_k \sim \text{Exp}(\lambda)$), evaluando el capital únicamente en los instantes de siniestro, dado que entre saltos $U(t)$ crece deterministamente con pendiente $c > 0$.

### 7.2 Teoría de la Credibilidad de Bühlmann-Straub y Sistemas Bonus-Malus (`11_Credibilidad.py`)

#### Modelo no paramétrico de Bühlmann-Straub
Considérese una cartera con $I$ contratos o grupos de riesgo observados durante $n_i$ periodos. Para cada grupo $i$ y periodo $j$, se observa la siniestralidad normalizada $X_{ij}$ (por ejemplo, tasa de siniestralidad o costo por unidad de exposición) con peso/exposición conocida $w_{ij} > 0$. Condicionado a un parámetro de riesgo latente $\Theta_i$:
$$\mathbb{E}[X_{ij} \mid \Theta_i] = \mu(\Theta_i), \qquad \text{Var}(X_{ij} \mid \Theta_i) = \frac{\sigma^2(\Theta_i)}{w_{ij}}$$
Definidos los parámetros estructurales:
$$\mu = \mathbb{E}[\mu(\Theta_i)], \qquad v = \mathbb{E}[\sigma^2(\Theta_i)] \text{ (EPV)}, \qquad a = \text{Var}(\mu(\Theta_i)) \text{ (VHM)}$$
el mejor predictor lineal insesgado (BLUP) en sentido de error cuadrático medio mínimo de $\mu(\Theta_i)$ es:
$$P_i^{\text{cred}} = Z_i \bar{X}_{i\bullet} + (1 - Z_i)\mu, \qquad \bar{X}_{i\bullet} = \frac{\sum_{j=1}^{n_i} w_{ij} X_{ij}}{w_{i\bullet}}, \qquad Z_i = \frac{w_{i\bullet}}{w_{i\bullet} + \kappa}, \qquad \kappa = \frac{v}{a}$$

En la implementación empírica de `utils/actuarial.py`, los parámetros estructurales se estiman sin supuestos distribucionales mediante:
$$\hat{v} = \frac{\sum_{i=1}^I \sum_{j=1}^{n_i} w_{ij}(X_{ij} - \bar{X}_{i\bullet})^2}{\sum_{i=1}^I (n_i - 1)}, \qquad \hat{a} = \max\left(0,\; \frac{w_{\bullet\bullet}}{w_{\bullet\bullet}^2 - \sum_{i=1}^I w_{i\bullet}^2} \left[\sum_{i=1}^I w_{i\bullet}(\bar{X}_{i\bullet} - \bar{X}_{\bullet\bullet})^2 - (I - 1)\hat{v}\right]\right)$$

#### Sistema Bonus-Malus Bayesiano (Poisson-Gamma)
Si la frecuencia condicional es $N_{it} \mid \Theta_i \sim \text{Poisson}(\lambda \Theta_i)$ y la heterogeneidad *a priori* sigue $\Theta_i \sim \text{Gamma}(\alpha, \beta)$ con $\mathbb{E}[\Theta_i] = \alpha/\beta = 1$, por conjugación bayesiana la distribución *a posteriori* tras $t$ años con $K = \sum_{s=1}^t N_{is}$ siniestros es $\Theta_i \mid K \sim \text{Gamma}(\alpha + K, \beta + t)$, produciendo el factor de relatividad Bonus-Malus:
$$\text{Relatividad}(t, K) = \mathbb{E}[\Theta_i \mid K, t] = \frac{\alpha + K}{\beta + t}$$

### 7.3 Reservas Técnicas IBNR: Chain-Ladder y Error de Mack (`12_Chain_Ladder.py`)

Sea $\{C_{i,j} : 1 \le i \le I,\; 1 \le j \le I\}$ el triángulo de siniestros acumulados donde $i$ indexa el año de ocurrencia (origen) y $j$ el año de desarrollo, observado únicamente en el triángulo superior $i + j \le I + 1$.

#### Estimación puntual (Chain-Ladder determinista)
Los factores de desarrollo edad-a-edad ponderados por volumen se estiman como:
$$\hat{f}_j = \frac{\sum_{i=1}^{I - j} C_{i, j+1}}{\sum_{i=1}^{I - j} C_{i, j}}, \quad j = 1, \dots, I - 1$$
La proyección del siniestro último $\hat{C}_{i, I}$ y de la reserva para siniestros ocurridos pero no reportados o insuficientemente reservados ($\text{IBNR}$) para el año de origen $i \ge 2$ es:
$$\hat{C}_{i, I} = C_{i, I+1-i} \prod_{j = I + 1 - i}^{I - 1} \hat{f}_j, \qquad \hat{R}_i = \hat{C}_{i, I} - C_{i, I + 1 - i}, \qquad \hat{R}_{\text{total}} = \sum_{i=2}^I \hat{R}_i$$

#### Cuantificación de incertidumbre mediante el Modelo Estocástico de Mack (1993)
Bajo los tres supuestos libres de distribución de Mack:
1. $\mathbb{E}[C_{i, j+1} \mid C_{i,1}, \dots, C_{i,j}] = C_{i,j} f_j$,
2. Independencia entre años de origen $\{C_{i,1}, \dots, C_{i,I}\}$ para distintos $i$,
3. $\text{Var}(C_{i, j+1} \mid C_{i,1}, \dots, C_{i,j}) = C_{i,j} \sigma_j^2$,

se estiman los parámetros de varianza $\hat{\sigma}_j^2 = \frac{1}{I - j - 1} \sum_{i=1}^{I - j} C_{i,j}\left(\frac{C_{i,j+1}}{C_{i,j}} - \hat{f}_j\right)^2$ (extrapolando $\hat{\sigma}_{I-1}^2 = \min(\hat{\sigma}_{I-2}^4/\hat{\sigma}_{I-3}^2, \hat{\sigma}_{I-3}^2, \hat{\sigma}_{I-2}^2)$ cuando $j = I-1$). El error cuadrático medio de predicción para cada año de origen y para la reserva agregada viene dado por:
$$\widehat{\text{mse}}(\hat{R}_i) = \hat{C}_{i,I}^2 \sum_{j = I + 1 - i}^{I - 1} \frac{\hat{\sigma}_j^2}{\hat{f}_j^2}\left(\frac{1}{\hat{C}_{i,j}} + \frac{1}{\sum_{k=1}^{I - j} C_{k,j}}\right)$$
$$\widehat{\text{mse}}(\hat{R}_{\text{total}}) = \sum_{i=2}^I \left\{ \widehat{\text{mse}}(\hat{R}_i) + \hat{C}_{i,I} \left(\sum_{r = i + 1}^I \hat{C}_{r,I}\right) \sum_{j = I + 1 - i}^{I - 1} \frac{2\hat{\sigma}_j^2 / \hat{f}_j^2}{\sum_{k=1}^{I - j} C_{k,j}} \right\}$$
Este resultado resulta crucial para el cumplimiento de estándares como IFRS 17 (ajuste de riesgo por incertidumbre no financiera).

### 7.4 Cadenas de Markov Discretas (`13_Markov.py`)

Para datos longitudinales de trayectorias individuales (como migración de buckets de mora crediticia o estados de salud/incapacidad), se modela una cadena de Markov homogénea en tiempo discreto $\{X_t\}_{t \ge 0}$ sobre el espacio finito $E = \{1, \dots, m\}$:
$$\mathbb{P}(X_{t+1} = j \mid X_t = i, X_{t-1} = i_{t-1}, \dots, X_0 = i_0) = \mathbb{P}(X_{t+1} = j \mid X_t = i) = p_{ij}$$

1. **Estimador de máxima verosimilitud de la matriz de transición:** Contabilizando las transiciones observadas $n_{ij}$ entre periodos consecutivos $(t_k, t_{k+1})$ por identificador:
   $$\hat{p}_{ij} = \frac{n_{ij}}{\sum_{l=1}^m n_{il}}, \qquad \sum_{j=1}^m \hat{p}_{ij} = 1, \quad \hat{p}_{ij} \ge 0$$
2. **Distribución estacionaria (cadenas ergódicas):** Vector fila $\boldsymbol{\pi} = (\pi_1, \dots, \pi_m)$ obtenido resolviendo el sistema lineal sujeto a normalización:
   $$\boldsymbol{\pi}(P - I) = \mathbf{0}, \qquad \sum_{i=1}^m \pi_i = 1$$
3. **Teoría de absorción (cadenas absorbentes):** Si existen estados absorbentes ($p_{ii} = 1$, como *castigo/default definitivo* o *liquidación total*), reordenando los estados en transitorios ($T$) y absorbentes ($A$):
   $$P = \begin{pmatrix} Q & R \\ \mathbf{0} & I_a \end{pmatrix}$$
   donde $Q$ es subestocástica con radio espectral $\rho(Q) < 1$. Se calculan:
   * **Matriz fundamental:** $N = (I - Q)^{-1} = \sum_{k=0}^\infty Q^k$, donde $N_{ij}$ representa el número esperado de periodos que el proceso permanece en el estado transitorio $j$ partiendo de $i$ antes de ser absorbido.
   * **Tiempo esperado hasta absorción:** $\mathbf{t} = N \mathbf{1}$.
   * **Matriz de probabilidades de absorción:** $B = N R$, donde $B_{ik}$ es la probabilidad exacta de terminar en el estado absorbente $k$ dado el estado inicial $i$.

### 7.5 Análisis de Supervivencia y Matemáticas Actuariales de Vida (`14_Supervivencia.py`)

#### Análisis de supervivencia con censura por la derecha
Sea $T > 0$ el tiempo hasta el evento (fallo, cancelación o fallecimiento) y $C > 0$ el tiempo de censura, observándose $(Y_i, \delta_i)$ donde $Y_i = \min(T_i, C_i)$ y $\delta_i = \mathbb{I}(T_i \le C_i)$:
* **Estimador Producto-Límite de Kaplan-Meier:**
  $$\hat{S}(t) = \prod_{t_j \le t} \left(1 - \frac{d_j}{n_j}\right)$$
  donde $d_j$ es el número de eventos en el tiempo distinto $t_j$ y $n_j$ es el conjunto en riesgo inmediatamente antes de $t_j$.
* **Regresión de Riesgos Proporcionales de Cox:** Modela la función de riesgo instantáneo (*hazard rate*) $h(t \mid \mathbf{x}) = \lim_{\Delta t \to 0^+} \frac{\mathbb{P}(t \le T < t + \Delta t \mid T \ge t, \mathbf{x})}{\Delta t}$ como:
  $$h(t \mid \mathbf{x}) = h_0(t) \exp(\mathbf{x}^\top \boldsymbol{\beta})$$
  estimando $\hat{\boldsymbol{\beta}}$ mediante maximización de la log-verosimilitud parcial de Cox sin especificar paramétricamente el riesgo basal $h_0(t)$.

#### Ley de Gompertz-Makeham y Funciones Actuariales Presentes
Para modelar mortalidad humana adulta, se ajusta la fuerza de mortalidad de Gompertz-Makeham:
$$\mu_x = A + B c^x, \quad A \ge 0,\; B > 0,\; c > 1$$
integrando analíticamente para obtener la probabilidad de supervivencia a $t$ años de una vida de edad $x$:
$${}_t p_x = \exp\left(-\int_0^t \mu_{x+s}\,ds\right) = \exp\left(-At - \frac{B}{\ln c} c^x (c^t - 1)\right), \qquad {}_t q_x = 1 - {}_t p_x$$
A partir de la tabla de mortalidad resultante hasta la edad límite $\omega$ y una tasa de interés técnico efectivo anual $i > 0$ con factor de descuento $v = (1 + i)^{-1}$ y tasa de descuento $d = 1 - v$:
* **Seguro de vida entera pagadero al final del año de fallecimiento ($A_x$):**
  $$A_x = \sum_{k=0}^{\omega - x - 1} v^{k+1} \, {}_k p_x \, q_{x+k}$$
* **Renta vitalicia anticipada unitaria ($\ddot{a}_x$):**
  $$\ddot{a}_x = \sum_{k=0}^{\omega - x - 1} v^k \, {}_k p_x = \frac{1 - A_x}{d}$$
* **Esperanza completa de vida ($e_x$):** $e_x \approx \sum_{k=1}^{\omega - x} {}_k p_x + \frac{1}{2}$ (bajo hipótesis de distribución uniforme de muertes en cada año de edad).

---

## 8. Fundamentos de Etapa V: Series Temporales y Análisis Topológico de Datos (TDA)

### 8.1 Series Temporales: Estacionariedad, SARIMA y Holt-Winters (`15_Series_Tiempo.py`)

1. **Descomposición estacional:** Separación aditiva $Y_t = T_t + S_t + R_t$ o multiplicativa $Y_t = T_t \cdot S_t \cdot R_t$ mediante medias móviles centradas.
2. **Prueba de raíz unitaria Dickey-Fuller Aumentada (ADF):** Evalúa $H_0: \gamma = 0$ (presencia de raíz unitaria / no estacionariedad) en la regresión:
   $$\Delta Y_t = \alpha + \beta t + \gamma Y_{t-1} + \sum_{j=1}^p \delta_j \Delta Y_{t-j} + \varepsilon_t$$
3. **Modelos Autorregresivos Integrados de Media Móvil Estacionales — $\text{SARIMA}(p,d,q)(P,D,Q)_s$:**
   $$\Phi_P(B^s)\phi_p(B)(1 - B)^d (1 - B^s)^D Y_t = \Theta_Q(B^s)\theta_q(B)\varepsilon_t, \quad \varepsilon_t \sim \mathcal{WN}(0, \sigma^2)$$
   donde $B$ es el operador de retardo ($B Y_t = Y_{t-1}$) y $s$ es el periodo estacional.
4. **Suavizamiento Exponencial Triple (Holt-Winters):** Actualiza recursivamente nivel ($\ell_t$), tendencia ($b_t$) y componente estacional ($s_t$) con parámetros $(\alpha, \beta, \gamma) \in (0,1)^3$.
5. **Evaluación fuera de muestra (*hold-out*):** Sobre los últimos $h$ periodos reservados se calculan:
   $$\text{RMSE} = \sqrt{\frac{1}{h}\sum_{t=1}^h (y_t - \hat{y}_t)^2}, \qquad \text{MAE} = \frac{1}{h}\sum_{t=1}^h |y_t - \hat{y}_t|, \qquad \text{MAPE} = \frac{100\%}{h}\sum_{t=1}^h \left|\frac{y_t - \hat{y}_t}{y_t}\right|$$

### 8.2 Análisis Topológico de Datos — TDA (`17_TDA.py`, `utils/tda.py`)

El TDA estudia invariantes geométricos globales de los datos que son robustos ante deformaciones continuas, ruido y elección de coordenadas:

1. **Embebido de Takens (Reconstrucción de Espacio de Fases):** Dado un sistema dinámico observado mediante una única serie escalar $\{x_t\}_{t=1}^N$, el Teorema de Takens garantiza que, bajo condiciones genéricas, el mapeo de retardos con dimensión $d$ y paso $\tau$:
   $$\Phi_{d,\tau}(x_t) = (x_t, x_{t+\tau}, \dots, x_{t+(d-1)\tau}) \in \mathbb{R}^d$$
   preserva las propiedades topológicas (difeomorfismo) del atractor subyacente del sistema.
2. **Filtración de Vietoris-Rips:** Dada una nube finita de puntos $X \subset \mathbb{R}^d$ con métrica euclidiana y un parámetro de escala $\varepsilon \ge 0$, el complejo simplicial de Vietoris-Rips $\text{VR}_\varepsilon(X)$ contiene un $k$-símplice $[x_{i_0}, \dots, x_{i_k}]$ si y solo si $d(x_{i_a}, x_{i_b}) \le \varepsilon$ para todo $0 \le a < b \le k$. Para $\varepsilon_1 \le \varepsilon_2$, se obtiene la inclusión anidada $\text{VR}_{\varepsilon_1}(X) \hookrightarrow \text{VR}_{\varepsilon_2}(X)$.
3. **Homología Persistente ($H_0$ y $H_1$):** Calculando los grupos de homología con coeficientes en el cuerpo finito $\mathbb{Z}/2\mathbb{Z}$ a lo largo de la filtración:
   * $H_0$: Rastrea la fusión de **componentes conexas** (análoga topológica del agrupamiento jerárquico de enlace simple).
   * $H_1$: Rastrea el nacimiento ($b_i$) y muerte ($d_i$) de **ciclos o bucles unidimensionales** (periodicidades no lineales, ciclos económicos o estructuras anulares en el espacio de atributos).
   Cada generador se grafica en el **diagrama de persistencia** $(b_i, d_i)$ sobre la diagonal $b = d$; los puntos alejados de la diagonal poseen alta persistencia $p_i = d_i - b_i$ y representan rasgos topológicos estructurales frente al ruido topológico cercano a la diagonal.

---

## 9. Generación de Datos Sintéticos y Diseño Experimental

Para permitir la verificación inmediata, demostración pedagógica y pruebas reproducibles sin depender de información confidencial externa, el módulo `utils/data.py` implementa generadores estocásticos controlados por semilla (`np.random.default_rng`) que reproducen propiedades estilizadas de carteras reales:

| Conjunto Sintético | Estructura Probabilística Generadora | Módulos Destino Principales |
| :--- | :--- | :--- |
| **Cartera de Seguros (GLM / Severidad)** | Exposición $e_i \sim \mathcal{U}(0.2, 1.0)$, covariables de edad, zona y tipo de vehículo; frecuencia $N_i \sim \text{Poisson}(e_i \exp(\mathbf{x}_i^\top \boldsymbol{\beta}))$ con inflación de ceros y severidad condicional $X_i \sim \text{Lognormal}(\mu(\mathbf{x}_i), \sigma)$. | `02_EDA`, `04_ML`, `06_Distribuciones`, `07_Riesgo`, `09_GLM` |
| **Triángulo de Desarrollo IBNR** | Pagos incrementales acumulados con factores de desarrollo decrecientes hacia $1.0$ y ruido multiplicativo heterocedástico proporcional a $\sqrt{C_{i,j}}$ acorde con los supuestos de Mack. | `12_Chain_Ladder` |
| **Experiencia de Credibilidad** | Grupos de riesgo con parámetro latente $\Theta_i \sim \text{Gamma}$ y siniestralidad anual ponderada por exposición heterogénea $w_{ij}$. | `11_Credibilidad` |
| **Trayectorias Longitudinales de Crédito** | Panel multi-periodo por identificador con matriz de transición markoviana entre estados (`Vigente`, `Mora_30`, `Mora_60`, `Mora_90`, `Default`, `Liquidado`). | `13_Markov` |
| **Cohorte de Supervivencia y Vida** | Tiempos de fallo generados bajo ley de Gompertz-Makeham o riesgos proporcionales de Cox con censura administrativa aleatoria por la derecha. | `14_Supervivencia` |
| **Serie Temporal Estacional / Cíclica** | Combinación de tendencia determinista, componente armónica estacional, ruido autorregresivo y ciclos no lineales para pruebas espectrales y topológicas. | `15_Series_Tiempo`, `17_TDA` |

---

## 10. Ingeniería de Software, Trazabilidad y Protocolos de Validación Matemática

### 10.1 Aseguramiento de calidad mediante pruebas automatizadas (`tests/`)

La fiabilidad numérica de la plataforma se garantiza mediante una batería de pruebas unitarias e integración continua ejecutada en GitHub Actions (`.github/workflows/ci.yml`):

1. **Invariantes matemáticos en `tests/test_actuarial.py`:**
   * Conservación de masa de probabilidad en cadenas de Markov ($\sum_j P_{ij} = 1$, $\boldsymbol{\pi} P = \boldsymbol{\pi}$ y $\sum_i \pi_i = 1$).
   * Cotas de los factores de credibilidad de Bühlmann-Straub ($0 \le Z_i \le 1$) y convergencia al promedio colectivo cuando $w_{i\bullet} \to 0$.
   * Coherencia de reservas Chain-Ladder y positividad de los errores estándar de Mack.
   * Monotonía no creciente del estimador de Kaplan-Meier ($1 \ge \hat{S}(t_1) \ge \hat{S}(t_2) \ge 0$ para $t_1 < t_2$) y relación actuarial fundamental $A_x + d\,\ddot{a}_x = 1$.
   * Ordenamiento estricto de medidas de riesgo ($\text{VaR}_\alpha(X) \le \text{TVaR}_\alpha(X)$) y cumplimiento de la desigualdad de Lundberg $\psi(u) \le e^{-Ru}$.
2. **Pruebas de humo de interfaz en `tests/test_pages.py`:** Verificación automatizada mediante `streamlit.testing.v1.AppTest` de que cada uno de los dieciocho módulos inicializa, renderiza y procesa datos sintéticos sin excepciones en tiempo de ejecución.

### 10.2 Seguridad, privacidad y reproducibilidad

* **Aislamiento en memoria:** Todos los conjuntos de datos cargados por el usuario residen exclusivamente en `st.session_state` durante la vida del proceso de servidor; no se escriben archivos temporales en disco ni se realizan llamadas a APIs externas.
* **Contenerización:** El archivo `Dockerfile` fija la versión del intérprete Python y las dependencias exactas, permitiendo desplegar la plataforma de manera idéntica en entornos locales, servidores institucionales o infraestructura en la nube.

---

## 11. Limitaciones Metodológicas y Líneas de Extensión Futura

Con rigor científico, se explicitan las fronteras actuales del sistema y sus rutas naturales de expansión:

1. **Dimensionalidad de Cópulas:** El módulo `08_Copulas.py` implementa dependencia bivariada; su extensión natural hacia carteras de $d \ge 3$ líneas de negocio requiere la incorporación de **cópulas regulares en viña (*Vine Copulas*: C-Vine y D-Vine)** para capturar estructuras de dependencia condicional asimétrica en altas dimensiones.
2. **Triángulos Estocásticos por Bootstrap:** Complementar el método analítico de Mack en `12_Chain_Ladder.py` con el **Bootstrap sobre residuos de Pearson sobredispersos (ODP)** propuesto por England y Verrall, permitiendo obtener la distribución predictiva completa (cuantiles y $\text{TVaR}$) de las reservas IBNR.
3. **Modelos Multi-Estado en Tiempo Continuo:** Extender las cadenas de Markov discretas (`13_Markov.py`) hacia procesos de Markov en tiempo continuo mediante estimación de matrices generadoras de intensidades $Q$ ($\exp(Qt) = P(t)$) y ecuaciones diferenciales de Kolmogorov-Thiele para reservas matemáticas de seguros de salud e invalidez.
4. **Cálculo Diferencial Automático y Aceleración:** Incorporar estimación bayesiana completa mediante MCMC/NUTS para modelos jerárquicos de credibilidad y mortalidad estocástica (Lee-Carter).

