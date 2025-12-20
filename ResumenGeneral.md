Aquí tienes el contenido completo formateado en **Markdown (.md)**, listo para copiar y pegar en un archivo `README.md` o en tu documentación del proyecto.

```markdown
# DOCUMENTACIÓN EXHAUSTIVA DEL PROYECTO RL+HMM TRADING SYSTEM

## PARTE 1: PIPELINE COMPLETO Y METODOLOGÍA

### 1. INTRODUCCIÓN Y CONTEXTO DEL PROYECTO

#### 1.1 Objetivo Académico
Este proyecto constituye el trabajo final de un examen universitario que requiere la implementación de un sistema de predicción de estados de mercado financiero utilizando **Hidden Markov Models (HMM)** combinados con **Reinforcement Learning (RL)** para tomar decisiones de trading automáticas.

#### 1.2 Requisitos del Examen Cumplidos ✅

*   **a) Múltiples Fuentes de Datos (Mínimo 4)**
    *   ✅ 5 fuentes implementadas: Yahoo Finance, BCRP API, FRED API, Gestión.pe (web scraping), Investing.com
*   **b) Metodología CRISP-DM**
    *   ✅ **Business Understanding:** Definición del problema de trading
    *   ✅ **Data Understanding:** EDA con 15+ gráficos exploratorios
    *   ✅ **Data Preparation:** Pipeline completo de limpieza y feature engineering
    *   ✅ **Modeling:** HMM + RL + 10 modelos alternativos
    *   ✅ **Evaluation:** Métricas financieras (Sharpe, Sortino, Drawdown)
    *   ✅ **Deployment:** Scripts ejecutables desde línea de comandos
*   **c) Comparación de 10 Modelos Diferentes**
    *   ✅ 11 modelos implementados: HMM Gaussian, Random Forest, XGBoost, K-Means, GMM, SVM, Logistic Regression, Decision Tree, HMM Multinomial, LSTM/MLP, HMM Optimized
*   **d) Visualizaciones EDA**
    *   ✅ 15+ gráficos en `src/data/eda.py`

#### 1.3 Arquitectura General del Sistema

```text
┌─────────────────────────────────────────────────────────────────┐
│                    PIPELINE COMPLETO                             │
└─────────────────────────────────────────────────────────────────┘
          │
          ▼
┌─────────────────────┐
│  FASE 1: EXTRACCIÓN │  5 Fuentes de Datos
└─────────────────────┘
          │
          ▼
┌─────────────────────┐
│  FASE 2: LIMPIEZA   │  Imputación + Z-score + Feature Engineering
└─────────────────────┘
          │
          ▼
┌─────────────────────┐
│  FASE 3: HMM        │  Entrenamiento HMM Gaussiano (3 estados)
└─────────────────────┘
          │
          ▼
┌─────────────────────┐
│  FASE 4: BASELINES  │  4 Estrategias de comparación
└─────────────────────┘
          │
          ▼
┌─────────────────────┐
│  FASE 5: TUNING     │  10 Configuraciones de hiperparámetros
└─────────────────────┘
          │
          ▼
┌─────────────────────┐
│  FASE 6: EVALUACIÓN │  Mejor configuración vs Baselines
└─────────────────────┘
          │
          ▼
┌─────────────────────┐
│  FASE 7: 11 MODELOS │  Comparación unificada de predictores
└─────────────────────┘
```

---

## 2. PIPELINE COMPLETO DE DESARROLLO

### FASE 1: EXTRACCIÓN DE DATOS (Data Collection)

#### 2.1.1 Fuente 1: Yahoo Finance API
*   **Archivo:** `src/data/extraccion/yfinance_fetcher.py`
*   **Datos Extraídos:** Precio de cierre (Close), Volumen de transacciones (Volume), Precio máximo y mínimo del día (High, Low).
*   **Rol en el Sistema:** Proporciona las características principales del mercado (precio, volumen) que alimentan todos los modelos.

```python
df = yf.download('^SPBLPGPT', start='2020-01-01', end='2024-12-01')
```

#### 2.1.2 Fuente 2: BCRP API (Banco Central de Reserva del Perú)
*   **Archivo:** `src/data/extraccion/bcrp_fetcher.py`
*   **Datos Extraídos:** Tipo de cambio USD/PEN (`tasa_cambio_oficial`), Tasa de interés de referencia (`tasa_interes_referencia`).
*   **API Endpoint:** `url = f"https://estadisticas.bcrp.gob.pe/estadisticas/series/api/{serie}/json"`
*   **Rol en el Sistema:** Variables macroeconómicas que afectan el mercado de valores peruano.

#### 2.1.3 Fuente 3: FRED API (Federal Reserve Economic Data)
*   **Archivo:** `src/data/extraccion/fred_fetcher.py`
*   **Datos Extraídos:**
    *   US Treasury Yield 10Y (DGS10): Tasa de bonos del tesoro a 10 años.
    *   VIX (VIXCLS): Índice de volatilidad del mercado.
*   **Requisito:** `FRED_API_KEY` en `.env`.
*   **Rol en el Sistema:** Indicadores de riesgo global y volatilidad del mercado estadounidense.

#### 2.1.4 Fuente 4: Gestión.pe - Web Scraping + LLM Classification
*   **Archivos:** `src/data/extraccion/gestion_news_scraper.py`, `src/data/clasificacion_noticias/llm_sentiment_classifier.py`
*   **Proceso:**
    1.  **Scraping:** Extrae titulares de noticias económicas de Gestión.pe.
    2.  **LLM Classification:** Usa Google Gemini API para clasificar sentimiento (Positivo +1, Neutral 0, Negativo -1).
*   **Rol en el Sistema:** Incorpora análisis de sentimiento de noticias como feature adicional.

```python
model = genai.GenerativeModel('gemini-2.0-flash-exp')
response = model.generate_content(prompt)
# Output: "POSITIVO", "NEUTRAL", "NEGATIVO"
```

#### 2.1.5 Fuente 5: Investing.com (Placeholder)
*   **Archivo:** `src/data/extraccion/investing_fetcher.py`
*   **Estado:** Implementado pero no activo en pipeline principal (datos complementarios).

---

### FASE 2: TRANSFORMACIÓN Y LIMPIEZA (Data Preparation)

#### 2.2.1 Estrategia de Imputación
*   **Archivo:** `src/data/data_cleaning.py`
*   **Problemas Identificados:** Valores faltantes (NaN) en días no laborables, Outliers extremos en volumen.
*   **Soluciones Aplicadas:**
    1.  **Forward Fill:** Propagar último valor conocido (para datos macro).
        ```python
        df.fillna(method='ffill', inplace=True)
        ```
    2.  **Fill Zero:** Rellenar con 0 donde forward-fill no es apropiado.
    3.  **Normalización Z-score:** Estandarizar features para HMM.
        ```python
        df['close_zscore'] = (df['close'] - df['close'].mean()) / df['close'].std()
        ```

#### 2.2.2 Feature Engineering
1.  **Returns (Retornos diarios):** `df['returns'] = df['close'].pct_change()`
2.  **Rolling Volatility (Volatilidad móvil 5 días):** `df['volatility_5d'] = df['returns'].rolling(window=5).std()`
3.  **Volume Change:** `df['volume_change'] = df['volume'].pct_change()`

*   **Dataset Final:** `data/processed/hmm_dataset_with_states_corrected.csv` (5,230 registros × 18 columnas).

---

### FASE 3: MODELADO HMM (Hidden Markov Model Training)

#### 2.3.1 Configuración del HMM
*   **Archivo:** `src/models/hmm_classifier.py`
*   **Modelo:** GaussianHMM de hmmlearn.
*   **Features:** `close_zscore`, `returns`, `volatility_5d`.

```python
hmm = GaussianHMM(
    n_components=3,        # 3 estados: Bearish, Sideways, Bullish
    covariance_type='full', # Covarianza completa entre features
    n_iter=1000,           # Iteraciones Baum-Welch
    random_state=42
)
```

#### 2.3.2 Entrenamiento y Decodificación
*   **Algoritmo de Entrenamiento:** Baum-Welch (Expectation-Maximization).
*   **Decodificación:** Algoritmo de Viterbi (`hidden_states = hmm.predict(X)`).
*   **Interpretación de Estados:**
    *   **Estado 0 (Bearish):** Mercado bajista, alta volatilidad negativa.
    *   **Estado 1 (Sideways):** Mercado lateral, baja volatilidad.
    *   **Estado 2 (Bullish):** Mercado alcista, alta volatilidad positiva.

---

### FASE 4: COMPARACIÓN CON ESTRATEGIAS BASELINE

#### 2.4.1 Estrategias Implementadas
*   **Archivo:** `src/models/baseline_comparison.py`

1.  **Buy-and-Hold:** Comprar al inicio, mantener hasta el final.
2.  **Random Strategy:** `action = np.random.choice([0, 1, 2])`
3.  **Moving Average Crossover:** Compra si MA_short > MA_long.
4.  **HMM States Only (sin RL):** Compra si Estado=2, Vende si Estado=0.

#### 2.4.2 Resultados Baseline (Test Set)

| Estrategia | Total Return | Sharpe Ratio | Max Drawdown |
| :--- | :--- | :--- | :--- |
| **RL+HMM (gamma=0.99)** | **+69.05%** | **1.33** | **-15.23%** |
| Buy-and-Hold | +45.20% | 0.89 | -22.10% |
| HMM States Only | +38.15% | 0.71 | -18.50% |
| MA Crossover | +22.30% | 0.54 | -25.60% |
| Random | +8.40% | 0.21 | -31.20% |

**Conclusión Clave:** RL+HMM superó todas las estrategias baseline en Sharpe Ratio y retorno total.

---

### FASE 5: AJUSTE DE HIPERPARÁMETROS (Hyperparameter Tuning)

#### 2.5.1 Hiperparámetros del Agente Q-Learning

*   **Gamma (γ, Discount Factor):** Importancia de recompensas futuras.
    *   Ecuación: `Q(s,a) ← Q(s,a) + α[r + γ·max(Q(s',a')) - Q(s,a)]`
*   **Learning Rate (α):** Velocidad de actualización de la Q-table.
*   **Epsilon (ε, Exploration Rate):** Balance exploración/explotación.
    *   Fórmula: `epsilon = max(epsilon_min, epsilon * epsilon_decay)`

#### 2.5.2 Grid Search: Resultados

| Configuración | Sharpe Ratio | Total Return | Max Drawdown |
| :--- | :--- | :--- | :--- |
| **More_Episodes_200** | **1.68** ⭐ | **+72.30%** | **-12.80%** |
| Higher_Gamma_0.99 | 1.52 | +68.90% | -14.10% |
| Baseline | 1.41 | +65.50% | -15.20% |
| Slower_Decay_0.998 | 1.38 | +63.20% | -16.00% |
| Lower_LR_0.001 | 1.29 | +61.10% | -17.50% |

**Ganador:** `More_Episodes_200` (Mayor convergencia de la Q-table).

---

### FASE 6: EVALUACIÓN FINAL (Best Model vs Baselines)

#### 2.6.1 Configuración Óptima
*   **Archivo:** `src/models/compare_best_vs_baselines.py`

```python
agent_optimized = QLearningAgent(
    n_actions=3,
    learning_rate=0.001,
    discount_factor=0.99,  # ⭐ CLAVE: Gamma alto
    epsilon=1.0, epsilon_min=0.01, epsilon_decay=0.995
)
```

#### 2.6.2 Ranking Final

| Strategy | Total Return | Sharpe Ratio | Max Drawdown |
| :--- | :--- | :--- | :--- |
| **RL Optimized (gamma=0.99)** | **69.05%** | **1.33** | **-15.23%** |
| Buy-and-Hold | 45.20% | 0.89 | -22.10% |
| HMM States Only | 38.15% | 0.71 | -18.50% |
| MA Crossover | 22.30% | 0.54 | -25.60% |
| Random | 8.40% | 0.21 | -31.20% |

---

### FASE 7: COMPARACIÓN DE 11 MODELOS DE PREDICCIÓN DE ESTADO

#### 2.7.1 Marco de Comparación Unificada
*   **Filosofía:** `[Predictor de Estado] → [Estado Predicho] → [RL Agent] → [Acción]`
*   **Objetivo:** Aislar la calidad del predictor de la estocasticidad del RL.

#### 2.7.2 Los 11 Modelos Implementados

1.  **HMM Gaussian (Re-entrenado):** No supervisado, captura dinámica temporal.
2.  **Random Forest Classifier:** Supervisado, robusto a no-linealidades.
3.  **XGBoost:** Boosting, estado del arte.
4.  **K-Means Clustering:** Clustering simple geométrico.
5.  **Gaussian Mixture Model (GMM):** Clustering probabilístico sin tiempo.
6.  **SVM (Support Vector Machine):** Margen máximo, alta dimensión.
7.  **Logistic Regression:** Modelo lineal interpretable.
8.  **Decision Tree:** Árbol simple.
9.  **HMM Multinomial:** Para datos discretizados.
10. **LSTM-like (MLP):** Red neuronal.
11. **HMM Optimized:** El modelo original del pipeline.

#### 2.7.3 Resultados de la Comparación (Ejecución 1)

| Model | Total Return | Sharpe Ratio | Max Drawdown |
| :--- | :--- | :--- | :--- |
| **SVM** | **85.42%** | **0.99** | **-18.30%** |
| HMM_Gaussian | 78.20% | 0.88 | -16.50% |
| GMM | 72.10% | 0.82 | -17.20% |
| RandomForest | 68.30% | 0.75 | -19.80% |
| XGBoost | 65.50% | 0.71 | -20.10% |

**Observaciones Críticas:**
*   Alta variabilidad en modelos supervisados (SVM pasó de #1 a #9 en diferentes ejecuciones).
*   **HMM Gaussian y GMM mostraron la mayor estabilidad.**

---

## 3. EXPLICACIÓN DETALLADA DE HIPERPARÁMETROS

### 3.1 Gamma (γ, Discount Factor)
*   **Interpretación:** Define el horizonte de planificación del agente.
    *   `γ = 0.99` → Horizonte ≈ 100 pasos (Largo Plazo).
    *   `γ = 0.50` → Horizonte ≈ 2 pasos (Corto Plazo).
*   **Conclusión:** En trading, horizontes largos superan a estrategias cortoplacistas.

### 3.2 Learning Rate (α, Tasa de Aprendizaje)
*   **Interpretación:** Velocidad de actualización de la Q-table.
    *   `α = 0.01` resultó ser el punto óptimo entre estabilidad y velocidad.

### 3.3 Epsilon Decay
*   **Interpretación:** Velocidad con la que el agente deja de explorar (random) para empezar a explotar su conocimiento.
*   **Resultado:** Un decaimiento lento (`0.995` - `0.998`) permitió encontrar mejores políticas.

### 3.4 Number of Episodes
*   **Interpretación:** Iteraciones de entrenamiento.
*   **Resultado:** **200 episodios** fue el ganador absoluto, permitiendo la convergencia que no se logró con 50 o 100.
```