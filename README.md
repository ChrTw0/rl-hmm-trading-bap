# 🤖 RL+HMM Trading System for BAP (Credicorp)

Sistema de trading algorítmico que combina **Reinforcement Learning** (Q-Learning) y **Hidden Markov Models** para operar acciones de BAP (Credicorp Ltd.) en la Bolsa de Valores de Lima.

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Completed-success.svg)]()

---

## 🏆 Resultados Destacados

| Métrica | Valor |
|---------|-------|
| **Total Return** | **69.05%** (453 días) |
| **Retorno Anualizado** | **52.70%** |
| **Sharpe Ratio** | **1.33** 🥇 |
| **Max Drawdown** | 19.95% |
| **Ranking** | #1 de 5 estrategias |

**Período de evaluación:** Feb 2024 - Dic 2025 (1.24 años)

---

## 📊 Arquitectura del Sistema

```
┌─────────────────┐
│  5 Data Sources │
│   (2019-2025)   │
└────────┬────────┘
         │
         ▼
┌─────────────────┐     ┌──────────────┐
│ Data Processing │ ──▶ │ HMM Training │
│  (1,508 × 28)   │     │  (3 states)  │
└─────────────────┘     └──────┬───────┘
                               │
                               ▼
                    ┌──────────────────┐
                    │   RL Agent       │
                    │  (Q-Learning)    │
                    │  γ=0.99 ⭐       │
                    └──────────────────┘
```

### **Componentes Clave:**

1. **Hidden Markov Model (HMM)**
   - 3 estados de mercado: Bearish, Sideways, Bullish
   - 5 observables: returns, volatilidad, volumen, sentiment, VIX
   - Algoritmo Baum-Welch (EM) para entrenamiento

2. **Reinforcement Learning (Q-Learning)**
   - State space: [hmm_state, features, position]
   - Action space: {Hold, Buy, Sell}
   - Reward: Sharpe-like (returns/volatility - drawdown_penalty)
   - **Hiperparámetro crítico:** Gamma=0.99 (+45% Sharpe vs baseline)

3. **Data Pipeline (CRISP-DM)**
   - 5 fuentes de datos integradas
   - Feature engineering automatizado
   - Normalización Z-score
   - Train/Val/Test split (70/15/15)

---

## 📁 Estructura del Proyecto

```
Final/
├── src/                           # 💻 Código fuente
│   ├── analysis/                  # Análisis exploratorio y validación
│   │   ├── exploratory_data_analysis.py
│   │   └── validate_preprocessed_data.py
│   │
│   ├── models/                    # Modelos HMM y RL
│   │   ├── hmm_trainer.py
│   │   ├── relabel_hmm_states.py
│   │   ├── rl_trading_agent.py
│   │   ├── baseline_comparison.py
│   │   ├── hyperparameter_tuning.py
│   │   └── compare_best_vs_baselines.py
│   │
│   ├── processing/                # Preprocesamiento
│   │   ├── data_unifier.py
│   │   ├── data_preprocessor.py
│   │   └── gemini_news_classifier.py
│   │
│   ├── extractors/                # Extracción de datos
│   │   ├── api/
│   │   │   ├── bcrp_extractor.py
│   │   │   ├── fred_extractor.py
│   │   │   └── market_indices_extractor.py
│   │   └── scrapers/
│   │       └── gestion_keyword_scraper.py
│   │
│   ├── utils/                     # Utilidades
│   │   └── logger.py
│   │
│   └── config/                    # Configuración
│       └── settings.py
│
├── scripts/                       # 🔧 Scripts de ejecución
│   ├── extraction/
│   │   ├── run_gestion_extraction_full.py
│   │   ├── run_fred_extraction.py
│   │   └── run_market_indices_extraction.py
│   │
│   └── processing/
│       ├── classify_gestion_unified.py
│       ├── verify_and_unify_gestion.py
│       └── recover_checkpoint.py
│
├── data/
│   ├── raw/                       # Datos originales (5 fuentes)
│   │   ├── manual/                # BAP prices, market indices
│   │   ├── gestion_keywords/      # Noticias scrapeadas
│   │   ├── bcrp_data_*.csv        # Macro Perú (BCRP)
│   │   └── fred_data_*.csv        # Commodities & tasas (FRED)
│   │
│   └── processed/                 # Datos procesados
│       ├── master_dataset_clean.csv
│       ├── hmm_dataset_with_states_corrected.csv
│       └── gestion_unified_classified.csv
│
├── results/                       # 📈 Resultados experimentales
│   ├── eda/                       # EDA outputs
│   ├── validation/                # Validación datos
│   ├── hmm/                       # Resultados HMM
│   ├── baseline_comparison/       # Comparación estrategias
│   ├── hyperparameter_tuning/     # Tuning resultados
│   └── final_evaluation/          # Evaluación final
│
├── tests/legacy/                  # 🧪 Tests históricos
│
├── logs/                          # 📝 Logs de ejecución
├── checkpoints/                   # 💾 Checkpoints LLM
├── docs/                          # 📄 Documentación (paper, presentación)
│
├── .env                           # Variables de entorno (NO en repo)
├── .gitignore
├── requirements.txt
├── PROGRESO.md                    # Documentación completa del proyecto
├── AUDIT_ARCHIVOS.md              # Auditoría de archivos del proyecto
└── README.md                      # Este archivo
```

---

## 🚀 Instalación y Uso

### **1. Clonar el repositorio**

```bash
git clone https://github.com/TU_USUARIO/rl-hmm-trading-bap.git
cd rl-hmm-trading-bap
```

### **2. Crear entorno virtual e instalar dependencias**

```bash
# Crear entorno virtual
python -m venv venv

# Activar (Windows)
venv\Scripts\activate

# Activar (Linux/Mac)
source venv/bin/activate

# Instalar dependencias
pip install -r requirements.txt
```

### **3. Configurar credenciales (opcional)**

Crear archivo `config/credentials.env`:

```env
FRED_API_KEY=tu_api_key_aqui
OPENROUTER_API_KEY=tu_api_key_aqui
```

### **4. Ejecutar pipeline completo**

```bash
# 1. Preprocesar datos
python processing/data_preprocessor.py

# 2. Entrenar HMM
python models/hmm_trainer.py

# 3. Re-etiquetar estados HMM
python models/relabel_hmm_states.py

# 4. Entrenar agente RL y comparar vs baselines
python models/compare_best_vs_baselines.py
```

---

## 📊 Fuentes de Datos

| Fuente | Tipo | Registros | Período | Variables |
|--------|------|-----------|---------|-----------|
| **Yahoo Finance** | Precios BAP | 1,509 | 2019-2025 | OHLCV |
| **BCRP API** | Macro Perú | 1,391 | 2019-2025 | Tipo cambio, tasas, PBI |
| **FRED API** | Commodities & Tasas | 2,197 | 2019-2025 | Cobre, zinc, petróleo, Fed Funds |
| **Gestión.pe** | News Sentiment | 1,214 | 2019-2025 | Sentiment LLM (Qwen) |
| **Investing.com** | Market Indices | ~1,500 | 2019-2025 | Oro, VIX, S&P 500 |

**Total:** 28 features después de feature engineering

---

## 🎯 Resultados vs Baselines

| Ranking | Estrategia | Sharpe | Return | Max DD |
|---------|-----------|--------|--------|--------|
| 🥇 #1 | **RL Optimized (γ=0.99)** | **1.33** | **69.05%** | 19.95% |
| 🥈 #2 | Buy-and-Hold | 1.22 | 66.35% | 14.48% |
| 🥉 #3 | HMM States Only | 0.81 | 36.40% | 12.22% |
| #4 | MA Crossover | 0.60 | 23.01% | 21.58% |
| #5 | Random | -0.46 | -12.18% | 28.48% |

**Test period:** 453 días (Feb 2024 - Dic 2025)

### **Insights Clave:**

✅ **Gamma=0.99 es crítico** - Aumentó Sharpe Ratio +45% vs baseline (γ=0.95)
✅ **HMM+RL sinergia** - 90% superior a estrategias técnicas tradicionales
✅ **Mejor Sharpe Ratio** - Supera Buy-and-Hold por 9%
⚠️ **Mayor drawdown** - Acepta 5.5pp más riesgo temporal para mayores retornos

---

## 🔬 Tecnologías Utilizadas

- **Python 3.9+**
- **Machine Learning:**
  - `hmmlearn` - Hidden Markov Models
  - `numpy`, `pandas` - Data manipulation
  - `scikit-learn` - Preprocessing & metrics
- **Reinforcement Learning:**
  - Q-Learning (implementación custom)
  - State discretization
  - Epsilon-greedy exploration
- **Data Sources:**
  - `fredapi` - Federal Reserve Economic Data
  - `beautifulsoup4` - Web scraping
  - `openrouter` - LLM classification (Qwen)
- **Visualization:**
  - `matplotlib`, `seaborn` - Plotting
  - `plotly` - Interactive charts

---

## 📈 Hiperparámetros Optimizados

**Grid search:** 10 configuraciones evaluadas

| Parámetro | Baseline | Optimizado | Impacto |
|-----------|----------|------------|---------|
| Episodios | 100 | 200 | +100% |
| Learning Rate | 0.001 | 0.001 | - |
| **Gamma (γ)** | 0.95 | **0.99** | **+45% Sharpe** ⭐ |
| Epsilon Decay | 0.995 | 0.995 | - |

**Horizonte de planificación:**
- γ=0.95: ~15-20 días
- γ=0.99: ~70-100 días (3-4 meses)

---

## 📝 Documentación Adicional

- **[PROGRESO.md](PROGRESO.md)** - Documentación completa del proyecto (técnica, arquitectura, resultados)
- **Visualizaciones:**
  - `models/final_comparison_results/optimized_portfolio_evolution.png`
  - `models/hyperparameter_results/hyperparameter_comparison_metrics.png`
  - `models/hmm_results/hmm_states_timeseries_corrected.png`

---

## 🎓 Contexto Académico

**Proyecto:** Examen Final - Analítica de Datos
**Universidad:** Universidad Nacional de Ingeniería (UNI)
**Facultad:** Ingeniería Industrial y de Sistemas (FIIS)
**Ciclo:** 2025-II
**Profesor:** Dr. Ing. Aradiel Castañeda Hilario

---

## ⚠️ Disclaimer

Este proyecto es para **fines educativos y de investigación**. No constituye asesoría financiera. El trading algorítmico conlleva riesgos significativos. Los resultados de backtesting no garantizan rendimiento futuro.

**Limitaciones del modelo:**
- Backtesting con datos históricos (no trading en vivo)
- Costos de transacción simplificados (0.1% flat)
- No considera slippage, market impact, latency
- Período de evaluación 1.24 años (idealmente 3-5 años)

---

## 📄 Licencia

MIT License - Ver archivo [LICENSE](LICENSE) para más detalles.

---

## 👤 Autor

**Tekim** - [GitHub](https://github.com/TU_USUARIO)

---

## 🙏 Referencias

- Géron, A. (2022). *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (3rd ed.). O'Reilly. Capítulo 18: Reinforcement Learning
- Murphy, K. P. (2012). *Machine Learning: A Probabilistic Perspective*. MIT Press. Capítulo 17: Markov and Hidden Markov models
- Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.

---

**⭐ Si este proyecto te resulta útil, considera darle una estrella en GitHub!**
