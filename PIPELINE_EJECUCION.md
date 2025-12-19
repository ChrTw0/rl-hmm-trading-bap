# 🚀 PIPELINE DE EJECUCIÓN COMPLETO - RL+HMM Trading System

**Guía paso a paso para replicar el proyecto desde cero**

---

## 📋 REQUISITOS PREVIOS

### 1. **Entorno Python**
```bash
# Crear entorno virtual
python -m venv venv

# Activar entorno (Windows)
venv\Scripts\activate

# Activar entorno (Linux/Mac)
source venv/bin/activate

# Instalar dependencias
pip install -r requirements.txt
```

### 2. **Variables de Entorno (.env)**
Crear archivo `.env` en la raíz con las siguientes claves:
```bash
# APIs necesarias
OPENROUTER_API_KEY=tu_key_aqui        # Para clasificación de noticias con LLM
FRED_API_KEY=tu_key_aqui              # Para datos FRED (commodities)
ALPHAVANTAGE_API_KEY=tu_key_aqui      # (Opcional) Alternativa para market data
```

**Obtener claves:**
- OpenRouter: https://openrouter.ai/
- FRED: https://fred.stlouisfed.org/docs/api/api_key.html
- AlphaVantage: https://www.alphavantage.co/support/#api-key

---

## 🔄 PIPELINE COMPLETO (ORDEN DE EJECUCIÓN)

---

## FASE 1: EXTRACCIÓN DE DATOS (5 FUENTES)

### **1.1. Datos Manuales (BAP + Market Indices)**
⏱️ **Tiempo:** 5 minutos (descarga manual)

**Acciones:**
1. Descargar precios BAP de Yahoo Finance:
   - URL: https://finance.yahoo.com/quote/BAP/history
   - Período: 2019-12-17 a 2025-12-16
   - Guardar como: `data/raw/manual/BAP.csv`

2. Descargar índices de mercado de Investing.com:
   - Oro (XAU/USD): `data/raw/manual/XAU_USD Historical Data.csv`
   - VIX: `data/raw/manual/CBOE Volatility Index Historical Data.csv`
   - S&P 500: `data/raw/manual/S&P 500 Historical Data.csv`

**Status:** ✅ Ya completado en el proyecto

---

### **1.2. BCRP API - Macro Perú**
⏱️ **Tiempo:** 2 minutos

```bash
# Ejecutar script BCRP
# NO REQUIERE API KEY - API pública BCRP
python scripts/extraction/run_bcrp_extraction.py
```

**Output esperado:**
- `data/raw/bcrp_data_YYYYMMDD.csv`
- ~1,391 registros (Tipo de Cambio diario)
- ~71 registros (Tasa de Referencia mensual)
- ~69 registros (PBI mensual)

**Variables extraídas:**
- Tipo de Cambio USD/PEN (serie PN01207PM)
- Tasa de Referencia BCRP (serie PN01288PM)
- PBI Mensual (serie PN01773AM)

---

### **1.3. FRED API - Commodities & Tasas**
⏱️ **Tiempo:** 2 minutos

```bash
# Requiere FRED_API_KEY en .env
python scripts/extraction/run_fred_extraction.py
```

**Output esperado:**
- `data/raw/fred_data_YYYYMMDD.csv`
- ~1,500 registros diarios

**Series extraídas:**
- Precio Cobre (PCOPPUSDM)
- Precio Zinc (PZINCUSDM)
- Petróleo WTI (DCOILWTICO)
- Fed Funds Rate (DFF)
- US Treasury 10Y (DGS10)

---

### **1.4. Market Indices (Oro, VIX, S&P500)**
⏱️ **Tiempo:** 2 minutos

```bash
# Alternativa 1: Yahoo Finance (NO requiere API key)
python scripts/extraction/run_market_indices_extraction.py

# Alternativa 2: AlphaVantage (requiere API key)
# python scripts/extraction/run_alphavantage_extraction.py
```

**Output esperado:**
- `data/raw/market_indices_YYYYMMDD.csv`
- ~1,500 registros

**Nota:** Ya tenemos datos manuales, este paso es opcional.

---

### **1.5. Gestión.pe - Noticias (OPCIONAL - MUY LARGO)**
⏱️ **Tiempo:** 45-60 minutos (scraping completo)

```bash
# ADVERTENCIA: Proceso largo, 6 fases, ~12,000 noticias
python scripts/extraction/run_gestion_extraction_full.py
```

**Fases del scraping:**
1. **Fase 1:** Empresas BAP (40 páginas)
2. **Fase 2:** Commodities (40 páginas)
3. **Fase 3:** Macro Perú (40 páginas)
4. **Fase 4:** Sector Financiero (30 páginas)
5. **Fase 5:** Riesgo Político (20 páginas)
6. **Fase 6:** Eventos Clave (20 páginas)

**Outputs:**
- `data/raw/gestion_keywords/fase1_empresas_bap.csv`
- `data/raw/gestion_keywords/fase2_commodities.csv`
- `data/raw/gestion_keywords/fase3_macro_peru.csv`
- `data/raw/gestion_keywords/fase4_sector_financiero.csv`
- `data/raw/gestion_keywords/fase5_riesgo_politico.csv`
- `data/raw/gestion_keywords/fase6_eventos_clave.csv`

**Alternativa:** Usar archivos ya extraídos en el proyecto.

---

### **1.6. Verificar y Unificar Noticias**
⏱️ **Tiempo:** 1 minuto

```bash
# Unifica las 6 fases en un solo CSV
python scripts/processing/verify_and_unify_gestion.py
```

**Output:**
- `data/raw/gestion_keywords/gestion_unified_all.csv`
- ~6,000 noticias únicas

---

### **1.7. Clasificar Noticias con LLM (OPCIONAL - MUY LARGO)**
⏱️ **Tiempo:** 2-4 horas

```bash
# Requiere OPENROUTER_API_KEY en .env
# Clasifica noticias con LLM (relevancia, sentiment, subsidiaria)
python scripts/processing/classify_gestion_unified.py
```

**Output:**
- `data/processed/gestion_unified_classified.csv` (1,214 noticias relevantes)
- `data/processed/gestion_unified_classified_checkpoint.json` (checkpoint)

**Características:**
- Batch size: 90 noticias
- Modelo: Qwen/QwQ-32B-Preview
- Checkpoint automático (se puede interrumpir y reanudar)
- Filtrado: solo noticias con relevancia >= 6/10

**Alternativa:** Usar archivos ya clasificados en el proyecto.

---

## FASE 2: PROCESAMIENTO DE DATOS

### **2.1. Unificar Todas las Fuentes**
⏱️ **Tiempo:** 30 segundos

```bash
# Ejecutar desde raíz del proyecto
python -c "
import sys
sys.path.insert(0, '.')
from src.processing.data_unifier import DataUnifier

unifier = DataUnifier()
df = unifier.unify_all()
print(f'✅ Master dataset creado: {len(df)} registros × {len(df.columns)} features')
"
```

**Output:**
- `data/processed/master_dataset.csv` (1,509 × 20)

**Fuentes unificadas:**
1. BAP prices (manual)
2. BCRP macro (API)
3. FRED commodities (API)
4. Market indices (manual/API)
5. News sentiment (scraping + LLM)

---

### **2.2. Preprocesamiento y Feature Engineering**
⏱️ **Tiempo:** 1 minuto

```bash
# Ejecutar desde raíz del proyecto
python -c "
import sys
sys.path.insert(0, '.')
from src.processing.data_preprocessor import DataPreprocessor

preprocessor = DataPreprocessor()
preprocessor.run_full_pipeline()
print('✅ Preprocessing completado')
"
```

**Outputs:**
- `data/processed/master_dataset_clean.csv` (1,509 × 28)
- `data/processed/hmm_dataset.csv` (1,508 × 7)
- `data/processed/hmm_observables.npy` (matriz 1,508 × 5)
- `data/processed/preprocessing_report.txt`

**Transformaciones:**
- Imputación (forward-fill macro, 0 para sentiment)
- Feature engineering (returns, volatility, volume_norm)
- Normalización Z-score (μ=0, σ=1)
- 5 observables para HMM

---

## FASE 3: ANÁLISIS EXPLORATORIO (OPCIONAL)

### **3.1. EDA Completo**
⏱️ **Tiempo:** 2 minutos

```bash
python -c "
import sys
sys.path.insert(0, '.')
from src.analysis.exploratory_data_analysis import ExploratoryDataAnalysis

eda = ExploratoryDataAnalysis()
eda.run_full_analysis()
"
```

**Outputs en `results/eda/`:**
- `correlation_heatmap.png`
- `correlation_matrix.csv`
- `descriptive_statistics.csv`
- `missing_data_analysis.csv`
- `stationarity_tests.csv`
- `observables_correlation.csv`
- `imputation_recommendations.csv`
- `eda_summary_report.txt`

---

### **3.2. Validación Pre-HMM**
⏱️ **Tiempo:** 1 minuto

```bash
python -c "
import sys
sys.path.insert(0, '.')
from src.analysis.validate_preprocessed_data import DataValidator

validator = DataValidator()
validator.run_full_validation()
"
```

**Outputs en `results/validation/`:**
- `observables_timeseries.png`
- `observables_histograms.png`
- `observables_boxplots.png`
- `observables_qqplots.png`
- `observables_correlation.png`
- `normalization_validation.csv`
- `outliers_summary.csv`
- `distribution_tests.csv`
- `hmm_validation_checks.csv`
- `validation_report.txt`

---

## FASE 4: ENTRENAMIENTO HMM

### **4.1. Entrenar Hidden Markov Model**
⏱️ **Tiempo:** 30 segundos

```bash
python -c "
import sys
sys.path.insert(0, '.')
from src.models.hmm_trainer import HMMTrainer

trainer = HMMTrainer(n_states=3, n_iter=100)
trainer.train()
trainer.decode_states()
trainer.save_model()
print('✅ HMM entrenado y guardado')
"
```

**Outputs en `results/hmm/`:**
- `hmm_model.pkl` (modelo entrenado)
- `hmm_parameters.pkl`
- `hmm_evaluation.pkl`
- `hmm_summary.pkl`
- `hmm_states_timeseries.png`
- `hmm_transition_matrix.png`
- `hmm_observable_distributions.png`

**Output data:**
- `data/processed/hmm_dataset_with_states.csv` (1,508 × 9)

---

### **4.2. Re-etiquetar Estados HMM**
⏱️ **Tiempo:** 30 segundos

```bash
python -c "
import sys
sys.path.insert(0, '.')
from src.models.relabel_hmm_states import StateRelabeler

relabeler = StateRelabeler()
relabeler.analyze_states()
relabeler.relabel_states()
relabeler.save_corrected_data()
print('✅ Estados HMM re-etiquetados')
"
```

**Output:**
- `data/processed/hmm_dataset_with_states_corrected.csv` (FINAL)
- `results/hmm/state_mapping.pkl`
- `results/hmm/hmm_states_timeseries_corrected.png`
- `results/hmm/hmm_transition_matrix_corrected.png`
- `results/hmm/hmm_observable_distributions_corrected.png`

**Mapeo:**
- Estado 0 → Bearish (alta volatilidad, VIX alto)
- Estado 1 → Sideways (neutral)
- Estado 2 → Bullish (baja volatilidad, estable)

---

## FASE 5: REINFORCEMENT LEARNING

### **5.1. Comparación Baselines (Test inicial)**
⏱️ **Tiempo:** 1 minuto

```bash
python src/models/baseline_comparison.py
```

**Outputs en `results/baseline_comparison/`:**
- `comparison_metrics.csv`
- `portfolio_evolution_comparison.png`
- `metrics_comparison.png`
- `ranking_heatmap.png`

**Estrategias comparadas:**
1. Buy-and-Hold
2. HMM States Only (reglas simples)
3. MA Crossover (SMA 20/50)
4. Random
5. RL+HMM Baseline (γ=0.95, 100 episodios)

---

### **5.2. Hyperparameter Tuning**
⏱️ **Tiempo:** 20-30 minutos (10 configuraciones)

```bash
python src/models/hyperparameter_tuning.py
```

**Outputs en `results/hyperparameter_tuning/`:**
- `hyperparameter_comparison.csv`
- `hyperparameter_comparison_metrics.png`
- `hyperparameter_correlation.png`
- `best_agent.pkl` (agente optimizado)
- `all_results.pkl`

**Configuraciones evaluadas:**
1. Baseline (100 ep, lr=0.001, γ=0.95)
2. More_Episodes_200
3. More_Episodes_500
4. Higher_LR_0.01
5. Lower_LR_0.0001
6. **Higher_Gamma_0.99** ⭐ GANADOR
7. Slower_Decay_0.998
8. Faster_Decay_0.99
9. Aggressive (500 ep, lr=0.01, γ=0.99)
10. Conservative (100 ep, lr=0.0001, γ=0.90)

---

### **5.3. Evaluación Final (RL Optimizado vs Baselines)**
⏱️ **Tiempo:** 2 minutos

```bash
python src/models/compare_best_vs_baselines.py
```

**Outputs en `results/final_evaluation/`:**
- `optimized_vs_baselines.csv`
- `optimized_portfolio_evolution.png`
- `optimized_metrics_comparison.png`
- `optimized_ranking_heatmap.png`

**Test set:** 453 días (Feb 2024 - Dic 2025)

**Resultado final:**
- 🥇 #1: RL Optimized (γ=0.99) - Sharpe 1.33, Return 69.05%
- 🥈 #2: Buy-and-Hold - Sharpe 1.22, Return 66.35%
- 🥉 #3: HMM States Only - Sharpe 0.81, Return 36.40%

---

## 📊 RESUMEN TEMPORAL TOTAL

| Fase | Componente | Tiempo | Crítico |
|------|------------|--------|---------|
| 1.1 | Datos manuales | 5 min | ✅ Sí |
| 1.2 | BCRP API | 2 min | ✅ Sí |
| 1.3 | FRED API | 2 min | ✅ Sí |
| 1.4 | Market Indices | 2 min | ⚠️ Opcional |
| 1.5 | Scraping noticias | 60 min | ❌ No (usar archivos) |
| 1.6 | Unificar noticias | 1 min | ⚠️ Si se hizo 1.5 |
| 1.7 | Clasificar LLM | 180 min | ❌ No (usar archivos) |
| 2.1 | Unificar fuentes | 0.5 min | ✅ Sí |
| 2.2 | Preprocessing | 1 min | ✅ Sí |
| 3.1 | EDA | 2 min | ⚠️ Opcional |
| 3.2 | Validación | 1 min | ⚠️ Opcional |
| 4.1 | Train HMM | 0.5 min | ✅ Sí |
| 4.2 | Relabel HMM | 0.5 min | ✅ Sí |
| 5.1 | Baseline comparison | 1 min | ✅ Sí |
| 5.2 | Hyperparameter tuning | 25 min | ✅ Sí |
| 5.3 | Evaluación final | 2 min | ✅ Sí |

### ⏱️ **Tiempos de Ejecución:**

**Pipeline mínimo (usando datos ya extraídos):**
- ~40 minutos (sin scraping ni LLM)

**Pipeline completo (desde cero):**
- ~5 horas (incluyendo scraping + clasificación LLM)

**Pipeline recomendado (usando noticias pre-procesadas):**
- ~45 minutos

---

## 🎯 SCRIPT DE EJECUCIÓN RÁPIDA

### **Opción 1: Pipeline Mínimo (Usar Datos Existentes)**

```bash
# Solo entrenar modelos con datos ya procesados
python src/models/hmm_trainer.py
python src/models/relabel_hmm_states.py
python src/models/baseline_comparison.py
python src/models/hyperparameter_tuning.py
python src/models/compare_best_vs_baselines.py
```

⏱️ **Tiempo total:** ~30 minutos

---

### **Opción 2: Pipeline Completo (Reproducible)**

```bash
# FASE 1: Extracción (usar datos manuales ya descargados)
# Asegurarse de tener archivos en data/raw/manual/

# FASE 2: Procesamiento
python -c "
import sys
sys.path.insert(0, '.')
from src.processing.data_unifier import DataUnifier
from src.processing.data_preprocessor import DataPreprocessor

print('🔄 Unificando datos...')
unifier = DataUnifier()
df = unifier.unify_all()

print('🔄 Preprocesando...')
preprocessor = DataPreprocessor()
preprocessor.run_full_pipeline()
print('✅ Datos listos')
"

# FASE 3: Análisis (opcional)
python -c "
import sys
sys.path.insert(0, '.')
from src.analysis.exploratory_data_analysis import ExploratoryDataAnalysis
from src.analysis.validate_preprocessed_data import DataValidator

print('🔄 Ejecutando EDA...')
eda = ExploratoryDataAnalysis()
eda.run_full_analysis()

print('🔄 Validando datos...')
validator = DataValidator()
validator.run_full_validation()
print('✅ Análisis completado')
"

# FASE 4: HMM
python -c "
import sys
sys.path.insert(0, '.')
from src.models.hmm_trainer import HMMTrainer
from src.models.relabel_hmm_states import StateRelabeler

print('🔄 Entrenando HMM...')
trainer = HMMTrainer(n_states=3, n_iter=100)
trainer.train()
trainer.decode_states()
trainer.save_model()

print('🔄 Re-etiquetando estados...')
relabeler = StateRelabeler()
relabeler.analyze_states()
relabeler.relabel_states()
relabeler.save_corrected_data()
print('✅ HMM completado')
"

# FASE 5: RL
python src/models/baseline_comparison.py
python src/models/hyperparameter_tuning.py
python src/models/compare_best_vs_baselines.py

echo "✅ PIPELINE COMPLETADO"
```

⏱️ **Tiempo total:** ~45 minutos

---

## 📁 VERIFICACIÓN DE OUTPUTS

### **Datos procesados esperados:**
```bash
ls -lh data/processed/
# Debe contener:
# - master_dataset.csv
# - master_dataset_clean.csv
# - hmm_dataset.csv
# - hmm_dataset_with_states_corrected.csv (CRÍTICO)
# - hmm_observables.npy
# - gestion_unified_classified.csv
```

### **Resultados esperados:**
```bash
ls -lh results/
# Debe contener:
# - eda/ (8 archivos)
# - validation/ (10 archivos)
# - hmm/ (11 archivos)
# - baseline_comparison/ (4 archivos)
# - hyperparameter_tuning/ (4 archivos)
# - final_evaluation/ (4 archivos)
```

---

## ⚠️ TROUBLESHOOTING

### **Error: ModuleNotFoundError**
```bash
# Asegurarse de ejecutar desde la raíz del proyecto
cd Final/

# Agregar src/ al PYTHONPATH
export PYTHONPATH="${PYTHONPATH}:$(pwd)"  # Linux/Mac
set PYTHONPATH=%PYTHONPATH%;%CD%          # Windows
```

### **Error: OPENROUTER_API_KEY not found**
```bash
# Verificar que .env existe y contiene la clave
cat .env  # Linux/Mac
type .env # Windows

# Si no existe, crear:
echo "OPENROUTER_API_KEY=tu_clave_aqui" > .env
```

### **Error: FileNotFoundError (datos faltantes)**
```bash
# Verificar estructura de data/
ls -R data/

# Si faltan archivos manuales, descargarlos:
# - BAP.csv de Yahoo Finance
# - Market indices de Investing.com
```

### **Performance lento en Windows**
```bash
# Windows Defender puede ralentizar I/O
# Agregar excepción para la carpeta del proyecto
```

---

## 📊 RESULTADOS FINALES ESPERADOS

Después de ejecutar todo el pipeline, deberías tener:

### **Métricas del Modelo RL Optimizado (Test 453 días):**
- Total Return: **69.05%**
- Sharpe Ratio: **1.33**
- Sortino Ratio: **1.75**
- Max Drawdown: **19.95%**
- Win Rate: **47.57%**

### **Ranking de Estrategias:**
1. 🥇 RL Optimized (γ=0.99) - Sharpe 1.33
2. 🥈 Buy-and-Hold - Sharpe 1.22
3. 🥉 HMM States Only - Sharpe 0.81
4. MA Crossover - Sharpe 0.60
5. Random - Sharpe -0.46

---

## 📞 SOPORTE

**Documentación completa:** Ver `PROGRESO.md`
**Auditoría de archivos:** Ver `AUDIT_ARCHIVOS.md`
**Reorganización:** Ver `REORGANIZACION_COMPLETADA.md`

---

**Última actualización:** 19 de Diciembre, 2025
**Autor:** Sistema RL+HMM Trading BAP
**Proyecto:** Analítica de Datos - UNI FIIS
