# 🔍 AUDITORÍA DE ARCHIVOS - CLASIFICACIÓN USO

## ✅ ARCHIVOS ACTIVOS (EN USO SEGÚN PROGRESO.md)

### 📊 Data Files (PRODUCCIÓN - MANTENER)
```
data/raw/
├── manual/
│   ├── BAP.csv                                          ✅ ACTIVO (fuente #1)
│   ├── XAU_USD Historical Data.csv                      ✅ ACTIVO (Gold - fuente #5)
│   ├── CBOE Volatility Index Historical Data.csv        ✅ ACTIVO (VIX - fuente #5)
│   └── S&P 500 Historical Data.csv                      ✅ ACTIVO (S&P500 - fuente #5)
├── bcrp_data_20251216.csv                               ✅ ACTIVO (fuente #2)
├── fred_data_20251218.csv                               ✅ ACTIVO (fuente #3, más reciente)
├── market_indices_20251218.csv                          ✅ ACTIVO (fuente #5)
├── gestion/
│   ├── metadata_2022.csv                                ✅ ACTIVO (noticias masivas)
│   ├── metadata_2023.csv                                ✅ ACTIVO
│   └── metadata_2024_2025.csv                           ✅ ACTIVO
└── gestion_keywords/
    ├── fase1_empresas_bap.csv                           ✅ ACTIVO (6 fases usadas)
    ├── fase2_commodities.csv                            ✅ ACTIVO
    ├── fase3_macro_peru.csv                             ✅ ACTIVO
    ├── fase4_sector_financiero.csv                      ✅ ACTIVO
    ├── fase5_riesgo_politico.csv                        ✅ ACTIVO
    ├── fase6_eventos_clave.csv                          ✅ ACTIVO
    └── gestion_unified_all.csv                          ✅ ACTIVO (unificación)

data/processed/
├── master_dataset.csv                                   ✅ ACTIVO (paso 1: unificación)
├── master_dataset_clean.csv                             ✅ ACTIVO (paso 2: imputación)
├── hmm_dataset.csv                                      ✅ ACTIVO (paso 3: dataset HMM)
├── hmm_observables.npy                                  ✅ ACTIVO (matriz numpy HMM)
├── hmm_dataset_with_states_corrected.csv                ✅ ACTIVO (FINAL - con estados HMM)
├── gestion_unified_classified.csv                       ✅ ACTIVO (noticias clasificadas LLM)
└── gestion_unified_classified_checkpoint.json           ✅ ACTIVO (checkpoint clasificación)
```

### 💻 Scripts Python ACTIVOS
```
src/ (carpetas actuales - A MOVER)
├── analysis/
│   ├── exploratory_data_analysis.py                     ✅ ACTIVO (EDA completo)
│   └── validate_preprocessed_data.py                    ✅ ACTIVO (validación pre-HMM)
├── processing/
│   ├── data_unifier.py                                  ✅ ACTIVO (unifica 5 fuentes)
│   ├── data_preprocessor.py                             ✅ ACTIVO (imputación + feature eng)
│   └── gemini_news_classifier.py                        ✅ ACTIVO (clasificador LLM)
├── models/
│   ├── hmm_trainer.py                                   ✅ ACTIVO (entrena HMM)
│   ├── relabel_hmm_states.py                            ✅ ACTIVO (re-etiqueta estados)
│   ├── rl_trading_agent.py                              ✅ ACTIVO (agente Q-Learning)
│   ├── baseline_comparison.py                           ✅ ACTIVO (compara 5 estrategias)
│   ├── hyperparameter_tuning.py                         ✅ ACTIVO (tuning 10 configs)
│   └── compare_best_vs_baselines.py                     ✅ ACTIVO (evaluación final)
├── extractors/
│   ├── api/
│   │   ├── bcrp_extractor.py                            ✅ ACTIVO (usado)
│   │   ├── fred_extractor.py                            ✅ ACTIVO (usado)
│   │   ├── market_indices_extractor.py                  ✅ ACTIVO (usado)
│   │   ├── alphavantage_extractor.py                    ✅ ACTIVO (usado)
│   │   └── yfinance_extractor.py                        🟡 NO USADO (pero backup útil)
│   ├── scrapers/
│   │   ├── gestion_keyword_scraper.py                   ✅ ACTIVO (usado)
│   │   ├── gestion_massive_extractor.py                 ✅ ACTIVO (usado)
│   │   ├── google_search_scraper.py                     🟡 TEST (usado en tests)
│   │   └── elcomercio_scraper.py                        🟡 NO USADO (prototipo)
│   └── manual_csv_loader.py                             🟡 DEPRECATED (ya no se usa)
├── utils/
│   └── logger.py                                        ✅ ACTIVO
└── config/
    ├── settings.py                                      ✅ ACTIVO
    └── credentials.env                                  ✅ ACTIVO

raíz/ (scripts ejecución - A MOVER)
├── run_gestion_extraction_full.py                       ✅ ACTIVO (extrae 6 fases)
├── run_fred_extraction.py                               ✅ ACTIVO
├── run_market_indices_extraction.py                     ✅ ACTIVO
├── run_alphavantage_extraction.py                       ✅ ACTIVO
├── classify_gestion_unified.py                          ✅ ACTIVO (clasifica noticias)
├── verify_and_unify_gestion.py                          ✅ ACTIVO (verifica 6 fases)
└── recover_checkpoint.py                                ✅ ACTIVO (recupera checkpoint LLM)
```

---

## ⚠️ ARCHIVOS OBSOLETOS / TEST (CANDIDATOS A ELIMINAR O MOVER)

### 🧪 Scripts de TEST (mover a tests/legacy/)
```
raíz/
├── test_yfinance.py                                     🟡 TEST (yfinance no usado finalmente)
├── test_fred_search.py                                  🟡 TEST (búsqueda series FRED)
├── test_gestion_archive.py                              🟡 TEST (exploración archivos)
├── test_gestion_structure.py                            🟡 TEST (estructura HTML Gestión)
├── test_gestion_urls.py                                 🟡 TEST (validación URLs)
├── test_google_search_v2.py                             🟡 TEST (Google Search API)
├── test_google_simple.py                                🟡 TEST
├── test_googlesearch_diagnostico.py                     🟡 TEST
└── test_scrapers.py                                     🟡 TEST (scrapers generales)
```

### 📊 Data Files OBSOLETOS (eliminar o archivar)
```
data/raw/
├── fred_data_20251217.csv                               ❌ OBSOLETO (reemplazado por 20251218)
├── google_trends_20251216.csv                           ❌ NO USADO (no aparece en pipeline)
├── google_trends_completo_20251216.csv                  ❌ NO USADO
├── raw.rar                                              ❌ BACKUP INNECESARIO (eliminar)
├── gestion/
│   ├── metadata_2019.csv                                ❌ NO USADO (no en pipeline)
│   ├── metadata_2020.csv                                ❌ NO USADO
│   ├── metadata_2021.csv                                ❌ NO USADO
│   └── metadata_test_2020_03.csv                        ❌ TEST
├── gestion_keywords/
│   └── test_empresas_bap.csv                            ❌ TEST
├── elcomercio/                                          ❌ VACÍO (eliminar)
└── google_search/                                       ❌ VACÍO (eliminar)

data/processed/
├── a.json                                               ❌ BASURA (eliminar)
├── b.json                                               ❌ BASURA (eliminar)
├── gestion_filtered_2022_2025.csv                       ❌ INTERMEDIO (no usado en pipeline final)
├── precios_diarios.csv                                  ❌ DEPRECATED (reemplazado por master_dataset)
├── hmm_dataset_with_states.csv                          ❌ OBSOLETO (reemplazado por *_corrected.csv)
└── preprocessing_report.txt                             🟡 OPCIONAL (info útil pero no crítico)
```

### 📁 Carpetas/Módulos OBSOLETOS
```
libbvl/                                                  ❌ NO USADO (0 imports en codebase)
orchestrator/                                            ❌ VACÍO (eliminar)
storage/                                                 ❌ VACÍO (renombrar a checkpoints/)
extractors/api/google_trends_extractor.py                ❌ NO USADO (datos no en pipeline)
```

---

## 📈 RESULTADOS (MANTENER TODOS - PARA PAPER)

```
analysis/
├── eda_results/                                         ✅ MANTENER (8 archivos)
└── validation_results/                                  ✅ MANTENER (10 archivos)

models/
├── hmm_results/                                         ✅ MANTENER (11 archivos)
├── comparison_results/                                  ✅ MANTENER (4 archivos)
├── hyperparameter_results/                              ✅ MANTENER (4 archivos)
└── final_comparison_results/                            ✅ MANTENER (4 archivos)
```

---

## 🎯 RESUMEN EJECUTIVO

### ✅ Archivos ACTIVOS en Pipeline
- **Scripts Python:** 24 archivos
- **Data Raw:** 16 archivos (5 fuentes)
- **Data Processed:** 7 archivos
- **Resultados:** 41 archivos (gráficos + CSVs)
- **TOTAL:** ~88 archivos activos

### ❌ Archivos OBSOLETOS/TEST
- **Scripts test_*.py:** 9 archivos → mover a tests/legacy/
- **Data obsoleta:** 13 archivos → eliminar
- **Carpetas vacías:** 3 carpetas → eliminar
- **Módulos sin uso:** libbvl/ completo (32 archivos) → eliminar
- **TOTAL:** ~57 archivos a limpiar

### 📊 Tasa de Uso
- **Código en uso:** 73% (24/33 scripts Python raíz/src)
- **Data en uso:** 55% (16/29 archivos data/raw)
- **Limpieza requerida:** ~40% del proyecto

---

## 🚀 ACCIÓN RECOMENDADA

### Paso 1: MOVER a nueva estructura
```
scripts/
├── extraction/          (5 archivos run_*.py)
└── processing/          (3 archivos: classify, verify, recover)

src/
├── extractors/
├── processing/
├── models/
├── analysis/
├── utils/
└── config/

tests/legacy/            (9 archivos test_*.py)

results/                 (centralizar todos los resultados)

checkpoints/             (renombrar storage/)
```

### Paso 2: ELIMINAR archivos obsoletos
- ❌ libbvl/ completo
- ❌ orchestrator/
- ❌ data/raw/: fred_20251217, google_trends, raw.rar, metadata_2019-2021
- ❌ data/processed/: a.json, b.json, archivos intermedios
- ❌ Carpetas vacías: elcomercio/, google_search/

### Paso 3: ARCHIVAR (opcional)
- Crear archive/ con archivos test antiguos (por si acaso)
