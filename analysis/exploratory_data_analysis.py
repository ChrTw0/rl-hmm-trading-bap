"""
Análisis Exploratorio de Datos (EDA) - Enfocado en HMM
======================================================

Objetivo: Entender los datos para tomar decisiones informadas sobre:
1. Estrategia de imputación de valores faltantes
2. Qué variables usar como observables en el HMM
3. Relaciones y correlaciones con BAP
4. Estacionariedad de las series temporales

HMM Target:
- Estados ocultos: Bullish, Bearish, Sideways
- Observables: Returns, Volatility, Volume, Sentiment
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys
import os
from scipy import stats
from statsmodels.tsa.stattools import adfuller

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from utils.logger import get_logger

# Configuración de visualización
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)


class EDAAnalyzer:
    """Análisis Exploratorio de Datos para HMM"""

    def __init__(self, data_path: str = 'data/processed/master_dataset.csv'):
        self.logger = get_logger("EDA")
        self.data_path = Path(data_path)
        self.df = None
        self.output_dir = Path('analysis/eda_results')
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def load_data(self):
        """Carga el master dataset"""
        self.logger.info("=" * 80)
        self.logger.info("📊 ANÁLISIS EXPLORATORIO DE DATOS (EDA)")
        self.logger.info("=" * 80)
        self.logger.info("")

        self.df = pd.read_csv(self.data_path)
        self.df['fecha'] = pd.to_datetime(self.df['fecha'])

        self.logger.info(f"✅ Dataset cargado: {self.df.shape}")
        self.logger.info(f"📅 Rango: {self.df['fecha'].min().date()} a {self.df['fecha'].max().date()}")
        self.logger.info(f"📈 Total días: {len(self.df)}")
        self.logger.info("")

        return self.df

    def analyze_missing_data(self):
        """Análisis profundo de datos faltantes"""
        self.logger.info("=" * 80)
        self.logger.info("🔍 ANÁLISIS DE DATOS FALTANTES")
        self.logger.info("=" * 80)

        # Contar NaN por columna
        missing_df = pd.DataFrame({
            'column': self.df.columns,
            'missing_count': self.df.isnull().sum().values,
            'missing_pct': (self.df.isnull().sum().values / len(self.df) * 100).round(2),
            'non_null_count': self.df.notnull().sum().values,
            'dtype': self.df.dtypes.values
        })

        missing_df = missing_df[missing_df['missing_count'] > 0].sort_values('missing_pct', ascending=False)

        self.logger.info("\n📋 Resumen de datos faltantes:")
        for _, row in missing_df.iterrows():
            self.logger.info(
                f"   • {row['column']:25s}: {row['missing_count']:4d} ({row['missing_pct']:5.1f}%) faltantes"
            )

        # Detectar tipo de serie (diaria vs mensual)
        self.logger.info("\n📊 Frecuencia detectada por columna:")
        for col in self.df.columns:
            if col != 'fecha' and self.df[col].dtype in [np.float64, np.int64]:
                non_null = self.df[col].notnull().sum()
                pct_complete = non_null / len(self.df) * 100

                if pct_complete > 95:
                    freq = "Diaria"
                elif 85 <= pct_complete <= 95:
                    freq = "Semanal/Mensual (necesita forward-fill)"
                else:
                    freq = "Esporádica (problemas potenciales)"

                self.logger.info(f"   • {col:25s}: {freq:40s} ({pct_complete:.1f}% completo)")

        # Analizar patrón temporal de NaN
        self.logger.info("\n🕒 Patrón temporal de datos faltantes:")

        for col in ['tipo_cambio', 'pbi_mensual', 'precio_cobre_usd_ton', 'news_sentiment_mean']:
            if col in self.df.columns:
                # Primero y último valor no-null
                first_valid = self.df[col].first_valid_index()
                last_valid = self.df[col].last_valid_index()

                if first_valid is not None and last_valid is not None:
                    first_date = self.df.loc[first_valid, 'fecha'].date()
                    last_date = self.df.loc[last_valid, 'fecha'].date()

                    self.logger.info(f"   • {col:25s}: {first_date} → {last_date}")

        # Guardar análisis
        missing_df.to_csv(self.output_dir / 'missing_data_analysis.csv', index=False)
        self.logger.info(f"\n💾 Análisis guardado en: {self.output_dir / 'missing_data_analysis.csv'}")

        return missing_df

    def analyze_correlations(self):
        """Análisis de correlaciones con BAP"""
        self.logger.info("")
        self.logger.info("=" * 80)
        self.logger.info("📊 ANÁLISIS DE CORRELACIONES CON BAP")
        self.logger.info("=" * 80)

        # Crear DataFrame solo con datos completos para correlación
        df_corr = self.df.select_dtypes(include=[np.number]).copy()

        # Calcular correlaciones con bap_close
        correlations = df_corr.corr()['bap_close'].sort_values(ascending=False)

        self.logger.info("\n🎯 Correlaciones con bap_close (ordenadas):")
        for col, corr in correlations.items():
            if col != 'bap_close':
                # Clasificar magnitud
                if abs(corr) >= 0.7:
                    strength = "MUY FUERTE"
                elif abs(corr) >= 0.5:
                    strength = "FUERTE"
                elif abs(corr) >= 0.3:
                    strength = "MODERADA"
                elif abs(corr) >= 0.1:
                    strength = "DÉBIL"
                else:
                    strength = "MUY DÉBIL"

                sign = "+" if corr > 0 else "-"

                self.logger.info(f"   {sign} {col:30s}: {corr:7.4f}  [{strength}]")

        # Guardar matriz de correlación completa
        corr_matrix = df_corr.corr()
        corr_matrix.to_csv(self.output_dir / 'correlation_matrix.csv')

        # Crear heatmap de correlaciones (solo con BAP y variables macro)
        fig, ax = plt.subplots(figsize=(14, 10))

        # Seleccionar columnas relevantes
        key_cols = ['bap_close', 'tipo_cambio', 'tasa_referencia', 'pbi_mensual',
                    'precio_cobre_usd_ton', 'precio_zinc_usd_ton', 'precio_petroleo_wti_usd',
                    'fed_funds_rate', 'us_treasury_10y', 'gold_price', 'vix', 'sp500',
                    'news_sentiment_mean']

        key_cols = [col for col in key_cols if col in df_corr.columns]

        sns.heatmap(df_corr[key_cols].corr(), annot=True, fmt='.2f', cmap='coolwarm',
                    center=0, vmin=-1, vmax=1, ax=ax, square=True)
        plt.title('Matriz de Correlación - Variables Clave vs BAP', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(self.output_dir / 'correlation_heatmap.png', dpi=300, bbox_inches='tight')
        plt.close()

        self.logger.info(f"\n💾 Heatmap guardado en: {self.output_dir / 'correlation_heatmap.png'}")

        return correlations

    def analyze_distributions(self):
        """Análisis de distribuciones y estadísticas descriptivas"""
        self.logger.info("")
        self.logger.info("=" * 80)
        self.logger.info("📊 ANÁLISIS DE DISTRIBUCIONES")
        self.logger.info("=" * 80)

        # Estadísticas descriptivas
        desc = self.df.describe()

        self.logger.info("\n📋 Estadísticas descriptivas (variables clave):")

        key_vars = ['bap_close', 'bap_volume', 'tipo_cambio', 'precio_cobre_usd_ton',
                    'vix', 'sp500', 'news_sentiment_mean']

        for var in key_vars:
            if var in self.df.columns:
                data = self.df[var].dropna()

                if len(data) > 0:
                    self.logger.info(f"\n   • {var}:")
                    self.logger.info(f"      - Media:     {data.mean():.4f}")
                    self.logger.info(f"      - Mediana:   {data.median():.4f}")
                    self.logger.info(f"      - Std:       {data.std():.4f}")
                    self.logger.info(f"      - Min:       {data.min():.4f}")
                    self.logger.info(f"      - Max:       {data.max():.4f}")
                    self.logger.info(f"      - Skewness:  {data.skew():.4f}")
                    self.logger.info(f"      - Kurtosis:  {data.kurtosis():.4f}")

        # Guardar estadísticas
        desc.to_csv(self.output_dir / 'descriptive_statistics.csv')

        # Test de normalidad para variables clave
        self.logger.info("\n🔬 Test de Normalidad (Shapiro-Wilk):")

        for var in ['bap_close', 'vix', 'sp500', 'precio_cobre_usd_ton']:
            if var in self.df.columns:
                data = self.df[var].dropna()

                if len(data) > 3:
                    # Shapiro-Wilk test (usa sample si es muy grande)
                    sample = data.sample(min(5000, len(data)))
                    stat, p_value = stats.shapiro(sample)

                    is_normal = "✅ NORMAL" if p_value > 0.05 else "❌ NO NORMAL"

                    self.logger.info(f"   • {var:30s}: p-value={p_value:.6f}  [{is_normal}]")

        return desc

    def analyze_stationarity(self):
        """Análisis de estacionariedad (ADF test)"""
        self.logger.info("")
        self.logger.info("=" * 80)
        self.logger.info("📈 ANÁLISIS DE ESTACIONARIEDAD (ADF Test)")
        self.logger.info("=" * 80)

        self.logger.info("\n🔬 Augmented Dickey-Fuller Test:")
        self.logger.info("   (H0: Serie tiene raíz unitaria = NO estacionaria)")
        self.logger.info("   (H1: Serie es estacionaria)")
        self.logger.info("")

        results = []

        for col in self.df.select_dtypes(include=[np.number]).columns:
            if col in ['bap_close', 'tipo_cambio', 'precio_cobre_usd_ton', 'vix', 'sp500', 'gold_price']:
                data = self.df[col].dropna()

                if len(data) > 10:
                    # ADF test
                    result = adfuller(data, autolag='AIC')
                    adf_stat, p_value = result[0], result[1]

                    is_stationary = "✅ ESTACIONARIA" if p_value < 0.05 else "❌ NO ESTACIONARIA"

                    self.logger.info(f"   • {col:30s}: ADF={adf_stat:8.4f}, p-value={p_value:.6f}  [{is_stationary}]")

                    results.append({
                        'variable': col,
                        'adf_statistic': adf_stat,
                        'p_value': p_value,
                        'is_stationary': p_value < 0.05
                    })

        # Guardar resultados
        pd.DataFrame(results).to_csv(self.output_dir / 'stationarity_tests.csv', index=False)

        self.logger.info("\n💡 Interpretación:")
        self.logger.info("   • Variables NO estacionarias → Usar RETORNOS (diferenciación)")
        self.logger.info("   • Variables estacionarias → Usar valores directamente")

        return results

    def analyze_observables_for_hmm(self):
        """Análisis específico de observables para HMM"""
        self.logger.info("")
        self.logger.info("=" * 80)
        self.logger.info("🎯 ANÁLISIS DE OBSERVABLES PARA HMM")
        self.logger.info("=" * 80)

        self.logger.info("\n📊 Observables propuestos para HMM:")

        # 1. Returns
        self.logger.info("\n1️⃣ RETURNS (bap_close):")
        self.df['bap_return'] = self.df['bap_close'].pct_change()
        ret_stats = self.df['bap_return'].describe()
        self.logger.info(f"   • Media:  {ret_stats['mean']:.6f}")
        self.logger.info(f"   • Std:    {ret_stats['std']:.6f}")
        self.logger.info(f"   • Min:    {ret_stats['min']:.6f}")
        self.logger.info(f"   • Max:    {ret_stats['max']:.6f}")
        self.logger.info(f"   • NaN:    {self.df['bap_return'].isna().sum()} ({self.df['bap_return'].isna().sum()/len(self.df)*100:.1f}%)")

        # 2. Volatility
        self.logger.info("\n2️⃣ VOLATILITY (rolling 30d std of returns):")
        self.df['bap_volatility'] = self.df['bap_return'].rolling(window=30).std()
        vol_stats = self.df['bap_volatility'].describe()
        self.logger.info(f"   • Media:  {vol_stats['mean']:.6f}")
        self.logger.info(f"   • Std:    {vol_stats['std']:.6f}")
        self.logger.info(f"   • Min:    {vol_stats['min']:.6f}")
        self.logger.info(f"   • Max:    {vol_stats['max']:.6f}")
        self.logger.info(f"   • NaN:    {self.df['bap_volatility'].isna().sum()} ({self.df['bap_volatility'].isna().sum()/len(self.df)*100:.1f}%)")

        # 3. Volume (normalizado)
        self.logger.info("\n3️⃣ VOLUME (bap_volume, normalizado):")
        vol_mean = self.df['bap_volume'].mean()
        vol_std = self.df['bap_volume'].std()
        self.df['bap_volume_norm'] = (self.df['bap_volume'] - vol_mean) / vol_std
        vol_norm_stats = self.df['bap_volume_norm'].describe()
        self.logger.info(f"   • Media:  {vol_norm_stats['mean']:.6f}")
        self.logger.info(f"   • Std:    {vol_norm_stats['std']:.6f}")
        self.logger.info(f"   • Min:    {vol_norm_stats['min']:.6f}")
        self.logger.info(f"   • Max:    {vol_norm_stats['max']:.6f}")

        # 4. Sentiment
        self.logger.info("\n4️⃣ SENTIMENT (news_sentiment_mean):")
        if 'news_sentiment_mean' in self.df.columns:
            sent_stats = self.df['news_sentiment_mean'].describe()
            self.logger.info(f"   • Media:  {sent_stats['mean']:.6f}")
            self.logger.info(f"   • Std:    {sent_stats['std']:.6f}")
            self.logger.info(f"   • Min:    {sent_stats['min']:.6f}")
            self.logger.info(f"   • Max:    {sent_stats['max']:.6f}")
            self.logger.info(f"   • NaN:    {self.df['news_sentiment_mean'].isna().sum()} ({self.df['news_sentiment_mean'].isna().sum()/len(self.df)*100:.1f}%)")

        # Correlación entre observables
        self.logger.info("\n📊 Correlación entre observables:")
        obs_cols = ['bap_return', 'bap_volatility', 'bap_volume_norm', 'news_sentiment_mean']
        obs_cols = [col for col in obs_cols if col in self.df.columns]

        obs_corr = self.df[obs_cols].corr()
        self.logger.info("")
        self.logger.info(obs_corr.to_string())

        obs_corr.to_csv(self.output_dir / 'observables_correlation.csv')

        return obs_corr

    def decide_imputation_strategy(self):
        """Recomendar estrategia de imputación"""
        self.logger.info("")
        self.logger.info("=" * 80)
        self.logger.info("💡 RECOMENDACIONES DE IMPUTACIÓN")
        self.logger.info("=" * 80)

        recommendations = []

        # Analizar cada columna
        for col in self.df.columns:
            if col == 'fecha':
                continue

            missing_pct = self.df[col].isna().sum() / len(self.df) * 100

            if missing_pct == 0:
                strategy = "✅ No requiere imputación"
            elif missing_pct < 5:
                strategy = "⚠️ Forward-fill o interpolación lineal"
            elif 5 <= missing_pct < 50:
                strategy = "🔄 Forward-fill (probablemente serie mensual)"
            else:
                strategy = "❌ Considerar ELIMINAR o usar indicador binario (tiene_dato)"

            recommendations.append({
                'column': col,
                'missing_pct': missing_pct,
                'strategy': strategy
            })

        # Mostrar recomendaciones
        self.logger.info("\n📋 Estrategias recomendadas:")
        for rec in recommendations:
            if rec['missing_pct'] > 0:
                self.logger.info(f"   • {rec['column']:30s} ({rec['missing_pct']:5.1f}% NaN): {rec['strategy']}")

        # Guardar recomendaciones
        pd.DataFrame(recommendations).to_csv(self.output_dir / 'imputation_recommendations.csv', index=False)

        self.logger.info(f"\n💾 Recomendaciones guardadas en: {self.output_dir / 'imputation_recommendations.csv'}")

        return recommendations

    def generate_summary_report(self):
        """Generar reporte resumen"""
        self.logger.info("")
        self.logger.info("=" * 80)
        self.logger.info("📄 REPORTE RESUMEN")
        self.logger.info("=" * 80)

        report = f"""
REPORTE DE ANÁLISIS EXPLORATORIO DE DATOS (EDA)
================================================
Fecha: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
Dataset: {self.data_path}

1. DIMENSIONES
--------------
- Total registros: {len(self.df)}
- Total columnas: {len(self.df.columns)}
- Rango de fechas: {self.df['fecha'].min().date()} a {self.df['fecha'].max().date()}

2. DATOS FALTANTES
------------------
{self.df.isnull().sum().to_string()}

3. VARIABLES CLAVE PARA HMM
----------------------------
Observables propuestos:
- Returns (bap_return): Cambio porcentual diario de BAP
- Volatility (bap_volatility): Rolling 30d std de returns
- Volume (bap_volume_norm): Volumen normalizado
- Sentiment (news_sentiment_mean): Promedio de sentiment de noticias

4. CORRELACIONES CON BAP
-------------------------
Variables con correlación más fuerte:
{self.df.select_dtypes(include=[np.number]).corr()['bap_close'].sort_values(ascending=False).head(10).to_string()}

5. PRÓXIMOS PASOS
-----------------
1. Aplicar estrategia de imputación recomendada
2. Crear features derivados (returns, volatility, etc.)
3. Normalizar variables para HMM
4. Definir estados ocultos del HMM (Bullish, Bearish, Sideways)
5. Entrenar HMM con Baum-Welch
"""

        # Guardar reporte
        with open(self.output_dir / 'eda_summary_report.txt', 'w', encoding='utf-8') as f:
            f.write(report)

        self.logger.info(report)
        self.logger.info(f"\n💾 Reporte guardado en: {self.output_dir / 'eda_summary_report.txt'}")

        return report

    def run_full_analysis(self):
        """Ejecutar análisis completo"""
        # Cargar datos
        self.load_data()

        # Ejecutar todos los análisis
        self.analyze_missing_data()
        self.analyze_correlations()
        self.analyze_distributions()
        self.analyze_stationarity()
        self.analyze_observables_for_hmm()
        self.decide_imputation_strategy()
        self.generate_summary_report()

        self.logger.info("")
        self.logger.info("=" * 80)
        self.logger.info("✅ ANÁLISIS EXPLORATORIO COMPLETADO")
        self.logger.info("=" * 80)
        self.logger.info(f"\n📂 Todos los resultados guardados en: {self.output_dir}")


def main():
    """Ejecutar EDA"""
    analyzer = EDAAnalyzer()
    analyzer.run_full_analysis()


if __name__ == "__main__":
    main()
