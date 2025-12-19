"""
Preprocesamiento de Datos para HMM
===================================

Aplica las decisiones del EDA:
1. Forward-fill para variables macro (tipo_cambio, BCRP, FRED)
2. Rellenar news_sentiment_mean con 0 (neutral) para días sin noticias
3. Crear 5 observables para HMM:
   - bap_return (retornos diarios)
   - bap_volatility (volatilidad rolling 30d)
   - bap_volume_norm (volumen normalizado)
   - news_sentiment_mean (sentiment rellenado)
   - vix (índice de volatilidad, estacionaria)

Output: Dataset limpio listo para entrenar HMM
"""

import pandas as pd
import numpy as np
from pathlib import Path
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from src.utils.logger import get_logger


class DataPreprocessor:
    """Preprocesador de datos para HMM"""

    def __init__(self, input_path: str = 'data/processed/master_dataset.csv'):
        self.logger = get_logger("DataPreprocessor")
        self.input_path = Path(input_path)
        self.output_dir = Path('data/processed')
        self.df = None

    def load_data(self):
        """Carga master dataset"""
        self.logger.info("=" * 80)
        self.logger.info("🔧 PREPROCESAMIENTO DE DATOS PARA HMM")
        self.logger.info("=" * 80)
        self.logger.info("")

        self.df = pd.read_csv(self.input_path)
        self.df['fecha'] = pd.to_datetime(self.df['fecha'])

        self.logger.info(f"✅ Dataset cargado: {self.df.shape}")
        self.logger.info(f"📅 Rango: {self.df['fecha'].min().date()} a {self.df['fecha'].max().date()}")
        self.logger.info("")

        return self.df

    def apply_imputation(self):
        """Aplica estrategia de imputación decidida en EDA"""
        self.logger.info("=" * 80)
        self.logger.info("🔄 APLICANDO IMPUTACIÓN")
        self.logger.info("=" * 80)

        # 1. Forward-fill para variables macro
        self.logger.info("\n1️⃣ Forward-fill para variables macro (BCRP, FRED):")

        macro_cols = [
            'tipo_cambio',
            'tasa_referencia',
            'pbi_mensual',
            'precio_cobre_usd_ton',
            'precio_zinc_usd_ton',
            'precio_petroleo_wti_usd',
            'us_treasury_10y',
            'news_relevancia_mean'
        ]

        for col in macro_cols:
            if col in self.df.columns:
                before_nan = self.df[col].isna().sum()
                self.df[col] = self.df[col].ffill()
                after_nan = self.df[col].isna().sum()

                self.logger.info(
                    f"   • {col:30s}: {before_nan:4d} → {after_nan:4d} NaN"
                )

        # 2. Rellenar news_sentiment_mean con 0 (neutral)
        self.logger.info("\n2️⃣ Rellenar news_sentiment_mean con 0 (neutral):")

        if 'news_sentiment_mean' in self.df.columns:
            before_nan = self.df['news_sentiment_mean'].isna().sum()
            self.df['news_sentiment_mean'] = self.df['news_sentiment_mean'].fillna(0)
            after_nan = self.df['news_sentiment_mean'].isna().sum()

            self.logger.info(
                f"   • news_sentiment_mean: {before_nan:4d} → {after_nan:4d} NaN (rellenado con 0)"
            )

        self.logger.info("")
        self.logger.info("✅ Imputación completada")

        return self.df

    def create_observables(self):
        """Crea los 5 observables para HMM"""
        self.logger.info("")
        self.logger.info("=" * 80)
        self.logger.info("🎯 CREANDO OBSERVABLES PARA HMM")
        self.logger.info("=" * 80)

        # Observable 1: Returns (retornos diarios)
        self.logger.info("\n1️⃣ Returns (bap_return):")
        self.df['bap_return'] = self.df['bap_close'].pct_change()

        # Fill primer NaN con 0
        self.df['bap_return'] = self.df['bap_return'].fillna(0)

        self.logger.info(f"   • Media:  {self.df['bap_return'].mean():.6f}")
        self.logger.info(f"   • Std:    {self.df['bap_return'].std():.6f}")
        self.logger.info(f"   • Min:    {self.df['bap_return'].min():.6f}")
        self.logger.info(f"   • Max:    {self.df['bap_return'].max():.6f}")
        self.logger.info(f"   • NaN:    {self.df['bap_return'].isna().sum()}")

        # Observable 2: Volatility (rolling 30d std)
        self.logger.info("\n2️⃣ Volatility (bap_volatility):")
        self.df['bap_volatility'] = self.df['bap_return'].rolling(window=30, min_periods=1).std()

        self.logger.info(f"   • Media:  {self.df['bap_volatility'].mean():.6f}")
        self.logger.info(f"   • Std:    {self.df['bap_volatility'].std():.6f}")
        self.logger.info(f"   • Min:    {self.df['bap_volatility'].min():.6f}")
        self.logger.info(f"   • Max:    {self.df['bap_volatility'].max():.6f}")
        self.logger.info(f"   • NaN:    {self.df['bap_volatility'].isna().sum()}")

        # Observable 3: Volume normalizado (Z-score)
        self.logger.info("\n3️⃣ Volume normalizado (bap_volume_norm):")
        vol_mean = self.df['bap_volume'].mean()
        vol_std = self.df['bap_volume'].std()
        self.df['bap_volume_norm'] = (self.df['bap_volume'] - vol_mean) / vol_std

        self.logger.info(f"   • Media:  {self.df['bap_volume_norm'].mean():.6f}")
        self.logger.info(f"   • Std:    {self.df['bap_volume_norm'].std():.6f}")
        self.logger.info(f"   • Min:    {self.df['bap_volume_norm'].min():.6f}")
        self.logger.info(f"   • Max:    {self.df['bap_volume_norm'].max():.6f}")
        self.logger.info(f"   • NaN:    {self.df['bap_volume_norm'].isna().sum()}")

        # Observable 4: Sentiment (ya rellenado con 0)
        self.logger.info("\n4️⃣ Sentiment (news_sentiment_mean):")
        if 'news_sentiment_mean' in self.df.columns:
            self.logger.info(f"   • Media:  {self.df['news_sentiment_mean'].mean():.6f}")
            self.logger.info(f"   • Std:    {self.df['news_sentiment_mean'].std():.6f}")
            self.logger.info(f"   • Min:    {self.df['news_sentiment_mean'].min():.6f}")
            self.logger.info(f"   • Max:    {self.df['news_sentiment_mean'].max():.6f}")
            self.logger.info(f"   • NaN:    {self.df['news_sentiment_mean'].isna().sum()}")

        # Observable 5: VIX (usar directamente, ya es estacionaria)
        self.logger.info("\n5️⃣ VIX (CBOE Volatility Index):")
        self.logger.info(f"   • Media:  {self.df['vix'].mean():.6f}")
        self.logger.info(f"   • Std:    {self.df['vix'].std():.6f}")
        self.logger.info(f"   • Min:    {self.df['vix'].min():.6f}")
        self.logger.info(f"   • Max:    {self.df['vix'].max():.6f}")
        self.logger.info(f"   • NaN:    {self.df['vix'].isna().sum()}")

        self.logger.info("")
        self.logger.info("✅ Observables creados")

        return self.df

    def normalize_observables(self):
        """Normaliza observables para HMM (Z-score)"""
        self.logger.info("")
        self.logger.info("=" * 80)
        self.logger.info("📏 NORMALIZANDO OBSERVABLES (Z-score)")
        self.logger.info("=" * 80)

        observables = [
            'bap_return',
            'bap_volatility',
            'bap_volume_norm',  # Ya normalizado
            'news_sentiment_mean',
            'vix'
        ]

        # Crear columnas normalizadas
        for obs in observables:
            if obs in self.df.columns:
                if obs == 'bap_volume_norm':
                    # Ya está normalizado, solo copiar
                    self.df[f'{obs}_z'] = self.df[obs]
                    self.logger.info(f"   • {obs:25s}: Ya normalizado (copiado)")
                else:
                    # Normalizar con Z-score
                    mean = self.df[obs].mean()
                    std = self.df[obs].std()

                    if std > 0:
                        self.df[f'{obs}_z'] = (self.df[obs] - mean) / std
                        self.logger.info(
                            f"   • {obs:25s}: Normalizado (μ={mean:.4f}, σ={std:.4f})"
                        )
                    else:
                        self.df[f'{obs}_z'] = 0
                        self.logger.info(f"   • {obs:25s}: ⚠️ Std=0, rellenado con 0")

        self.logger.info("")
        self.logger.info("✅ Normalización completada")

        return self.df

    def create_hmm_dataset(self):
        """Crea dataset específico para HMM con solo observables normalizados"""
        self.logger.info("")
        self.logger.info("=" * 80)
        self.logger.info("🎯 CREANDO DATASET PARA HMM")
        self.logger.info("=" * 80)

        # Columnas para HMM
        hmm_cols = [
            'fecha',
            'bap_close',  # Para referencia (no observable)
            'bap_return_z',
            'bap_volatility_z',
            'bap_volume_norm_z',
            'news_sentiment_mean_z',
            'vix_z'
        ]

        # Verificar que existan
        missing_cols = [col for col in hmm_cols if col not in self.df.columns]
        if missing_cols:
            self.logger.error(f"❌ Columnas faltantes: {missing_cols}")
            return None

        df_hmm = self.df[hmm_cols].copy()

        # Verificar NaN finales
        nan_count = df_hmm.isna().sum()
        if nan_count.sum() > 0:
            self.logger.warning("\n⚠️ Datos faltantes detectados:")
            for col, count in nan_count.items():
                if count > 0:
                    self.logger.warning(f"   • {col}: {count} NaN")

            # Eliminar filas con NaN (si las hay)
            before_len = len(df_hmm)
            df_hmm = df_hmm.dropna()
            after_len = len(df_hmm)

            if before_len != after_len:
                self.logger.warning(
                    f"\n⚠️ Eliminadas {before_len - after_len} filas con NaN"
                )

        self.logger.info(f"\n📊 Dataset HMM final:")
        self.logger.info(f"   • Registros:  {len(df_hmm)}")
        self.logger.info(f"   • Columnas:   {len(df_hmm.columns)}")
        self.logger.info(f"   • Rango:      {df_hmm['fecha'].min().date()} a {df_hmm['fecha'].max().date()}")
        self.logger.info(f"   • NaN total:  {df_hmm.isna().sum().sum()}")

        return df_hmm

    def save_datasets(self, df_full, df_hmm):
        """Guarda datasets preprocesados"""
        self.logger.info("")
        self.logger.info("=" * 80)
        self.logger.info("💾 GUARDANDO DATASETS")
        self.logger.info("=" * 80)

        # 1. Dataset completo con imputación
        output_full = self.output_dir / 'master_dataset_clean.csv'
        df_full.to_csv(output_full, index=False, encoding='utf-8')
        self.logger.info(f"\n✅ Dataset completo limpio guardado:")
        self.logger.info(f"   📁 {output_full}")
        self.logger.info(f"   📊 Shape: {df_full.shape}")

        # 2. Dataset solo para HMM
        output_hmm = self.output_dir / 'hmm_dataset.csv'
        df_hmm.to_csv(output_hmm, index=False, encoding='utf-8')
        self.logger.info(f"\n✅ Dataset HMM guardado:")
        self.logger.info(f"   📁 {output_hmm}")
        self.logger.info(f"   📊 Shape: {df_hmm.shape}")

        # 3. Guardar solo observables como matriz numpy (para HMM)
        obs_cols = [
            'bap_return_z',
            'bap_volatility_z',
            'bap_volume_norm_z',
            'news_sentiment_mean_z',
            'vix_z'
        ]

        obs_matrix = df_hmm[obs_cols].values
        output_npy = self.output_dir / 'hmm_observables.npy'
        np.save(output_npy, obs_matrix)

        self.logger.info(f"\n✅ Matriz de observables guardada:")
        self.logger.info(f"   📁 {output_npy}")
        self.logger.info(f"   📊 Shape: {obs_matrix.shape} (registros × observables)")

        return output_full, output_hmm, output_npy

    def generate_preprocessing_report(self, df_full, df_hmm):
        """Genera reporte de preprocesamiento"""
        self.logger.info("")
        self.logger.info("=" * 80)
        self.logger.info("📄 REPORTE DE PREPROCESAMIENTO")
        self.logger.info("=" * 80)

        report = f"""
REPORTE DE PREPROCESAMIENTO - HMM
==================================
Fecha: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}

1. ESTRATEGIA DE IMPUTACIÓN APLICADA
-------------------------------------
✅ Variables macro (BCRP, FRED): Forward-fill
✅ News sentiment: Rellenado con 0 (neutral)

2. OBSERVABLES CREADOS PARA HMM (5)
------------------------------------
1. bap_return_z         - Retornos diarios normalizados
2. bap_volatility_z     - Volatilidad rolling 30d normalizada
3. bap_volume_norm_z    - Volumen normalizado (Z-score)
4. news_sentiment_mean_z - Sentiment de noticias normalizado
5. vix_z                - Índice VIX normalizado

3. DATASET COMPLETO LIMPIO
---------------------------
- Registros: {len(df_full)}
- Columnas:  {len(df_full.columns)}
- NaN total: {df_full.isna().sum().sum()}

4. DATASET HMM
--------------
- Registros: {len(df_hmm)}
- Columnas:  {len(df_hmm.columns)}
- NaN total: {df_hmm.isna().sum().sum()}
- Observables: 5 (normalizados con Z-score)

5. ESTADÍSTICAS DE OBSERVABLES
-------------------------------
{df_hmm[['bap_return_z', 'bap_volatility_z', 'bap_volume_norm_z', 'news_sentiment_mean_z', 'vix_z']].describe().to_string()}

6. PRÓXIMOS PASOS
-----------------
1. Definir estados ocultos del HMM (Bullish, Bearish, Sideways)
2. Entrenar HMM con algoritmo Baum-Welch
3. Decodificar estados con algoritmo de Viterbi
4. Evaluar calidad de estados identificados
5. Usar estados como input para agente RL
"""

        # Guardar reporte
        output_report = self.output_dir / 'preprocessing_report.txt'
        with open(output_report, 'w', encoding='utf-8') as f:
            f.write(report)

        self.logger.info(report)
        self.logger.info(f"\n💾 Reporte guardado en: {output_report}")

        return report

    def run_full_preprocessing(self):
        """Ejecutar preprocesamiento completo"""
        # Cargar datos
        self.load_data()

        # Aplicar imputación
        self.apply_imputation()

        # Crear observables
        self.create_observables()

        # Normalizar observables
        self.normalize_observables()

        # Crear dataset HMM
        df_hmm = self.create_hmm_dataset()

        if df_hmm is None:
            self.logger.error("❌ Error al crear dataset HMM")
            return None

        # Guardar datasets
        output_full, output_hmm, output_npy = self.save_datasets(self.df, df_hmm)

        # Generar reporte
        self.generate_preprocessing_report(self.df, df_hmm)

        self.logger.info("")
        self.logger.info("=" * 80)
        self.logger.info("✅ PREPROCESAMIENTO COMPLETADO")
        self.logger.info("=" * 80)
        self.logger.info(f"\n📂 Archivos generados:")
        self.logger.info(f"   1. {output_full}")
        self.logger.info(f"   2. {output_hmm}")
        self.logger.info(f"   3. {output_npy}")

        return self.df, df_hmm


def main():
    """Ejecutar preprocesamiento"""
    preprocessor = DataPreprocessor()
    df_full, df_hmm = preprocessor.run_full_preprocessing()

    if df_hmm is not None:
        print("\n" + "=" * 80)
        print("📊 MUESTRA DEL DATASET HMM (últimas 10 filas)")
        print("=" * 80)
        print(df_hmm.tail(10).to_string())
        print(f"\n📈 Shape final: {df_hmm.shape}")


if __name__ == "__main__":
    main()
