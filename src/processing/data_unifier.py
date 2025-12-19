"""
Script de Unificación de Datos
Fusiona todas las fuentes en un Master DataFrame:
- BAP prices
- BCRP macro (3 series)
- FRED commodities & rates (5 series)
- Market indices (Oro, VIX, S&P 500)
- News sentiment (1,214 clasificadas)
"""
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from src.utils.logger import get_logger


class DataUnifier:
    """Unificador de todas las fuentes de datos del proyecto"""

    def __init__(self):
        self.logger = get_logger("DataUnifier")
        self.data_dir = Path('data')
        self.raw_dir = self.data_dir / 'raw'
        self.processed_dir = self.data_dir / 'processed'

    def load_bap_prices(self) -> pd.DataFrame:
        """Carga precios de BAP"""
        self.logger.info("📊 Cargando precios BAP...")

        file_path = self.raw_dir / 'manual' / 'BAP.csv'
        df = pd.read_csv(file_path)

        # Convertir fecha (formato MM/DD/YYYY de Investing.com)
        df['Date'] = pd.to_datetime(df['Date'], format='%m/%d/%Y')

        # Limpiar precios (remover comas y K de volumen)
        df['Price'] = df['Price'].astype(str).str.replace(',', '').astype(float)
        df['Open'] = df['Open'].astype(str).str.replace(',', '').astype(float)
        df['High'] = df['High'].astype(str).str.replace(',', '').astype(float)
        df['Low'] = df['Low'].astype(str).str.replace(',', '').astype(float)

        # Limpiar volumen (remover K, M, B y convertir)
        def clean_volume(vol_str):
            if pd.isna(vol_str) or vol_str == '':
                return 0
            vol_str = str(vol_str).strip()
            if 'K' in vol_str:
                return float(vol_str.replace('K', '')) * 1000
            elif 'M' in vol_str:
                return float(vol_str.replace('M', '')) * 1000000
            elif 'B' in vol_str:
                return float(vol_str.replace('B', '')) * 1000000000
            else:
                return float(vol_str) if vol_str else 0

        df['Vol.'] = df['Vol.'].apply(clean_volume)

        # Renombrar columnas
        df = df.rename(columns={
            'Date': 'fecha',
            'Price': 'bap_close',
            'Open': 'bap_open',
            'High': 'bap_high',
            'Low': 'bap_low',
            'Vol.': 'bap_volume'
        })

        # Seleccionar columnas relevantes
        df = df[['fecha', 'bap_open', 'bap_high', 'bap_low', 'bap_close', 'bap_volume']]

        df = df.sort_values('fecha').reset_index(drop=True)

        self.logger.info(f"✅ BAP: {len(df)} registros ({df['fecha'].min().date()} a {df['fecha'].max().date()})")
        return df

    def load_bcrp_data(self) -> pd.DataFrame:
        """Carga datos BCRP (tipo cambio, tasa referencia, PBI)"""
        self.logger.info("📊 Cargando datos BCRP...")

        # Buscar archivo más reciente
        bcrp_files = list(self.raw_dir.glob('bcrp_data_*.csv'))
        if not bcrp_files:
            self.logger.warning("⚠️ No se encontró archivo BCRP")
            return pd.DataFrame()

        latest_file = max(bcrp_files, key=lambda x: x.stat().st_mtime)
        df = pd.read_csv(latest_file)

        # Convertir fecha
        df['fecha'] = pd.to_datetime(df['fecha'])
        df = df.sort_values('fecha').reset_index(drop=True)

        self.logger.info(f"✅ BCRP: {len(df)} registros, {len(df.columns)-1} series")
        return df

    def load_fred_data(self) -> pd.DataFrame:
        """Carga datos FRED (commodities + tasas)"""
        self.logger.info("📊 Cargando datos FRED...")

        # Buscar archivo más reciente
        fred_files = list(self.raw_dir.glob('fred_data_*.csv'))
        if not fred_files:
            self.logger.warning("⚠️ No se encontró archivo FRED")
            return pd.DataFrame()

        latest_file = max(fred_files, key=lambda x: x.stat().st_mtime)
        df = pd.read_csv(latest_file)

        # Convertir fecha
        df['fecha'] = pd.to_datetime(df['fecha'])
        df = df.sort_values('fecha').reset_index(drop=True)

        self.logger.info(f"✅ FRED: {len(df)} registros, {len(df.columns)-1} series")
        return df

    def load_market_indices(self) -> pd.DataFrame:
        """Carga índices de mercado (Oro, VIX, S&P 500)"""
        self.logger.info("📊 Cargando índices de mercado...")

        manual_dir = self.raw_dir / 'manual'

        # Mapeo de archivos
        files = {
            'XAU_USD Historical Data.csv': 'gold_price',
            'CBOE Volatility Index Historical Data.csv': 'vix',
            'S&P 500 Historical Data.csv': 'sp500'
        }

        dfs = []

        for filename, col_name in files.items():
            file_path = manual_dir / filename

            if not file_path.exists():
                self.logger.warning(f"⚠️ No encontrado: {filename}")
                continue

            # Leer CSV de Investing.com
            df_temp = pd.read_csv(file_path)

            # Convertir fecha (formato MM/DD/YYYY)
            df_temp['Date'] = pd.to_datetime(df_temp['Date'], format='%m/%d/%Y')

            # Limpiar precio (remover comas)
            df_temp['Price'] = df_temp['Price'].astype(str).str.replace(',', '').astype(float)

            # Crear DataFrame temporal
            df_index = df_temp[['Date', 'Price']].copy()
            df_index.columns = ['fecha', col_name]

            dfs.append(df_index)
            self.logger.info(f"✅ {col_name}: {len(df_index)} registros")

        if not dfs:
            return pd.DataFrame()

        # Merge todos los índices
        df_result = dfs[0]
        for df in dfs[1:]:
            df_result = df_result.merge(df, on='fecha', how='outer')

        df_result = df_result.sort_values('fecha').reset_index(drop=True)

        return df_result

    def load_news_sentiment(self) -> pd.DataFrame:
        """Carga sentiment de noticias clasificadas"""
        self.logger.info("📊 Cargando news sentiment...")

        file_path = self.processed_dir / 'gestion_unified_classified.csv'

        if not file_path.exists():
            self.logger.warning("⚠️ No se encontró archivo de noticias clasificadas")
            return pd.DataFrame()

        df = pd.read_csv(file_path)

        # Parsear fecha (formato DD/MM/YYYY_HH:MM o similar)
        if 'fecha' in df.columns:
            # Extraer solo fecha (ignorar hora)
            df['fecha'] = pd.to_datetime(df['fecha'].str.split('_').str[0], format='%d/%m/%Y', errors='coerce')
        elif 'fecha_parsed' in df.columns:
            df['fecha'] = pd.to_datetime(df['fecha_parsed'])

        # Filtrar filas sin fecha
        df = df.dropna(subset=['fecha'])

        # Agregar por día (puede haber múltiples noticias por día)
        df_agg = df.groupby('fecha').agg({
            'relevancia': 'mean',
            'sentiment': 'mean',
            'titulo': 'count'  # Contar noticias por día
        }).reset_index()

        df_agg.columns = ['fecha', 'news_relevancia_mean', 'news_sentiment_mean', 'news_count']

        self.logger.info(f"✅ News: {len(df_agg)} días con noticias (de {len(df)} noticias totales)")

        return df_agg

    def unify_all(self, output_file: str = 'data/processed/master_dataset.csv') -> pd.DataFrame:
        """
        Unifica todos los datasets en un Master DataFrame

        Retorna:
        --------
        pd.DataFrame con todas las fuentes fusionadas
        """
        self.logger.info("=" * 80)
        self.logger.info("🚀 UNIFICACIÓN DE DATOS - Master DataFrame")
        self.logger.info("=" * 80)
        self.logger.info("")

        # Cargar todos los datasets
        df_bap = self.load_bap_prices()
        df_bcrp = self.load_bcrp_data()
        df_fred = self.load_fred_data()
        df_indices = self.load_market_indices()
        df_news = self.load_news_sentiment()

        self.logger.info("")
        self.logger.info("=" * 80)
        self.logger.info("🔄 FUSIONANDO DATASETS...")
        self.logger.info("=" * 80)

        # Empezar con BAP como base (tiene todos los días de trading)
        df_master = df_bap.copy()

        # Merge BCRP
        if not df_bcrp.empty:
            df_master = df_master.merge(df_bcrp, on='fecha', how='left')
            self.logger.info(f"✅ BCRP merged: {len(df_bcrp.columns)-1} columnas añadidas")

        # Merge FRED
        if not df_fred.empty:
            df_master = df_master.merge(df_fred, on='fecha', how='left')
            self.logger.info(f"✅ FRED merged: {len(df_fred.columns)-1} columnas añadidas")

        # Merge Market Indices
        if not df_indices.empty:
            df_master = df_master.merge(df_indices, on='fecha', how='left')
            self.logger.info(f"✅ Índices merged: {len(df_indices.columns)-1} columnas añadidas")

        # Merge News
        if not df_news.empty:
            df_master = df_master.merge(df_news, on='fecha', how='left')
            # Fill NaN en news (días sin noticias)
            df_master['news_count'] = df_master['news_count'].fillna(0)
            self.logger.info(f"✅ News merged: {len(df_news.columns)-1} columnas añadidas")

        self.logger.info("")
        self.logger.info("=" * 80)
        self.logger.info("🔧 PROCESAMIENTO FINAL...")
        self.logger.info("=" * 80)

        # Forward-fill para series mensuales (BCRP, FRED)
        self.logger.info("📊 Aplicando forward-fill para series mensuales...")

        # Identificar columnas con muchos NaN (probablemente mensuales)
        nan_cols = []
        for col in df_master.columns:
            if col != 'fecha':
                nan_pct = df_master[col].isna().sum() / len(df_master) * 100
                if nan_pct > 50:  # Si >50% son NaN, es probablemente mensual
                    nan_cols.append(col)

        if nan_cols:
            self.logger.info(f"   Columnas mensuales detectadas: {len(nan_cols)}")
            df_master[nan_cols] = df_master[nan_cols].ffill()

        # Ordenar por fecha
        df_master = df_master.sort_values('fecha').reset_index(drop=True)

        # Resumen final
        self.logger.info("")
        self.logger.info("=" * 80)
        self.logger.info("📊 RESUMEN MASTER DATASET")
        self.logger.info("=" * 80)
        self.logger.info(f"Total registros: {len(df_master)}")
        self.logger.info(f"Total columnas: {len(df_master.columns)}")
        self.logger.info(f"Rango de fechas: {df_master['fecha'].min().date()} a {df_master['fecha'].max().date()}")
        self.logger.info("")

        # Estadísticas de completitud
        self.logger.info("📋 Completitud de datos:")
        for col in df_master.columns:
            if col != 'fecha':
                non_null = df_master[col].notna().sum()
                pct = (non_null / len(df_master)) * 100
                self.logger.info(f"   • {col}: {pct:.1f}% completo")

        # Guardar
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df_master.to_csv(output_path, index=False, encoding='utf-8')

        self.logger.info("")
        self.logger.info(f"💾 Guardado: {output_path}")
        self.logger.info("✅ UNIFICACIÓN COMPLETADA")

        return df_master


def main():
    """Ejecutar unificación"""
    unifier = DataUnifier()
    df_master = unifier.unify_all()

    if not df_master.empty:
        print("\n" + "=" * 80)
        print("📊 MUESTRA DEL MASTER DATASET (últimas 10 filas)")
        print("=" * 80)
        print(df_master.tail(10).to_string())
        print(f"\n📈 Shape final: {df_master.shape}")
        print(f"📋 Columnas: {list(df_master.columns)}")


if __name__ == "__main__":
    main()
