"""
Extractor de Índices de Mercado usando yfinance
Extrae: Oro, VIX, S&P 500
"""
import yfinance as yf
import pandas as pd
from datetime import datetime
from pathlib import Path
import sys
import os
from typing import Dict

# Agregar el directorio raíz al path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from src.utils.logger import get_logger


class MarketIndicesExtractor:
    """
    Extractor de índices de mercado global usando yfinance

    Índices:
    - GC=F: Oro (Gold Futures)
    - ^VIX: CBOE Volatility Index
    - ^GSPC: S&P 500 Index
    """

    # Tickers a extraer
    TICKERS = {
        'GC=F': {
            'name': 'Oro (Gold Futures)',
            'column': 'precio_oro_usd_oz',
            'justificacion': 'Safe haven en crisis. Perú es 6to productor mundial de oro.',
            'price_field': 'Close'
        },
        '^VIX': {
            'name': 'CBOE Volatility Index (VIX)',
            'column': 'vix',
            'justificacion': 'Mide miedo del mercado. Sell-off en emergentes cuando VIX sube.',
            'price_field': 'Close'
        },
        '^GSPC': {
            'name': 'S&P 500 Index',
            'column': 'sp500',
            'justificacion': 'Apetito por riesgo global. Correlación positiva con BAP.',
            'price_field': 'Close'
        }
    }

    def __init__(self, output_dir='data/raw'):
        """
        Inicializa el extractor de índices de mercado

        Parámetros:
        -----------
        output_dir : str
            Directorio de salida
        """
        self.logger = get_logger("MarketIndicesExtractor")
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def get_ticker_data(self, ticker: str, start_date: str, end_date: str) -> pd.Series:
        """
        Descarga datos de un ticker usando yfinance

        Parámetros:
        -----------
        ticker : str
            Símbolo del ticker (ej: 'GC=F', '^VIX')
        start_date : str
            Fecha de inicio (YYYY-MM-DD)
        end_date : str
            Fecha de fin (YYYY-MM-DD)

        Retorna:
        --------
        pd.Series con precios de cierre indexados por fecha
        """
        try:
            self.logger.info(f"📡 Descargando {ticker} ({self.TICKERS[ticker]['name']})")

            # Usar Ticker().history() en lugar de download() - más estable
            ticker_obj = yf.Ticker(ticker)
            data = ticker_obj.history(start=start_date, end=end_date)

            if data.empty:
                self.logger.warning(f"⚠️ {ticker}: No se encontraron datos")
                return pd.Series(dtype=float)

            # Extraer columna de precio (Close)
            price_field = self.TICKERS[ticker]['price_field']

            if price_field in data.columns:
                prices = data[price_field]
            else:
                self.logger.error(f"❌ {ticker}: No se encontró columna '{price_field}'")
                return pd.Series(dtype=float)

            self.logger.info(
                f"✅ {ticker}: {len(prices)} observaciones "
                f"({prices.index.min().strftime('%Y-%m-%d')} a {prices.index.max().strftime('%Y-%m-%d')})"
            )

            return prices

        except Exception as e:
            self.logger.error(f"❌ Error descargando {ticker}: {e}")
            return pd.Series(dtype=float)

    def extract_all(self, start_date: str = '2019-12-12', end_date: str = '2025-12-16') -> pd.DataFrame:
        """
        Extrae todos los índices y unifica en un DataFrame

        Parámetros:
        -----------
        start_date : str
            Fecha de inicio (YYYY-MM-DD)
        end_date : str
            Fecha de fin (YYYY-MM-DD)

        Retorna:
        --------
        pd.DataFrame con columnas: fecha, precio_oro_usd_oz, vix, sp500
        """
        self.logger.info("=" * 80)
        self.logger.info("🚀 MARKET INDICES EXTRACTOR")
        self.logger.info("=" * 80)
        self.logger.info(f"Fuente: Yahoo Finance (yfinance)")
        self.logger.info(f"Período: {start_date} a {end_date}")
        self.logger.info("")

        # Crear rango de fechas completo (días de trading)
        date_range = pd.date_range(start=start_date, end=end_date, freq='D')
        df = pd.DataFrame(index=date_range)
        df.index.name = 'fecha'

        # Extraer cada ticker
        for ticker, config in self.TICKERS.items():
            self.logger.info(f"📊 Serie: {config['name']}")
            self.logger.info(f"   Ticker: {ticker}")

            prices = self.get_ticker_data(ticker, start_date, end_date)

            if not prices.empty:
                # Merge con el DataFrame principal
                df[config['column']] = prices
                self.logger.info(f"✅ {config['column']}: Añadida al dataset")
            else:
                self.logger.warning(f"⚠️ {config['column']}: No se pudo obtener datos")

            self.logger.info("")

        # Reset index para que fecha sea una columna
        df = df.reset_index()

        # Forward-fill para días sin datos (fines de semana, feriados)
        for col in df.columns:
            if col != 'fecha':
                df[col] = df[col].ffill()

        # Resumen
        self.logger.info("=" * 80)
        self.logger.info("📊 RESUMEN DE EXTRACCIÓN")
        self.logger.info("=" * 80)

        tickers_ok = sum(1 for col in df.columns if col != 'fecha' and not df[col].isna().all())
        self.logger.info(f"Índices extraídos: {tickers_ok}/{len(self.TICKERS)}")
        self.logger.info(f"Rango de fechas: {start_date} a {end_date}")
        self.logger.info(f"Total de registros: {len(df)}")
        self.logger.info("")

        self.logger.info("📋 Columnas generadas:")
        for col in df.columns:
            if col != 'fecha':
                non_null = df[col].notna().sum()
                pct = (non_null / len(df)) * 100
                self.logger.info(f"   • {col}: {non_null} valores ({pct:.1f}% completo)")

        # Guardar
        timestamp = datetime.now().strftime('%Y%m%d')
        output_file = self.output_dir / f"market_indices_{timestamp}.csv"
        df.to_csv(output_file, index=False, encoding='utf-8')

        self.logger.info("")
        self.logger.info(f"💾 Guardado: {output_file}")
        self.logger.info("✅ EXTRACCIÓN COMPLETADA")

        return df


def main():
    """
    Función de prueba
    """
    print("\n" + "=" * 80)
    print("🚀 MARKET INDICES EXTRACTOR - Prueba")
    print("=" * 80)
    print("")

    extractor = MarketIndicesExtractor()

    # Extraer últimos 30 días para prueba rápida
    from datetime import datetime, timedelta
    end_date = datetime.now().strftime('%Y-%m-%d')
    start_date = (datetime.now() - timedelta(days=30)).strftime('%Y-%m-%d')

    df = extractor.extract_all(start_date=start_date, end_date=end_date)

    if not df.empty:
        print("\n✅ PRUEBA EXITOSA")
        print(f"\n📊 Muestra de datos (últimos 5 registros):")
        print(df.tail(5).to_string())
        print(f"\n📈 Shape: {df.shape}")
    else:
        print("\n⚠️ No se encontraron datos")


if __name__ == "__main__":
    main()
