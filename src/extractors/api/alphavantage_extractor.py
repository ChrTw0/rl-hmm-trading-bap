"""
Extractor de Índices de Mercado usando Alpha Vantage API
Extrae: Oro, VIX, S&P 500
"""
import requests
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
import sys
import os
import time
from typing import Dict, Optional

# Agregar el directorio raíz al path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from src.utils.logger import get_logger


class AlphaVantageExtractor:
    """
    Extractor de índices de mercado usando Alpha Vantage API

    Índices:
    - Oro (XAUUSD - Gold spot price)
    - VIX (VIX - Volatility Index)
    - S&P 500 (SPX - S&P 500 Index)
    """

    BASE_URL = "https://www.alphavantage.co/query"

    # Símbolos a extraer
    SYMBOLS = {
        'XAUUSD': {
            'name': 'Oro (Gold Spot Price)',
            'column': 'precio_oro_usd_oz',
            'function': 'FX_DAILY',
            'from_symbol': 'XAU',
            'to_symbol': 'USD',
            'justificacion': 'Safe haven en crisis. Perú es 6to productor mundial de oro.'
        },
        'SPX': {
            'name': 'S&P 500 Index',
            'column': 'sp500',
            'function': 'TIME_SERIES_DAILY',
            'symbol': 'SPX',
            'justificacion': 'Apetito por riesgo global. Correlación positiva con BAP.'
        },
        'VIX': {
            'name': 'CBOE Volatility Index (VIX)',
            'column': 'vix',
            'function': 'TIME_SERIES_DAILY',
            'symbol': 'VIX',
            'justificacion': 'Mide miedo del mercado. Sell-off en emergentes cuando VIX sube.'
        }
    }

    def __init__(self, api_key: str = None, output_dir='data/raw'):
        """
        Inicializa el extractor de Alpha Vantage

        Parámetros:
        -----------
        api_key : str, optional
            Alpha Vantage API key (si None, lee de variable de entorno ALPHAVANTAGE_API_KEY)
        output_dir : str
            Directorio de salida
        """
        self.logger = get_logger("AlphaVantageExtractor")
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Obtener API key
        if api_key is None:
            api_key = os.getenv('ALPHAVANTAGE_API_KEY')

        if not api_key:
            raise ValueError(
                "No se encontró ALPHAVANTAGE_API_KEY. "
                "Obtener gratis en: https://www.alphavantage.co/support/#api-key"
            )

        self.api_key = api_key

    def get_time_series(self, symbol_key: str) -> pd.Series:
        """
        Descarga serie temporal de Alpha Vantage

        Parámetros:
        -----------
        symbol_key : str
            Clave del símbolo en SYMBOLS dict

        Retorna:
        --------
        pd.Series con precios indexados por fecha
        """
        config = self.SYMBOLS[symbol_key]

        try:
            self.logger.info(f"📡 Consultando Alpha Vantage: {symbol_key}")

            # Construir parámetros
            params = {
                'apikey': self.api_key,
                'outputsize': 'full'  # Obtener máximo histórico
            }

            # Configuración específica por tipo
            if config['function'] == 'FX_DAILY':
                params['function'] = 'FX_DAILY'
                params['from_symbol'] = config['from_symbol']
                params['to_symbol'] = config['to_symbol']
            else:
                params['function'] = config['function']
                params['symbol'] = config['symbol']

            # Hacer petición
            response = requests.get(self.BASE_URL, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()

            # Verificar errores
            if 'Error Message' in data:
                self.logger.error(f"❌ {symbol_key}: {data['Error Message']}")
                return pd.Series(dtype=float)

            if 'Note' in data:
                self.logger.warning(f"⚠️ {symbol_key}: Rate limit - {data['Note']}")
                return pd.Series(dtype=float)

            # Extraer serie temporal
            time_series_key = None
            for key in data.keys():
                if 'Time Series' in key or 'FX' in key:
                    time_series_key = key
                    break

            if not time_series_key:
                self.logger.error(f"❌ {symbol_key}: No se encontró serie temporal en respuesta")
                return pd.Series(dtype=float)

            time_series = data[time_series_key]

            # Convertir a Series
            prices = {}
            for date_str, values in time_series.items():
                # Usar 'close' o '4. close' dependiendo del formato
                close_key = '4. close' if '4. close' in values else 'close'
                if close_key not in values:
                    close_key = list(values.keys())[-1]  # Último valor disponible

                prices[pd.to_datetime(date_str)] = float(values[close_key])

            series = pd.Series(prices).sort_index()

            self.logger.info(
                f"✅ {symbol_key}: {len(series)} observaciones "
                f"({series.index.min().strftime('%Y-%m-%d')} a {series.index.max().strftime('%Y-%m-%d')})"
            )

            return series

        except requests.exceptions.RequestException as e:
            self.logger.error(f"❌ Error HTTP en {symbol_key}: {e}")
            return pd.Series(dtype=float)
        except Exception as e:
            self.logger.error(f"❌ Error procesando {symbol_key}: {e}")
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
        self.logger.info("🚀 ALPHA VANTAGE EXTRACTOR - Market Indices")
        self.logger.info("=" * 80)
        self.logger.info(f"Fuente: Alpha Vantage API")
        self.logger.info(f"Período: {start_date} a {end_date}")
        self.logger.info("")

        # Crear rango de fechas completo
        date_range = pd.date_range(start=start_date, end=end_date, freq='D')
        df = pd.DataFrame(index=date_range)
        df.index.name = 'fecha'

        # Extraer cada símbolo
        for i, (symbol_key, config) in enumerate(self.SYMBOLS.items(), 1):
            self.logger.info(f"📊 [{i}/{len(self.SYMBOLS)}] {config['name']}")

            series = self.get_time_series(symbol_key)

            if not series.empty:
                # Filtrar por rango de fechas
                series = series[(series.index >= start_date) & (series.index <= end_date)]

                # Merge con el DataFrame principal
                df[config['column']] = series
                self.logger.info(f"✅ {config['column']}: Añadida al dataset")
            else:
                self.logger.warning(f"⚠️ {config['column']}: No se pudo obtener datos")

            self.logger.info("")

            # Rate limiting: Esperar entre requests (Alpha Vantage free tier: 25 requests/day, 5/minute)
            if i < len(self.SYMBOLS):
                self.logger.info("⏳ Esperando 15s (rate limiting)...")
                time.sleep(15)

        # Reset index
        df = df.reset_index()

        # Forward-fill para días sin datos
        for col in df.columns:
            if col != 'fecha':
                df[col] = df[col].ffill()

        # Resumen
        self.logger.info("=" * 80)
        self.logger.info("📊 RESUMEN DE EXTRACCIÓN")
        self.logger.info("=" * 80)

        symbols_ok = sum(1 for col in df.columns if col != 'fecha' and not df[col].isna().all())
        self.logger.info(f"Índices extraídos: {symbols_ok}/{len(self.SYMBOLS)}")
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
    print("🚀 ALPHA VANTAGE EXTRACTOR - Prueba")
    print("=" * 80)
    print("")

    try:
        extractor = AlphaVantageExtractor()
    except ValueError as e:
        print(f"❌ Error: {e}")
        print("\n💡 Agrega ALPHAVANTAGE_API_KEY a tu .env")
        return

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
