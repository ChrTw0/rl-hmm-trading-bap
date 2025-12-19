"""
Extractor de precios bursátiles usando yfinance
Descarga precios de BAP (Credicorp) y activos relacionados
"""
import yfinance as yf
import pandas as pd
from datetime import datetime
from src.utils.logger import get_logger

# Fix para Yahoo Finance blocking (2025)
try:
    from curl_cffi import requests as cureq
    USE_CURL_CFFI = True
except ImportError:
    USE_CURL_CFFI = False

class YFinanceExtractor:
    """
    Extractor de datos financieros con yfinance (Yahoo Finance)
    """

    # Tickers a descargar
    TICKERS = {
        'BAP': 'Credicorp Ltd (Peru Banking)',
        'BVN': 'Buenaventura (Peru Gold Mining)',
        '^VIX': 'CBOE Volatility Index',
        'HG=F': 'Copper Futures',
        '^SPBLPGPT': 'S&P/BVL Peru General Index'
    }

    def __init__(self):
        self.logger = get_logger("YFinance")
        self.name = "YFinance_Extractor"
        self.last_extraction = None

    def extract(self, start_date='2020-01-01', end_date=None) -> pd.DataFrame:
        """
        Extrae precios históricos de múltiples tickers

        Parámetros:
        -----------
        start_date : str
            Fecha inicial en formato 'YYYY-MM-DD'
        end_date : str, optional
            Fecha final (por defecto hoy)

        Retorna:
        --------
        pd.DataFrame con columnas: fecha, precio_BAP, precio_BVN, precio_VIX, etc.
        """
        if end_date is None:
            end_date = datetime.now().strftime('%Y-%m-%d')

        self.logger.info(f"🚀 Descargando datos de {len(self.TICKERS)} activos ({start_date} a {end_date})")

        all_data = {}

        # Descargar cada ticker
        for ticker, descripcion in self.TICKERS.items():
            self.logger.info(f"📊 Descargando {ticker}: {descripcion}")

            try:
                df = self._download_ticker(ticker, start_date, end_date)

                if df is not None and not df.empty:
                    all_data[ticker] = df
                    self.logger.info(f"   ✅ {len(df)} registros obtenidos")
                else:
                    self.logger.warning(f"   ⚠️ No se obtuvieron datos para {ticker}")

            except Exception as e:
                self.logger.error(f"   ❌ Error con {ticker}: {e}")

        if not all_data:
            self.logger.error("No se pudo descargar ningún ticker")
            return pd.DataFrame()

        # Combinar todos en un DataFrame
        df_master = self._combine_tickers(all_data)

        # Calcular features adicionales
        df_master = self._add_features(df_master)

        self.last_extraction = datetime.now()
        self.logger.info(f"✅ Extracción completa: {len(df_master)} días de datos")

        return df_master

    def _download_ticker(self, ticker: str, start: str, end: str) -> pd.DataFrame:
        """
        Descarga un ticker individual con curl_cffi para evitar bloqueos
        """
        try:
            # Usar curl_cffi session para evitar bloqueos de Yahoo Finance
            if USE_CURL_CFFI:
                session = cureq.Session(impersonate="chrome")
                ticker_obj = yf.Ticker(ticker, session=session)
                data = ticker_obj.history(start=start, end=end, auto_adjust=True)
            else:
                # Fallback: método tradicional
                data = yf.download(
                    ticker,
                    start=start,
                    end=end,
                    progress=False,
                    auto_adjust=True
                )

            if data.empty:
                return None

            # Resetear index para tener 'Date' como columna
            df = data.reset_index()

            # Renombrar columnas a minúsculas
            df.columns = [col.lower() for col in df.columns]

            # Asegurar que 'date' sea datetime
            if 'date' in df.columns:
                df = df.rename(columns={'date': 'fecha'})

            return df

        except Exception as e:
            self.logger.error(f"Error descargando {ticker}: {e}")
            return None

    def _combine_tickers(self, data_dict: dict) -> pd.DataFrame:
        """
        Combina múltiples tickers en un DataFrame wide
        """
        df_master = None

        for ticker, df in data_dict.items():
            # Limpiar nombre del ticker para usar como columna
            ticker_clean = ticker.replace('^', '').replace('=', '_')

            # Seleccionar columna de precio de cierre
            if 'close' in df.columns:
                df_temp = df[['fecha', 'close']].copy()
                df_temp = df_temp.rename(columns={'close': f'precio_{ticker_clean}'})

                # Agregar volumen si existe (solo para acciones)
                if 'volume' in df.columns and ticker in ['BAP', 'BVN']:
                    df_temp[f'volumen_{ticker_clean}'] = df['volume']

                if df_master is None:
                    df_master = df_temp
                else:
                    df_master = pd.merge(df_master, df_temp, on='fecha', how='outer')

        return df_master.sort_values('fecha').reset_index(drop=True)

    def _add_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Agrega features derivados (retornos, volatilidad)
        """
        # Retornos diarios para cada activo
        price_cols = [col for col in df.columns if col.startswith('precio_')]

        for col in price_cols:
            ticker_name = col.replace('precio_', '')

            # Retorno diario
            df[f'retorno_{ticker_name}'] = df[col].pct_change()

            # Volatilidad móvil 7 días
            df[f'volatilidad_7d_{ticker_name}'] = df[f'retorno_{ticker_name}'].rolling(7).std()

            # Volatilidad móvil 30 días
            df[f'volatilidad_30d_{ticker_name}'] = df[f'retorno_{ticker_name}'].rolling(30).std()

        return df

    def validate(self, df: pd.DataFrame) -> bool:
        """
        Valida que los datos descargados sean correctos
        """
        if df.empty:
            self.logger.error("DataFrame vacío")
            return False

        # Debe tener la columna principal: precio de BAP
        if 'precio_BAP' not in df.columns:
            self.logger.error("Falta columna crítica: precio_BAP")
            return False

        # Debe tener al menos 252 días (1 año de trading aprox)
        if len(df) < 252:
            self.logger.warning(f"Solo {len(df)} días de datos (esperado >252)")
            return False

        # Verificar NaNs
        nan_count = df['precio_BAP'].isna().sum()
        if nan_count > 0:
            self.logger.warning(f"Hay {nan_count} NaN en precio_BAP")

        return True

    def save(self, df: pd.DataFrame, filename: str = None):
        """
        Guarda los datos a CSV
        """
        if filename is None:
            filename = f"data/raw/yfinance_data_{datetime.now().strftime('%Y%m%d')}.csv"

        df.to_csv(filename, index=False)
        self.logger.info(f"💾 Datos guardados en: {filename}")

        return filename


def main():
    """
    Función de prueba
    """
    # Crear extractor
    extractor = YFinanceExtractor()

    # Extraer datos
    df = extractor.extract(start_date='2020-01-01')

    # Validar
    if extractor.validate(df):
        print("\n✅ VALIDACIÓN EXITOSA")
        print(f"\n📊 Resumen de datos:")
        print(f"   - Fechas: {df['fecha'].min()} a {df['fecha'].max()}")
        print(f"   - Registros: {len(df)}")
        print(f"   - Columnas: {len(df.columns)}")

        print(f"\n📈 Primeros registros:")
        print(df.head())

        print(f"\n📈 Últimos registros:")
        print(df.tail())

        print(f"\n📊 Estadísticas de BAP:")
        print(df['precio_BAP'].describe())

        # Guardar
        extractor.save(df)
    else:
        print("\n❌ VALIDACIÓN FALLÓ")


if __name__ == "__main__":
    main()
