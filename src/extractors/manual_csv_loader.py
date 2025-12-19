"""
Cargador de CSVs descargados manualmente
Para datos de Yahoo Finance, Investing.com, TradingView, etc.
"""
import pandas as pd
from pathlib import Path
from src.utils.logger import get_logger

class ManualCSVLoader:
    """
    Carga y normaliza CSVs descargados manualmente
    """

    def __init__(self, data_dir='data/raw/manual'):
        self.data_dir = Path(data_dir)
        self.logger = get_logger("CSV_Loader")
        self.name = "Manual_CSV_Loader"

    def load_yahoo_finance(self, filename: str) -> pd.DataFrame:
        """
        Carga CSV de Yahoo Finance

        Formato esperado:
        Date,Open,High,Low,Close,Adj Close,Volume
        """
        filepath = self.data_dir / filename

        if not filepath.exists():
            self.logger.error(f"Archivo no encontrado: {filepath}")
            return pd.DataFrame()

        try:
            df = pd.read_csv(filepath)

            # Normalizar nombres de columnas
            df.columns = df.columns.str.lower().str.replace(' ', '_')

            # Renombrar 'date' a 'fecha'
            if 'date' in df.columns:
                df = df.rename(columns={'date': 'fecha'})

            # Convertir fecha
            df['fecha'] = pd.to_datetime(df['fecha'])

            # Ordenar por fecha
            df = df.sort_values('fecha').reset_index(drop=True)

            self.logger.info(f"✅ Cargado {filename}: {len(df)} registros desde {df['fecha'].min()} hasta {df['fecha'].max()}")

            return df

        except Exception as e:
            self.logger.error(f"Error cargando {filename}: {e}")
            return pd.DataFrame()

    def load_investing_com(self, filename: str) -> pd.DataFrame:
        """
        Carga CSV de Investing.com

        Formato esperado:
        Date,Price,Open,High,Low,Vol.,Change %
        """
        filepath = self.data_dir / filename

        if not filepath.exists():
            self.logger.error(f"Archivo no encontrado: {filepath}")
            return pd.DataFrame()

        try:
            df = pd.read_csv(filepath)

            # Investing.com usa formato DD/MM/YYYY
            df['Date'] = pd.to_datetime(df['Date'], format='%m/%d/%Y', errors='coerce')

            # Normalizar columnas
            df = df.rename(columns={
                'Date': 'fecha',
                'Price': 'close',
                'Open': 'open',
                'High': 'high',
                'Low': 'low',
                'Vol.': 'volume',
                'Change %': 'change_pct'
            })

            # Limpiar columnas numéricas (Investing.com usa K, M para miles/millones)
            if 'volume' in df.columns:
                df['volume'] = df['volume'].replace('-', '0')
                df['volume'] = df['volume'].astype(str).str.replace('K', '000').str.replace('M', '000000')
                df['volume'] = pd.to_numeric(df['volume'], errors='coerce')

            # Ordenar por fecha
            df = df.sort_values('fecha').reset_index(drop=True)

            self.logger.info(f"✅ Cargado {filename}: {len(df)} registros")

            return df

        except Exception as e:
            self.logger.error(f"Error cargando {filename}: {e}")
            return pd.DataFrame()

    def load_tradingview(self, filename: str) -> pd.DataFrame:
        """
        Carga CSV de TradingView

        Formato esperado (intraday):
        time,open,high,low,close,Volume
        """
        filepath = self.data_dir / filename

        if not filepath.exists():
            self.logger.error(f"Archivo no encontrado: {filepath}")
            return pd.DataFrame()

        try:
            df = pd.read_csv(filepath)

            # TradingView usa 'time' como columna de fecha/hora
            if 'time' in df.columns:
                df['fecha'] = pd.to_datetime(df['time'])
                df = df.drop(columns=['time'])

            # Normalizar columnas
            df.columns = df.columns.str.lower()

            # Ordenar
            df = df.sort_values('fecha').reset_index(drop=True)

            self.logger.info(f"✅ Cargado {filename}: {len(df)} registros (intraday)")

            return df

        except Exception as e:
            self.logger.error(f"Error cargando {filename}: {e}")
            return pd.DataFrame()

    def auto_detect_and_load(self, filename: str) -> pd.DataFrame:
        """
        Intenta detectar automáticamente el formato y cargar
        """
        filepath = self.data_dir / filename

        if not filepath.exists():
            self.logger.error(f"Archivo no encontrado: {filepath}")
            return pd.DataFrame()

        # Leer primera línea para detectar formato
        try:
            first_line = pd.read_csv(filepath, nrows=1)
            columns = first_line.columns.tolist()

            # Detectar por columnas
            if 'Adj Close' in columns or 'Adj close' in columns:
                self.logger.info(f"Detectado formato Yahoo Finance")
                return self.load_yahoo_finance(filename)

            elif 'Price' in columns and 'Change %' in columns:
                self.logger.info(f"Detectado formato Investing.com")
                return self.load_investing_com(filename)

            elif 'time' in columns:
                self.logger.info(f"Detectado formato TradingView")
                return self.load_tradingview(filename)

            else:
                self.logger.warning(f"Formato no reconocido, intentando carga genérica")
                return self.load_yahoo_finance(filename)  # Intentar como Yahoo por defecto

        except Exception as e:
            self.logger.error(f"Error auto-detectando formato: {e}")
            return pd.DataFrame()

    def load_multiple(self, file_mapping: dict) -> dict:
        """
        Carga múltiples archivos CSV

        Parámetros:
        -----------
        file_mapping : dict
            Diccionario {nombre_ticker: filename}
            Ejemplo: {'BAP': 'BAP_daily.csv', 'BVN': 'BVN_daily.csv'}

        Retorna:
        --------
        dict con {ticker: DataFrame}
        """
        all_data = {}

        for ticker, filename in file_mapping.items():
            self.logger.info(f"📂 Cargando {ticker} desde {filename}")
            df = self.auto_detect_and_load(filename)

            if not df.empty:
                all_data[ticker] = df
            else:
                self.logger.warning(f"⚠️ No se pudo cargar {filename}")

        return all_data

    def combine_tickers(self, data_dict: dict) -> pd.DataFrame:
        """
        Combina múltiples tickers en un DataFrame wide
        MANTIENE TODAS LAS COLUMNAS (open, high, low, close, volume, etc.)
        """
        df_master = None

        for ticker, df in data_dict.items():
            # Renombrar TODAS las columnas (excepto fecha) con prefijo del ticker
            cols_to_rename = {col: f'{ticker}_{col}' for col in df.columns if col != 'fecha'}
            df_temp = df.rename(columns=cols_to_rename)

            if df_master is None:
                df_master = df_temp
            else:
                df_master = pd.merge(df_master, df_temp, on='fecha', how='outer')

        return df_master.sort_values('fecha').reset_index(drop=True)


def main():
    """
    Función de prueba
    """
    loader = ManualCSVLoader()

    # Ejemplo: Carga tus archivos
    file_mapping = {
        'BAP': 'BAP.csv',           # Ajusta los nombres según tus archivos
        # 'BVN': 'BVN.csv',
        # 'VIX': 'VIX.csv',
    }

    # Cargar todos
    data = loader.load_multiple(file_mapping)

    # Combinar
    if data:
        df_master = loader.combine_tickers(data)

        print("\n✅ DATOS CARGADOS EXITOSAMENTE")
        print(f"\n📊 Shape: {df_master.shape}")
        print(f"\n📈 Columnas: {df_master.columns.tolist()}")
        print(f"\n📅 Fechas: {df_master['fecha'].min()} a {df_master['fecha'].max()}")
        print(f"\n🔢 Primeros registros:")
        print(df_master.head())
        print(f"\n🔢 Últimos registros:")
        print(df_master.tail())

        # Guardar
        output_file = 'data/processed/precios_diarios.csv'
        df_master.to_csv(output_file, index=False)
        print(f"\n💾 Guardado en: {output_file}")
    else:
        print("\n❌ No se pudo cargar ningún archivo")


if __name__ == "__main__":
    main()
