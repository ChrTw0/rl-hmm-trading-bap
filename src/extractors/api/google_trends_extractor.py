"""
Extractor de Google Trends
Obtiene volumen de búsquedas relacionadas con economía de Perú y BAP/Credicorp

VENTAJAS:
- 100% GRATIS
- Sin API key necesaria
- Datos de comportamiento de búsqueda (behavioral data)
- Indicador adelantado de sentiment
"""
from pytrends.request import TrendReq
import pandas as pd
from datetime import datetime
import time
from src.utils.logger import get_logger

class GoogleTrendsExtractor:
    """
    Extractor de Google Trends para behavioral data

    Keywords relevantes para trading de BAP:
    - Búsquedas económicas generales (dolar, crisis)
    - Búsquedas específicas de Credicorp/BVL
    - Indicadores de interés público en economía
    """

    # Keywords a monitorear (máx 5 por request)
    KEYWORDS_ECONOMIA = [
        'precio dolar peru',
        'credicorp',
        'bolsa valores lima',
        'crisis economica peru',
        'tipo de cambio'
    ]

    KEYWORDS_FINANZAS = [
        'banco central peru',
        'bcrp tasa',
        'invertir en peru',
        'acciones peru',
        'ahorro peru'
    ]

    def __init__(self):
        # Configurar pytrends para Perú (versión simplificada sin parámetros problemáticos)
        try:
            self.pytrends = TrendReq(hl='es-PE', tz=360)
        except Exception as e:
            # Fallback sin parámetros
            self.pytrends = TrendReq()

        self.logger = get_logger("GoogleTrends")
        self.name = "GoogleTrends_Extractor"

    def extract(self, keywords=None, timeframe='2019-12-12 2025-12-16', geo='PE') -> pd.DataFrame:
        """
        Extrae datos de Google Trends

        Parámetros:
        -----------
        keywords : list, optional
            Lista de keywords (máx 5). Si None, usa KEYWORDS_ECONOMIA
        timeframe : str
            Formato: 'YYYY-MM-DD YYYY-MM-DD' o 'today 3-m', 'today 12-m', 'all'
        geo : str
            Código de país (PE = Perú)

        Retorna:
        --------
        pd.DataFrame con volumen de búsquedas por keyword
        """
        if keywords is None:
            keywords = self.KEYWORDS_ECONOMIA

        # Google Trends acepta máximo 5 keywords por request
        if len(keywords) > 5:
            self.logger.warning(f"Máximo 5 keywords permitidas. Usando las primeras 5.")
            keywords = keywords[:5]

        self.logger.info(f"🚀 Descargando Google Trends para {len(keywords)} keywords")
        self.logger.info(f"   Período: {timeframe}")
        self.logger.info(f"   Geografía: {geo}")
        self.logger.info(f"   Keywords: {keywords}")

        try:
            # Build payload
            self.pytrends.build_payload(
                kw_list=keywords,
                cat=0,              # Categoría (0 = todas)
                timeframe=timeframe,
                geo=geo,
                gprop=''            # Google property ('' = web search)
            )

            # Obtener datos de interés a lo largo del tiempo
            df = self.pytrends.interest_over_time()

            if df.empty:
                self.logger.warning("⚠️ No se obtuvieron datos de Google Trends")
                return pd.DataFrame()

            # Limpiar DataFrame
            if 'isPartial' in df.columns:
                df = df.drop(columns=['isPartial'])

            # Resetear index para tener 'date' como columna
            df = df.reset_index()
            df = df.rename(columns={'date': 'fecha'})

            # Convertir fecha a datetime
            df['fecha'] = pd.to_datetime(df['fecha'])

            self.logger.info(f"✅ Descargados {len(df)} registros")
            self.logger.info(f"   Fechas: {df['fecha'].min()} a {df['fecha'].max()}")

            return df

        except Exception as e:
            self.logger.error(f"❌ Error obteniendo datos de Google Trends: {e}")
            return pd.DataFrame()

    def extract_multiple_batches(self, all_keywords, timeframe='2019-12-12 2025-12-16', geo='PE') -> pd.DataFrame:
        """
        Extrae múltiples batches de keywords (más de 5)

        Google Trends solo permite 5 keywords por request.
        Esta función hace múltiples requests para obtener más keywords.
        """
        # Dividir en batches de 5
        batches = [all_keywords[i:i+5] for i in range(0, len(all_keywords), 5)]

        self.logger.info(f"📦 Procesando {len(batches)} batches de keywords")

        all_data = []

        for i, batch in enumerate(batches, 1):
            self.logger.info(f"\n📊 Batch {i}/{len(batches)}: {batch}")

            df = self.extract(keywords=batch, timeframe=timeframe, geo=geo)

            if not df.empty:
                all_data.append(df)

            # Rate limiting: esperar entre requests
            if i < len(batches):
                wait_time = 5
                self.logger.info(f"⏳ Esperando {wait_time}s antes del siguiente batch...")
                time.sleep(wait_time)

        # Combinar todos los batches
        if not all_data:
            return pd.DataFrame()

        # Merge todos los DataFrames por fecha
        df_master = all_data[0]
        for df in all_data[1:]:
            df_master = pd.merge(df_master, df, on='fecha', how='outer')

        df_master = df_master.sort_values('fecha').reset_index(drop=True)

        self.logger.info(f"\n✅ Total combinado: {len(df_master)} registros, {len(df_master.columns)-1} keywords")

        return df_master

    def validate(self, df: pd.DataFrame) -> bool:
        """
        Valida datos de Google Trends
        """
        if df.empty:
            self.logger.error("DataFrame vacío")
            return False

        if 'fecha' not in df.columns:
            self.logger.error("Falta columna 'fecha'")
            return False

        # Debe tener al menos 1 keyword
        keyword_cols = [col for col in df.columns if col != 'fecha']
        if len(keyword_cols) == 0:
            self.logger.error("No hay columnas de keywords")
            return False

        # Al menos 30 registros
        if len(df) < 30:
            self.logger.warning(f"Solo {len(df)} registros (esperado >30)")
            return False

        # Verificar rangos (0-100)
        for col in keyword_cols:
            if df[col].min() < 0 or df[col].max() > 100:
                self.logger.warning(f"Valores fuera de rango 0-100 en '{col}'")

        return True

    def save(self, df: pd.DataFrame, filename: str = None):
        """
        Guarda los datos a CSV
        """
        if filename is None:
            filename = f"data/raw/google_trends_{datetime.now().strftime('%Y%m%d')}.csv"

        df.to_csv(filename, index=False)
        self.logger.info(f"💾 Datos guardados en: {filename}")

        return filename


def main():
    """
    Función de prueba
    """
    # Crear extractor
    extractor = GoogleTrendsExtractor()

    # OPCIÓN 1: Extraer un solo batch (5 keywords)
    print("\n" + "="*60)
    print("OPCIÓN 1: Batch único (5 keywords)")
    print("="*60)

    df1 = extractor.extract(
        keywords=extractor.KEYWORDS_ECONOMIA,
        timeframe='2019-12-12 2025-12-16'
    )

    if extractor.validate(df1):
        print("\n✅ VALIDACIÓN EXITOSA - Batch único")
        print(f"\n📊 Resumen:")
        print(f"   - Registros: {len(df1)}")
        print(f"   - Fechas: {df1['fecha'].min()} a {df1['fecha'].max()}")
        print(f"   - Keywords: {[col for col in df1.columns if col != 'fecha']}")

        print(f"\n📈 Primeros registros:")
        print(df1.head())

        print(f"\n📈 Últimos registros:")
        print(df1.tail())

        print(f"\n📊 Estadísticas:")
        print(df1.describe())

        # Guardar
        extractor.save(df1)

    # OPCIÓN 2: Extraer múltiples batches (más de 5 keywords)
    print("\n" + "="*60)
    print("OPCIÓN 2: Múltiples batches (10 keywords)")
    print("="*60)

    all_keywords = extractor.KEYWORDS_ECONOMIA + extractor.KEYWORDS_FINANZAS

    df2 = extractor.extract_multiple_batches(
        all_keywords=all_keywords,
        timeframe='2019-12-12 2025-12-16'
    )

    if extractor.validate(df2):
        print("\n✅ VALIDACIÓN EXITOSA - Múltiples batches")
        print(f"\n📊 Resumen:")
        print(f"   - Registros: {len(df2)}")
        print(f"   - Total keywords: {len(df2.columns) - 1}")

        # Guardar versión completa
        filename = f"data/raw/google_trends_completo_{datetime.now().strftime('%Y%m%d')}.csv"
        extractor.save(df2, filename)


if __name__ == "__main__":
    main()
