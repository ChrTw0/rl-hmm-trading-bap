"""
FRED API Extractor - Commodities y Riesgo País
Federal Reserve Economic Data (FRED) - St. Louis Fed

API Docs: https://fred.stlouisfed.org/docs/api/
API Key: https://fredaccount.stlouisfed.org/apikeys (GRATIS, sin límites)

Series utilizadas:
- PCOPPUSDM: Precio global del cobre (USD por tonelada métrica, mensual)
- DISCONTINUED: Riesgo país Perú (EMBI spread ya no está en FRED directamente)
  Alternativa: Usaremos tasa de bonos soberanos de Perú si está disponible

Justificación:
- Cobre: Perú es 2do productor mundial, BCP financia mineras
- Riesgo País: Mide percepción de riesgo político/económico de Perú
"""

import requests
import pandas as pd
from datetime import datetime
from pathlib import Path
import sys
import os
from typing import Dict, List

# Agregar el directorio raíz al path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from src.utils.logger import get_logger


class FREDExtractor:
    """
    Extractor de datos de FRED (Federal Reserve Economic Data)

    Series:
    - PCOPPUSDM: Precio del cobre (mensual)
    - Alternativas para riesgo país (por explorar)
    """

    BASE_URL = "https://api.stlouisfed.org/fred/series/observations"

    # Series a extraer
    SERIES = {
        # Commodities (impacto directo en economía peruana)
        'PCOPPUSDM': {
            'name': 'Precio Global del Cobre',
            'unit': 'USD por tonelada métrica',
            'frequency': 'Mensual',
            'column': 'precio_cobre_usd_ton',
            'justificacion': 'Perú es 2do productor mundial de cobre (30% de exportaciones). BCP financia grandes proyectos mineros.'
        },
        'PZINCUSDM': {
            'name': 'Precio Global del Zinc',
            'unit': 'USD por tonelada métrica',
            'frequency': 'Mensual',
            'column': 'precio_zinc_usd_ton',
            'justificacion': 'Perú es 2do productor mundial de zinc. Complementa el ciclo de commodities mineros.'
        },
        'GOLDAMGBD228NLBM': {
            'name': 'Precio del Oro (London Bullion Market)',
            'unit': 'USD por onza troy',
            'frequency': 'Diaria',
            'column': 'precio_oro_usd_oz',
            'justificacion': 'Perú es 6to productor mundial de oro. Safe haven en crisis + exportación.'
        },
        'DCOILWTICO': {
            'name': 'Precio del Petróleo WTI',
            'unit': 'USD por barril',
            'frequency': 'Diaria',
            'column': 'precio_petroleo_wti_usd',
            'justificacion': 'Impacta inflación y costos de transporte. Perú importa petróleo.'
        },

        # Tasas de interés (impacto en NIM y costo de fondeo)
        'DFF': {
            'name': 'Fed Funds Rate (Tasa de Fondos Federales)',
            'unit': 'Porcentaje anual',
            'frequency': 'Diaria',
            'column': 'fed_funds_rate',
            'justificacion': 'Tasa de referencia global. Afecta costo de fondeo internacional de BCP.'
        },
        'DGS10': {
            'name': 'US Treasury 10Y (Bono del Tesoro 10 años)',
            'unit': 'Porcentaje anual',
            'frequency': 'Diaria',
            'column': 'us_treasury_10y',
            'justificacion': 'Benchmark global para pricing de crédito corporativo. Risk-free rate.'
        }
    }

    def __init__(self, api_key: str = None):
        """
        Inicializa el extractor de FRED

        Parámetros:
        -----------
        api_key : str, optional
            FRED API key (si None, lee de variable de entorno FRED_API_KEY)
        """
        self.logger = get_logger("FREDExtractor")

        # Obtener API key
        if api_key is None:
            api_key = os.getenv('FRED_API_KEY')

        if not api_key or api_key == 'tu-fred-api-key-aqui':
            raise ValueError(
                "No se encontró FRED_API_KEY. "
                "Obtener gratis en: https://fredaccount.stlouisfed.org/apikeys"
            )

        self.api_key = api_key
        self.logger.info("🔑 FRED API Key cargada")
        self.name = "FRED_Extractor"

    def get_series(self, series_id: str, start_date: str, end_date: str) -> pd.DataFrame:
        """
        Obtiene una serie de FRED

        Parámetros:
        -----------
        series_id : str
            ID de la serie en FRED (ej: 'PCOPPUSDM')
        start_date : str
            Fecha inicio en formato 'YYYY-MM-DD'
        end_date : str
            Fecha fin en formato 'YYYY-MM-DD'

        Retorna:
        --------
        pd.DataFrame con columnas ['date', 'value']
        """
        params = {
            'series_id': series_id,
            'api_key': self.api_key,
            'file_type': 'json',
            'observation_start': start_date,
            'observation_end': end_date
        }

        try:
            self.logger.info(f"📡 Consultando FRED: {series_id}")
            response = requests.get(self.BASE_URL, params=params, timeout=15)
            response.raise_for_status()

            data = response.json()

            # Extraer observaciones
            observations = data.get('observations', [])

            if not observations:
                self.logger.warning(f"⚠️ {series_id}: Sin datos")
                return pd.DataFrame()

            # Convertir a DataFrame
            df = pd.DataFrame(observations)

            # Limpiar: convertir '.' a NaN y luego a float
            df['value'] = pd.to_numeric(df['value'], errors='coerce')

            # Filtrar valores válidos
            df_clean = df[['date', 'value']].dropna()

            self.logger.info(f"✅ {series_id}: {len(df_clean)} observaciones ({df_clean['date'].min()} a {df_clean['date'].max()})")

            return df_clean

        except requests.exceptions.RequestException as e:
            self.logger.error(f"❌ Error HTTP en {series_id}: {e}")
            return pd.DataFrame()
        except Exception as e:
            self.logger.error(f"❌ Error procesando {series_id}: {e}")
            return pd.DataFrame()

    def extract_all(self, start_date: str = '2019-12-12', end_date: str = None,
                    output_file: str = None) -> pd.DataFrame:
        """
        Extrae todas las series configuradas

        Parámetros:
        -----------
        start_date : str
            Fecha inicio (default: 2019-12-12, inicio del proyecto BAP)
        end_date : str
            Fecha fin (default: hoy)
        output_file : str
            Archivo CSV de salida (default: data/raw/fred_data_YYYYMMDD.csv)

        Retorna:
        --------
        pd.DataFrame con todas las series unificadas por fecha
        """
        self.logger.info("=" * 80)
        self.logger.info("🚀 FRED API EXTRACTOR - Commodities & Risk")
        self.logger.info("=" * 80)
        self.logger.info(f"Fuente: Federal Reserve Economic Data (St. Louis Fed)")
        self.logger.info(f"Período: {start_date} a {end_date or 'hoy'}")
        self.logger.info("")

        if end_date is None:
            end_date = datetime.now().strftime('%Y-%m-%d')

        # Crear DataFrame con rango de fechas completo (diario)
        date_range = pd.date_range(start=start_date, end=end_date, freq='D')
        df_master = pd.DataFrame({'fecha': date_range})
        df_master['fecha'] = df_master['fecha'].dt.strftime('%Y-%m-%d')

        # Extraer cada serie
        series_count = 0
        for series_id, metadata in self.SERIES.items():
            self.logger.info(f"📊 Serie: {metadata['name']}")
            self.logger.info(f"   ID: {series_id}")
            self.logger.info(f"   Frecuencia: {metadata['frequency']}")

            df_series = self.get_series(series_id, start_date, end_date)

            if df_series.empty:
                self.logger.warning(f"⚠️ {series_id}: No se pudo obtener datos")
                continue

            # Renombrar columna 'value' al nombre específico
            df_series = df_series.rename(columns={
                'date': 'fecha',
                'value': metadata['column']
            })

            # Merge con master (left join para mantener todas las fechas)
            df_master = df_master.merge(df_series, on='fecha', how='left')

            series_count += 1
            self.logger.info(f"✅ {metadata['column']}: Añadida al dataset")
            self.logger.info("")

        # Resumen
        total_rows = len(df_master)
        self.logger.info("=" * 80)
        self.logger.info("📊 RESUMEN DE EXTRACCIÓN")
        self.logger.info("=" * 80)
        self.logger.info(f"Series extraídas: {series_count}/{len(self.SERIES)}")
        self.logger.info(f"Rango de fechas: {df_master['fecha'].min()} a {df_master['fecha'].max()}")
        self.logger.info(f"Total de registros: {total_rows}")
        self.logger.info("")

        # Información por columna
        self.logger.info("📋 Columnas generadas:")
        for col in df_master.columns:
            if col == 'fecha':
                continue
            non_null = df_master[col].notna().sum()
            pct = (non_null / total_rows) * 100
            self.logger.info(f"   • {col}: {non_null} valores ({pct:.1f}% completo)")

        self.logger.info("")

        # Guardar CSV
        if output_file is None:
            output_dir = Path('data/raw')
            output_dir.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime('%Y%m%d')
            output_file = output_dir / f'fred_data_{timestamp}.csv'

        df_master.to_csv(output_file, index=False, encoding='utf-8')
        self.logger.info(f"💾 Guardado: {output_file}")
        self.logger.info(f"✅ EXTRACCIÓN COMPLETADA")

        return df_master

    def search_series(self, search_term: str, limit: int = 10):
        """
        Busca series en FRED por término
        Útil para encontrar series de riesgo país u otros indicadores

        Parámetros:
        -----------
        search_term : str
            Término de búsqueda (ej: 'Peru', 'copper', 'EMBI')
        limit : int
            Número máximo de resultados
        """
        url = "https://api.stlouisfed.org/fred/series/search"
        params = {
            'search_text': search_term,
            'api_key': self.api_key,
            'file_type': 'json',
            'limit': limit
        }

        try:
            response = requests.get(url, params=params, timeout=15)
            response.raise_for_status()

            data = response.json()
            series_list = data.get('seriess', [])

            print(f"\n🔍 Búsqueda: '{search_term}' - {len(series_list)} resultados\n")
            print("=" * 100)

            for i, series in enumerate(series_list, 1):
                print(f"{i}. ID: {series['id']}")
                print(f"   Título: {series['title']}")
                print(f"   Frecuencia: {series.get('frequency_short', 'N/A')}")
                print(f"   Unidades: {series.get('units_short', 'N/A')}")
                print(f"   Rango: {series.get('observation_start', 'N/A')} a {series.get('observation_end', 'N/A')}")
                print("-" * 100)

        except Exception as e:
            print(f"❌ Error en búsqueda: {e}")


def main():
    """
    Función principal de prueba
    """
    print("\n" + "=" * 80)
    print("🚀 FRED API EXTRACTOR - TEST")
    print("=" * 80)
    print("")

    # Crear extractor
    try:
        extractor = FREDExtractor()
    except ValueError as e:
        print(f"❌ Error: {e}")
        print("\n💡 Pasos para obtener API Key:")
        print("1. Ir a: https://fredaccount.stlouisfed.org/apikeys")
        print("2. Crear cuenta (gratis)")
        print("3. Generar API key")
        print("4. Añadir a .env: FRED_API_KEY=tu_key_aqui")
        return

    print("✅ API Key válida\n")

    # Opción 1: Buscar series de Perú para encontrar riesgo país
    print("🔍 Buscando series de Perú en FRED...")
    extractor.search_series("Peru", limit=15)

    print("\n" + "=" * 80)
    respuesta = input("\n¿Extraer datos de cobre? (s/n): ")

    if respuesta.lower() == 's':
        # Extraer datos
        df = extractor.extract_all(
            start_date='2019-12-12',
            end_date='2025-12-16'
        )

        print("\n📊 Muestra de datos:")
        print(df.head(10))
        print(f"\n📈 Shape: {df.shape}")
        print(f"📋 Columnas: {df.columns.tolist()}")
    else:
        print("\n❌ Extracción cancelada")


if __name__ == "__main__":
    main()
