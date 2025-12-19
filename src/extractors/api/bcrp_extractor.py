"""
Extractor de datos del Banco Central de Reserva del Perú (BCRP)
API oficial: https://estadisticas.bcrp.gob.pe/estadisticas/series/ayuda/api

VENTAJAS:
- 100% GRATIS
- SIN límites de requests
- Datos oficiales de Perú
- Más de 15,000 series disponibles
"""
import requests
import pandas as pd
from datetime import datetime
from src.utils.logger import get_logger

class BCRPExtractor:
    """
    Extractor del Banco Central de Reserva del Perú

    Descarga series macroeconómicas relevantes para trading:
    - Tipo de cambio USD/PEN
    - Tasa de referencia
    - PBI mensual
    - Inflación (IPC)
    - Reservas internacionales
    """

    # Mapeo de meses en español
    MESES_ES = {
        'Ene': 'Jan', 'Feb': 'Feb', 'Mar': 'Mar', 'Abr': 'Apr',
        'May': 'May', 'Jun': 'Jun', 'Jul': 'Jul', 'Ago': 'Aug',
        'Sep': 'Sep', 'Oct': 'Oct', 'Nov': 'Nov', 'Dic': 'Dec'
    }

    # Códigos de series del BCRP (SOLO las que funcionan)
    # Encuentra más en: https://estadisticas.bcrp.gob.pe/estadisticas/series/
    SERIES = {
        'tipo_cambio': 'PD04637PD',           # Tipo de Cambio USD/PEN (diario) ✅
        'tasa_referencia': 'PN01207PM',       # Tasa de Referencia BCRP (mensual) ✅
        'pbi_mensual': 'PN01773AM',           # PBI Mensual (variación %) ✅
        # Series que NO funcionan (comentadas):
        # 'inflacion': 'PN01270PM',           # DESCONTINUADA
        # 'reservas_internacionales': 'PN01318PM',  # Error JSON
        # 'indice_general_bvl': 'PN38418PM',  # 403 Forbidden
        # 'credito_total': 'PN01288AM',       # 403 Forbidden
        # 'depositos_total': 'PN01296AM'      # 403 Forbidden
    }

    def __init__(self):
        self.base_url = "https://estadisticas.bcrp.gob.pe/estadisticas/series/api"
        self.logger = get_logger("BCRP")
        self.name = "BCRP_Extractor"

    def extract(self, fecha_inicio='2020-01-01', fecha_fin=None, series=None) -> pd.DataFrame:
        """
        Extrae series del BCRP

        Parámetros:
        -----------
        fecha_inicio : str
            Fecha inicial 'YYYY-MM-DD'
        fecha_fin : str, optional
            Fecha final (por defecto hoy)
        series : list, optional
            Lista de nombres de series a extraer (por defecto todas)

        Retorna:
        --------
        pd.DataFrame con todas las series
        """
        if fecha_fin is None:
            fecha_fin = datetime.now().strftime('%Y-%m-%d')

        if series is None:
            series = list(self.SERIES.keys())

        self.logger.info(f"🚀 Descargando {len(series)} series del BCRP ({fecha_inicio} a {fecha_fin})")

        df_master = None

        for nombre_serie in series:
            if nombre_serie not in self.SERIES:
                self.logger.warning(f"⚠️ Serie '{nombre_serie}' no reconocida")
                continue

            codigo_serie = self.SERIES[nombre_serie]

            self.logger.info(f"📊 Descargando: {nombre_serie} ({codigo_serie})")

            df = self._obtener_serie(codigo_serie, fecha_inicio, fecha_fin)

            if not df.empty:
                df = df.rename(columns={'valor': nombre_serie})

                if df_master is None:
                    df_master = df
                else:
                    df_master = pd.merge(df_master, df, on='fecha', how='outer')

                self.logger.info(f"   ✅ {len(df)} registros")
            else:
                self.logger.warning(f"   ⚠️ No se obtuvieron datos")

        if df_master is not None:
            df_master = df_master.sort_values('fecha').reset_index(drop=True)
            self.logger.info(f"✅ Total: {len(df_master)} registros con {len(df_master.columns)-1} series")

        return df_master if df_master is not None else pd.DataFrame()

    def _obtener_serie(self, codigo_serie: str, fecha_inicio: str, fecha_fin: str) -> pd.DataFrame:
        """
        Obtiene una serie específica del BCRP

        Parámetros:
        -----------
        codigo_serie : str
            Código de la serie (ej: 'PD04637PD')
        fecha_inicio : str
            'YYYY-MM-DD'
        fecha_fin : str
            'YYYY-MM-DD'
        """
        try:
            # Convertir fechas a formato BCRP (YYYYMMDD)
            inicio = fecha_inicio.replace('-', '')
            fin = fecha_fin.replace('-', '')

            # Construir URL
            url = f"{self.base_url}/{codigo_serie}/json/{inicio}/{fin}"

            # Request
            response = requests.get(url, timeout=30)
            response.raise_for_status()

            # Parsear JSON
            data = response.json()

            if 'periods' not in data:
                self.logger.error(f"Respuesta inesperada del BCRP: {data}")
                return pd.DataFrame()

            periods = data['periods']

            # Convertir a DataFrame
            registros = []
            for period in periods:
                if period['values']:  # Verificar que haya valores
                    registros.append({
                        'fecha': self._parse_fecha(period['name']),
                        'valor': float(period['values'][0])
                    })

            df = pd.DataFrame(registros)

            # Filtrar fechas inválidas
            df = df[df['fecha'].notna()]

            return df

        except requests.exceptions.RequestException as e:
            self.logger.error(f"Error HTTP obteniendo {codigo_serie}: {e}")
            return pd.DataFrame()
        except Exception as e:
            self.logger.error(f"Error procesando {codigo_serie}: {e}")
            return pd.DataFrame()

    def _parse_fecha(self, fecha_str: str) -> pd.Timestamp:
        """
        Convierte formato de fecha del BCRP a datetime

        Formatos reales del API:
        - '02.Dic.24' (diario: día.mes.año)
        - 'Ene.2024' (mensual: mes.año)
        """
        try:
            # Traducir meses de español a inglés
            fecha_traducida = fecha_str
            for mes_es, mes_en in self.MESES_ES.items():
                if mes_es in fecha_str:
                    fecha_traducida = fecha_str.replace(mes_es, mes_en)
                    break

            partes = fecha_traducida.split('.')

            # Formato diario: '02.Dec.24'
            if len(partes) == 3:
                dia, mes, anio = partes
                # Convertir año de 2 dígitos a 4
                if len(anio) == 2:
                    anio = '20' + anio
                return pd.to_datetime(f"{dia}-{mes}-{anio}", format='%d-%b-%Y')

            # Formato mensual: 'Jan.2024'
            elif len(partes) == 2:
                mes, anio = partes
                return pd.to_datetime(f"01-{mes}-{anio}", format='%d-%b-%Y')

            # Formato sin puntos: 'Jan24'
            elif len(fecha_traducida) <= 6:
                return pd.to_datetime(fecha_traducida, format='%b%y')

            # Fallback
            else:
                return pd.to_datetime(fecha_traducida)

        except Exception as e:
            return pd.NaT

    def validate(self, df: pd.DataFrame) -> bool:
        """
        Valida que los datos del BCRP sean correctos
        """
        if df.empty:
            self.logger.error("DataFrame vacío")
            return False

        # Debe tener fecha
        if 'fecha' not in df.columns:
            self.logger.error("Falta columna 'fecha'")
            return False

        # Al menos 2 columnas (fecha + 1 serie)
        if len(df.columns) < 2:
            self.logger.error("Debe haber al menos una serie de datos")
            return False

        # Al menos 30 registros
        if len(df) < 30:
            self.logger.warning(f"Solo {len(df)} registros (esperado >30)")
            return False

        # Verificar tipo de cambio (serie más importante)
        if 'tipo_cambio' in df.columns:
            # Rango razonable para USD/PEN: 2.5 a 5.0
            min_tc = df['tipo_cambio'].min()
            max_tc = df['tipo_cambio'].max()

            if min_tc < 2.0 or max_tc > 6.0:
                self.logger.warning(f"Tipo de cambio fuera de rango razonable: {min_tc} - {max_tc}")

        return True

    def save(self, df: pd.DataFrame, filename: str = None):
        """
        Guarda los datos a CSV
        """
        if filename is None:
            filename = f"data/raw/bcrp_data_{datetime.now().strftime('%Y%m%d')}.csv"

        df.to_csv(filename, index=False)
        self.logger.info(f"💾 Datos guardados en: {filename}")

        return filename


def main():
    """
    Función de prueba
    """
    # Crear extractor
    extractor = BCRPExtractor()

    # Extraer datos desde 12 de diciembre 2019
    df = extractor.extract(fecha_inicio='2019-12-12')

    # Validar
    if extractor.validate(df):
        print("\n✅ VALIDACIÓN EXITOSA")
        print(f"\n📊 Resumen de datos BCRP:")
        print(f"   - Fechas: {df['fecha'].min()} a {df['fecha'].max()}")
        print(f"   - Registros: {len(df)}")
        print(f"   - Series: {len(df.columns) - 1}")
        print(f"   - Columnas: {df.columns.tolist()}")

        print(f"\n📈 Primeros registros:")
        print(df.head(10))

        print(f"\n📈 Últimos registros:")
        print(df.tail(10))

        # Estadísticas de tipo de cambio
        if 'tipo_cambio' in df.columns:
            print(f"\n📊 Estadísticas Tipo de Cambio USD/PEN:")
            print(df['tipo_cambio'].describe())

        # Guardar
        extractor.save(df)
    else:
        print("\n❌ VALIDACIÓN FALLÓ")


if __name__ == "__main__":
    main()
