"""
Extractor Masivo de Gestión.pe
Descarga metadatos + snippet de noticias usando el patrón ?fecha=YYYY-MM-DD
Paralelizado por año (6 workers)
"""
import requests
from bs4 import BeautifulSoup
from datetime import datetime, timedelta
from typing import List, Dict
import pandas as pd
import time
import logging
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import sys
import os

# Agregar el directorio raíz al path para imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from src.utils.logger import get_logger


class GestionMassiveExtractor:
    """
    Extractor masivo de Gestión.pe usando búsqueda por fecha

    Estrategia:
    - Usa patrón: /economia/?fecha=YYYY-MM-DD
    - Extrae: URL, título, fecha, autor, snippet
    - Paralelo por año (6 workers)
    - Guardado incremental (checkpoints)
    """

    def __init__(self, output_dir='data/raw/gestion'):
        self.base_url = "https://gestion.pe/economia/"
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        })

        self.logger = get_logger("GestionExtractor")
        self.name = "Gestion_Massive_Extractor"

    def extract_single_day(self, date: datetime) -> List[Dict]:
        """
        Extrae noticias de un día específico

        Parámetros:
        -----------
        date : datetime
            Fecha a extraer

        Retorna:
        --------
        List[Dict] con noticias del día
        """
        fecha_str = date.strftime('%Y-%m-%d')
        url = f"{self.base_url}?fecha={fecha_str}"

        try:
            response = self.session.get(url, timeout=15)
            response.raise_for_status()

            soup = BeautifulSoup(response.content, 'html.parser')

            # Buscar noticias con el selector identificado
            stories = soup.find_all('div', class_='story-item')

            noticias = []

            for story in stories:
                # Extraer título y URL
                title_link = story.find('a', class_='story-item__title')
                if not title_link:
                    continue

                titulo = title_link.get_text(strip=True)
                url_noticia = title_link.get('href', '')

                # Construir URL completa
                if url_noticia.startswith('/'):
                    url_completa = f"https://gestion.pe{url_noticia}"
                else:
                    url_completa = url_noticia

                # Extraer fecha
                date_elem = story.find(class_='story-item__date')
                fecha_noticia = date_elem.get_text(strip=True) if date_elem else fecha_str

                # Extraer autor
                author_elem = story.find('a', class_='story-item__author')
                autor = author_elem.get_text(strip=True) if author_elem else ""

                # Extraer snippet (descripción/preview)
                # Buscar en elementos comunes de descripción
                snippet = ""
                desc_elem = story.find(class_=lambda x: x and ('desc' in x.lower() or 'summary' in x.lower() or 'excerpt' in x.lower()))
                if desc_elem:
                    snippet = desc_elem.get_text(strip=True)[:200]
                else:
                    # Fallback: obtener texto general limitado
                    text_content = story.get_text(separator=' ', strip=True)
                    # Quitar el título del texto
                    text_content = text_content.replace(titulo, '').strip()
                    snippet = text_content[:200]

                noticia = {
                    'url': url_completa,
                    'titulo': titulo,
                    'fecha': fecha_noticia,
                    'autor': autor,
                    'snippet': snippet,
                    'fuente': 'gestion.pe',
                    'anio': date.year,
                    'fecha_extraccion': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                }

                noticias.append(noticia)

            if noticias:
                self.logger.info(f"✅ {fecha_str}: {len(noticias)} noticias extraídas")
            else:
                self.logger.warning(f"⚠️ {fecha_str}: 0 noticias encontradas")

            return noticias

        except requests.exceptions.RequestException as e:
            self.logger.error(f"❌ Error HTTP en {fecha_str}: {e}")
            return []
        except Exception as e:
            self.logger.error(f"❌ Error procesando {fecha_str}: {e}")
            return []

    def extract_date_range(self, start_date: datetime, end_date: datetime, year_label: str) -> pd.DataFrame:
        """
        Extrae noticias de un rango de fechas (típicamente un año)

        Parámetros:
        -----------
        start_date : datetime
            Fecha inicial
        end_date : datetime
            Fecha final
        year_label : str
            Etiqueta del año (para el archivo CSV)

        Retorna:
        --------
        pd.DataFrame con todas las noticias del rango
        """
        self.logger.info(f"🚀 Iniciando extracción: {year_label}")
        self.logger.info(f"   Rango: {start_date.strftime('%Y-%m-%d')} a {end_date.strftime('%Y-%m-%d')}")

        all_noticias = []
        current_date = start_date
        total_days = (end_date - start_date).days + 1

        day_count = 0

        while current_date <= end_date:
            day_count += 1

            # Progreso cada 30 días
            if day_count % 30 == 0:
                progress = (day_count / total_days) * 100
                self.logger.info(f"📊 {year_label}: Progreso {progress:.1f}% ({day_count}/{total_days} días)")

            # Extraer noticias del día
            noticias_dia = self.extract_single_day(current_date)
            all_noticias.extend(noticias_dia)

            # Rate limiting: esperar entre requests
            time.sleep(0.3)  # 300ms entre requests (no más de 3 req/s)

            current_date += timedelta(days=1)

        # Convertir a DataFrame
        df = pd.DataFrame(all_noticias)

        self.logger.info(f"✅ {year_label} COMPLETADO: {len(df)} noticias totales")

        # Guardar CSV del año
        output_file = self.output_dir / f"metadata_{year_label}.csv"
        df.to_csv(output_file, index=False, encoding='utf-8')
        self.logger.info(f"💾 Guardado: {output_file}")

        return df

    def extract_all_parallel(self, start_date: datetime, end_date: datetime, max_workers: int = 6) -> Dict[str, pd.DataFrame]:
        """
        Extrae todo el rango de fechas en paralelo por año

        Parámetros:
        -----------
        start_date : datetime
            Fecha inicial (ej: 2019-12-12)
        end_date : datetime
            Fecha final (ej: 2025-12-16)
        max_workers : int
            Número de workers paralelos (default: 6, uno por año)

        Retorna:
        --------
        Dict con {año: DataFrame}
        """
        self.logger.info("=" * 80)
        self.logger.info("🚀 EXTRACCIÓN MASIVA PARALELA - GESTIÓN.PE")
        self.logger.info("=" * 80)
        self.logger.info(f"Rango total: {start_date.strftime('%Y-%m-%d')} a {end_date.strftime('%Y-%m-%d')}")
        self.logger.info(f"Workers paralelos: {max_workers}")
        self.logger.info("")

        # Dividir por años
        year_ranges = []

        # 2019 (parcial: desde 12 dic)
        year_ranges.append({
            'start': start_date,
            'end': datetime(2019, 12, 31),
            'label': '2019'
        })

        # 2020-2023 (años completos)
        for year in range(2020, 2024):
            year_ranges.append({
                'start': datetime(year, 1, 1),
                'end': datetime(year, 12, 31),
                'label': str(year)
            })

        # 2024-2025 (hasta 16 dic 2025)
        year_ranges.append({
            'start': datetime(2024, 1, 1),
            'end': end_date,
            'label': '2024_2025'
        })

        self.logger.info(f"📦 Total de rangos a procesar: {len(year_ranges)}")
        for yr in year_ranges:
            days = (yr['end'] - yr['start']).days + 1
            self.logger.info(f"   • {yr['label']}: {days} días")
        self.logger.info("")

        # Ejecutar en paralelo
        results = {}

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Lanzar todos los workers
            future_to_year = {
                executor.submit(
                    self.extract_date_range,
                    yr['start'],
                    yr['end'],
                    yr['label']
                ): yr['label']
                for yr in year_ranges
            }

            # Recoger resultados conforme se completen
            for future in as_completed(future_to_year):
                year_label = future_to_year[future]
                try:
                    df = future.result()
                    results[year_label] = df
                    self.logger.info(f"🎉 Worker {year_label} finalizado: {len(df)} noticias")
                except Exception as e:
                    self.logger.error(f"❌ Worker {year_label} falló: {e}")
                    results[year_label] = pd.DataFrame()

        # Resumen final
        total_noticias = sum(len(df) for df in results.values())

        self.logger.info("")
        self.logger.info("=" * 80)
        self.logger.info("🎉 EXTRACCIÓN MASIVA COMPLETADA")
        self.logger.info("=" * 80)
        self.logger.info(f"Total de noticias extraídas: {total_noticias}")
        self.logger.info(f"Archivos CSV generados: {len(results)}")
        self.logger.info(f"Ubicación: {self.output_dir}")
        self.logger.info("")

        for year_label, df in results.items():
            if not df.empty:
                self.logger.info(f"   • metadata_{year_label}.csv: {len(df)} noticias")

        return results


def main():
    """
    Función principal de prueba
    """
    # Fechas del proyecto
    start_date = datetime(2019, 12, 12)
    end_date = datetime(2025, 12, 16)

    # Crear extractor
    extractor = GestionMassiveExtractor()

    # Opción 1: Prueba rápida (solo 3 días)
    print("\n" + "=" * 80)
    print("MODO PRUEBA: Extrayendo 3 días para verificar que funciona")
    print("=" * 80)

    test_start = datetime(2020, 3, 15)  # Día del crash COVID
    test_end = datetime(2020, 3, 17)

    df_test = extractor.extract_date_range(test_start, test_end, "test_2020_03")

    if not df_test.empty:
        print("\n✅ PRUEBA EXITOSA")
        print(f"\n📊 Muestra de datos extraídos:")
        print(df_test.head())
        print(f"\n📈 Columnas: {df_test.columns.tolist()}")
        print(f"\n🔢 Total: {len(df_test)} noticias en 3 días")

        print("\n" + "=" * 80)
        respuesta = input("¿Proceder con extracción completa? (s/n): ")

        if respuesta.lower() == 's':
            print("\n🚀 Iniciando extracción masiva completa...")
            print("⏱️ Tiempo estimado: 20-40 minutos")
            print("💾 Los archivos se guardarán en: data/raw/gestion/")
            print("")

            # Extracción completa en paralelo
            results = extractor.extract_all_parallel(start_date, end_date, max_workers=6)

            print("\n✅ PROCESO COMPLETADO")
            print("📁 Archivos generados en: data/raw/gestion/")
        else:
            print("\n❌ Extracción masiva cancelada por el usuario")
    else:
        print("\n❌ PRUEBA FALLÓ - Revisar configuración")


if __name__ == "__main__":
    main()
