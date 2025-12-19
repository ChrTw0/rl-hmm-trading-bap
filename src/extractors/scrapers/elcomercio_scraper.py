"""
El Comercio Scraper - Noticias de economía
El Comercio suele tener URLs con formato: /economia/peru/YYYY/MM/DD/titulo/
"""
import requests
from bs4 import BeautifulSoup
from datetime import datetime, timedelta
from typing import List, Dict, Set
import pandas as pd
from pathlib import Path
import sys
import os
import time
import re

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from src.utils.logger import get_logger


class ElComercioScraper:
    """
    Scraper para El Comercio - Sección Economía

    Estrategia:
    - Intenta formato de archivo: /economia/peru/archivo/YYYY/MM/DD/
    - Si no funciona, usa búsqueda del sitio
    - Extrae metadatos de cada noticia
    - Detecta duplicados por URL
    """

    def __init__(self, output_dir='data/raw/elcomercio'):
        self.base_url = "https://elcomercio.pe"
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.logger = get_logger("ElComercioScraper")
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
        })

        self.processed_urls: Set[str] = set()

    def extract_single_day(self, date: datetime) -> List[Dict]:
        """
        Intenta extraer noticias de un día específico

        Parámetros:
        -----------
        date : datetime
            Fecha a extraer

        Retorna:
        --------
        List[Dict] con noticias del día
        """
        fecha_str = date.strftime('%Y-%m-%d')
        año = date.strftime('%Y')
        mes = date.strftime('%m')
        dia = date.strftime('%d')

        noticias = []

        # Intentar varios formatos de URL
        urls_to_try = [
            f"{self.base_url}/economia/peru/archivo/{año}/{mes}/{dia}/",
            f"{self.base_url}/economia/archivo/{año}/{mes}/{dia}/",
            f"{self.base_url}/archivo/{año}/{mes}/{dia}/economia/",
        ]

        for url in urls_to_try:
            try:
                self.logger.info(f"Probando: {url}")
                response = self.session.get(url, timeout=15)

                if response.status_code == 200:
                    self.logger.info(f"✅ URL válida: {url}")
                    soup = BeautifulSoup(response.content, 'html.parser')

                    # El Comercio puede usar diferentes selectores
                    # Intentar varios selectores comunes
                    story_selectors = [
                        ('article', None),
                        ('div', 'story-item'),
                        ('div', 'nota'),
                        ('div', 'card'),
                    ]

                    stories = []
                    for tag, class_name in story_selectors:
                        if class_name:
                            stories = soup.find_all(tag, class_=class_name)
                        else:
                            stories = soup.find_all(tag)

                        if stories:
                            self.logger.info(f"Encontrados {len(stories)} stories con {tag}.{class_name or 'all'}")
                            break

                    for story in stories:
                        # Extraer URL y título
                        link = story.find('a', href=True)
                        if not link:
                            continue

                        url_noticia = link['href']
                        if not url_noticia.startswith('http'):
                            url_noticia = f"{self.base_url}{url_noticia}"

                        # Evitar duplicados
                        if url_noticia in self.processed_urls:
                            continue

                        titulo = link.get_text(strip=True)

                        # Si el título viene vacío, buscar en h2, h3, etc.
                        if not titulo or len(titulo) < 10:
                            for tag in ['h2', 'h3', 'h4']:
                                title_elem = story.find(tag)
                                if title_elem:
                                    titulo = title_elem.get_text(strip=True)
                                    break

                        if not titulo or len(titulo) < 10:
                            continue

                        # Extraer snippet
                        snippet = ""
                        desc_elem = story.find('p')
                        if desc_elem:
                            snippet = desc_elem.get_text(strip=True)[:200]

                        noticia = {
                            'url': url_noticia,
                            'titulo': titulo,
                            'fecha': fecha_str,
                            'autor': "",
                            'snippet': snippet,
                            'fuente': 'elcomercio.pe',
                            'fecha_extraccion': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                        }

                        noticias.append(noticia)
                        self.processed_urls.add(url_noticia)

                    if noticias:
                        self.logger.info(f"✅ {fecha_str}: {len(noticias)} noticias extraídas")
                        return noticias

            except requests.exceptions.RequestException as e:
                self.logger.debug(f"URL no disponible: {url} ({e})")
                continue
            except Exception as e:
                self.logger.error(f"Error procesando {url}: {e}")
                continue

        # Si ningún formato funcionó, intentar con la página principal de economía
        # y filtrar por fecha (menos preciso pero puede funcionar)
        try:
            main_url = f"{self.base_url}/economia/"
            response = self.session.get(main_url, timeout=15)
            soup = BeautifulSoup(response.content, 'html.parser')

            # Buscar noticias
            articles = soup.find_all('article')

            for article in articles:
                link = article.find('a', href=True)
                if not link:
                    continue

                url_noticia = link['href']
                if not url_noticia.startswith('http'):
                    url_noticia = f"{self.base_url}{url_noticia}"

                # Verificar si la URL contiene la fecha buscada
                if f"/{año}/{mes}/{dia}/" in url_noticia:
                    if url_noticia in self.processed_urls:
                        continue

                    titulo = link.get_text(strip=True) or article.find('h2', 'h3').get_text(strip=True) if article.find(['h2', 'h3']) else ""

                    if not titulo or len(titulo) < 10:
                        continue

                    snippet = ""
                    desc = article.find('p')
                    if desc:
                        snippet = desc.get_text(strip=True)[:200]

                    noticia = {
                        'url': url_noticia,
                        'titulo': titulo,
                        'fecha': fecha_str,
                        'autor': "",
                        'snippet': snippet,
                        'fuente': 'elcomercio.pe',
                        'fecha_extraccion': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                    }

                    noticias.append(noticia)
                    self.processed_urls.add(url_noticia)

        except Exception as e:
            self.logger.error(f"Error en fallback: {e}")

        if noticias:
            self.logger.info(f"✅ {fecha_str}: {len(noticias)} noticias extraídas (fallback)")
        else:
            self.logger.warning(f"⚠️ {fecha_str}: 0 noticias encontradas")

        return noticias

    def extract_date_range(self, start_date: datetime, end_date: datetime,
                          output_file: str = None) -> pd.DataFrame:
        """
        Extrae noticias de un rango de fechas

        Parámetros:
        -----------
        start_date : datetime
            Fecha inicio
        end_date : datetime
            Fecha fin
        output_file : str, optional
            Archivo de salida

        Retorna:
        --------
        pd.DataFrame con noticias
        """
        self.logger.info("=" * 80)
        self.logger.info("📰 EL COMERCIO SCRAPER")
        self.logger.info("=" * 80)
        self.logger.info(f"Rango: {start_date.strftime('%Y-%m-%d')} a {end_date.strftime('%Y-%m-%d')}")
        self.logger.info("")

        all_noticias = []
        current_date = start_date
        total_days = (end_date - start_date).days + 1

        day_count = 0

        while current_date <= end_date:
            day_count += 1

            if day_count % 7 == 0:
                progress = (day_count / total_days) * 100
                self.logger.info(f"📊 Progreso: {progress:.1f}% ({day_count}/{total_days} días)")

            noticias_dia = self.extract_single_day(current_date)
            all_noticias.extend(noticias_dia)

            # Rate limiting
            time.sleep(2)

            current_date += timedelta(days=1)

        # Crear DataFrame
        df = pd.DataFrame(all_noticias)

        self.logger.info("")
        self.logger.info("=" * 80)
        self.logger.info("📊 RESUMEN")
        self.logger.info("=" * 80)
        self.logger.info(f"Días procesados: {total_days}")
        self.logger.info(f"Noticias extraídas: {len(df)}")
        self.logger.info("")

        # Guardar
        if output_file is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_file = self.output_dir / f"elcomercio_{timestamp}.csv"

        if not df.empty:
            df.to_csv(output_file, index=False, encoding='utf-8')
            self.logger.info(f"💾 Guardado: {output_file}")

        return df


def main():
    """
    Función de prueba
    """
    print("\n" + "=" * 80)
    print("📰 EL COMERCIO SCRAPER - PRUEBA")
    print("=" * 80)
    print("")

    scraper = ElComercioScraper()

    # Prueba con rango pequeño
    start_date = datetime(2024, 12, 1)
    end_date = datetime(2024, 12, 7)

    print(f"📅 Rango de prueba: {start_date.strftime('%Y-%m-%d')} a {end_date.strftime('%Y-%m-%d')}")
    print("")

    df = scraper.extract_date_range(start_date, end_date)

    if not df.empty:
        print("\n✅ PRUEBA EXITOSA")
        print(f"\n📊 Muestra:")
        print(df[['fecha', 'titulo']].head(10))
    else:
        print("\n⚠️ No se encontraron noticias")


if __name__ == "__main__":
    main()
