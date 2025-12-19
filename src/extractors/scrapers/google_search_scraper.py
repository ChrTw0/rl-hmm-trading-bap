"""
Google Search Scraper para noticias históricas
Obtiene URLs de noticias usando búsqueda de Google con operadores avanzados
Usa la librería googlesearch-python para mayor robustez
"""
import requests
from bs4 import BeautifulSoup
import time
from datetime import datetime, timedelta
from typing import List, Dict, Set
import pandas as pd
from pathlib import Path
import sys
import os
from urllib.parse import urlparse
import re

# Importar googlesearch-python
try:
    from googlesearch import search as google_search
except ImportError:
    print("❌ Error: googlesearch-python no instalado")
    print("Instalar con: pip install googlesearch-python")
    sys.exit(1)

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from src.utils.logger import get_logger


class GoogleSearchScraper:
    """
    Scraper que usa Google Search para encontrar URLs históricas de noticias

    Estrategia:
    - Usa operadores: site:dominio.pe/economia/ after:YYYY-MM-DD before:YYYY-MM-DD
    - Extrae URLs de resultados de Google
    - Luego scrapea cada URL individual
    - Detecta duplicados por URL
    """

    def __init__(self, site_domain='gestion.pe/economia/', output_dir='data/raw/google_search'):
        self.site_domain = site_domain
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.logger = get_logger("GoogleSearchScraper")
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
        })

        # Set para tracking de URLs ya procesadas (evitar duplicados)
        self.processed_urls: Set[str] = set()

    def google_search_urls(self, query: str, num_results: int = 20) -> List[str]:
        """
        Realiza búsqueda en Google usando googlesearch-python y extrae URLs

        Parámetros:
        -----------
        query : str
            Query de búsqueda (puede incluir operadores)
        num_results : int
            Número de resultados a obtener

        Retorna:
        --------
        List[str] con URLs encontradas
        """
        urls = []

        try:
            self.logger.info(f"Buscando en Google: {query[:80]}...")

            # Usar googlesearch-python
            # Parámetros: query, num_results, lang, sleep_interval
            for url in google_search(query, num_results=num_results, lang='es', sleep_interval=2):
                # Filtrar solo URLs del dominio objetivo
                if self.site_domain.split('/')[0] in url:
                    urls.append(url)
                    self.logger.debug(f"  Encontrada: {url}")

            self.logger.info(f"✅ Google Search: {len(urls)} URLs encontradas")

        except Exception as e:
            self.logger.error(f"❌ Error en Google Search: {e}")

        return urls

    def search_date_range(self, start_date: datetime, end_date: datetime,
                         keywords: List[str] = None) -> List[str]:
        """
        Busca URLs en un rango de fechas usando operadores de Google

        Parámetros:
        -----------
        start_date : datetime
            Fecha inicio
        end_date : datetime
            Fecha fin
        keywords : List[str], optional
            Palabras clave adicionales (ej: ['economia', 'bcp', 'credicorp'])

        Retorna:
        --------
        List[str] con URLs únicas encontradas
        """
        all_urls = []

        # Formatear fechas para Google
        after_date = start_date.strftime('%Y-%m-%d')
        before_date = end_date.strftime('%Y-%m-%d')

        # Construir query base
        base_query = f"site:{self.site_domain} after:{after_date} before:{before_date}"

        # Si no hay keywords, hacer búsqueda genérica
        if not keywords:
            keywords = ['economia']

        for keyword in keywords:
            query = f"{base_query} {keyword}"

            urls = self.google_search_urls(query, num_results=50)
            all_urls.extend(urls)

            # Rate limiting (googlesearch-python ya incluye delay interno)
            time.sleep(2)

        # Eliminar duplicados
        unique_urls = list(set(all_urls))

        self.logger.info(f"Total URLs únicas encontradas: {len(unique_urls)}")

        return unique_urls

    def extract_article_metadata(self, url: str) -> Dict:
        """
        Extrae metadatos de un artículo individual

        Parámetros:
        -----------
        url : str
            URL del artículo

        Retorna:
        --------
        Dict con metadatos o None si falla
        """
        # Evitar duplicados
        if url in self.processed_urls:
            return None

        try:
            response = self.session.get(url, timeout=15)
            response.raise_for_status()

            soup = BeautifulSoup(response.content, 'html.parser')

            # Extraer título
            title = None
            title_elem = soup.find('h1')
            if title_elem:
                title = title_elem.get_text(strip=True)

            # Extraer fecha (buscar en meta tags o en el contenido)
            fecha = None

            # Método 1: Meta tag
            date_meta = soup.find('meta', property='article:published_time')
            if date_meta and date_meta.get('content'):
                fecha = date_meta['content']

            # Método 2: Buscar en URL (si tiene formato /YYYY/MM/DD/)
            if not fecha:
                url_match = re.search(r'/(\d{4})/(\d{2})/(\d{2})/', url)
                if url_match:
                    fecha = f"{url_match.group(1)}-{url_match.group(2)}-{url_match.group(3)}"

            # Extraer snippet/descripción
            snippet = None
            desc_meta = soup.find('meta', property='og:description')
            if desc_meta and desc_meta.get('content'):
                snippet = desc_meta['content']

            # Extraer autor
            autor = None
            author_meta = soup.find('meta', attrs={'name': 'author'})
            if author_meta and author_meta.get('content'):
                autor = author_meta['content']

            # Marcar URL como procesada
            self.processed_urls.add(url)

            return {
                'url': url,
                'titulo': title,
                'fecha': fecha,
                'autor': autor,
                'snippet': snippet,
                'fuente': urlparse(url).netloc,
                'fecha_extraccion': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            }

        except Exception as e:
            self.logger.error(f"Error extrayendo {url}: {e}")
            return None

    def scrape_date_range(self, start_date: datetime, end_date: datetime,
                         keywords: List[str] = None, output_file: str = None) -> pd.DataFrame:
        """
        Pipeline completo: buscar URLs y extraer metadatos

        Parámetros:
        -----------
        start_date : datetime
            Fecha inicio
        end_date : datetime
            Fecha fin
        keywords : List[str], optional
            Keywords para búsqueda
        output_file : str, optional
            Archivo de salida

        Retorna:
        --------
        pd.DataFrame con noticias extraídas
        """
        self.logger.info("=" * 80)
        self.logger.info(f"🔍 GOOGLE SEARCH SCRAPER - {self.site_domain}")
        self.logger.info("=" * 80)
        self.logger.info(f"Rango: {start_date.strftime('%Y-%m-%d')} a {end_date.strftime('%Y-%m-%d')}")
        self.logger.info(f"Keywords: {keywords or 'general'}")
        self.logger.info("")

        # Paso 1: Obtener URLs
        self.logger.info("📡 Paso 1: Búsqueda de URLs en Google...")
        urls = self.search_date_range(start_date, end_date, keywords)

        if not urls:
            self.logger.warning("⚠️ No se encontraron URLs")
            return pd.DataFrame()

        # Paso 2: Extraer metadatos de cada URL
        self.logger.info(f"📰 Paso 2: Extrayendo metadatos de {len(urls)} URLs...")

        articles = []
        for i, url in enumerate(urls, 1):
            if i % 10 == 0:
                self.logger.info(f"   Progreso: {i}/{len(urls)}")

            article = self.extract_article_metadata(url)
            if article:
                articles.append(article)

            # Rate limiting
            time.sleep(1)

        # Crear DataFrame
        df = pd.DataFrame(articles)

        self.logger.info("")
        self.logger.info("=" * 80)
        self.logger.info("📊 RESUMEN")
        self.logger.info("=" * 80)
        self.logger.info(f"URLs encontradas: {len(urls)}")
        self.logger.info(f"Artículos extraídos: {len(df)}")
        self.logger.info("")

        # Guardar
        if output_file is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_file = self.output_dir / f"google_search_{timestamp}.csv"

        df.to_csv(output_file, index=False, encoding='utf-8')
        self.logger.info(f"💾 Guardado: {output_file}")

        return df


def main():
    """
    Función de prueba
    """
    print("\n" + "=" * 80)
    print("🔍 GOOGLE SEARCH SCRAPER - PRUEBA")
    print("=" * 80)
    print("")

    # Crear scraper
    scraper = GoogleSearchScraper(site_domain='gestion.pe/economia/')

    # Probar con rango pequeño
    start_date = datetime(2022, 1, 1)
    end_date = datetime(2022, 1, 31)

    keywords = ['credicorp', 'bcp', 'banco', 'economia peruana']

    print(f"📅 Rango de prueba: Enero 2022")
    print(f"🔑 Keywords: {keywords}")
    print("")

    df = scraper.scrape_date_range(start_date, end_date, keywords)

    if not df.empty:
        print("\n✅ PRUEBA EXITOSA")
        print(f"\n📊 Muestra de resultados:")
        print(df[['fecha', 'titulo']].head(10))
    else:
        print("\n❌ No se encontraron resultados")


if __name__ == "__main__":
    main()
