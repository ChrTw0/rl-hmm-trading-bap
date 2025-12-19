"""
Gestión.pe Keyword Scraper
Usa el sistema de páginas por keyword: /noticias/{keyword}/{page}/
Estrategia mucho más efectiva que búsqueda por fecha
"""
import requests
from bs4 import BeautifulSoup
from datetime import datetime
from typing import List, Dict, Set
import pandas as pd
from pathlib import Path
import sys
import os
import time
import re

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from src.utils.logger import get_logger


class GestionKeywordScraper:
    """
    Scraper de Gestión.pe usando sistema de keywords

    URLs: https://gestion.pe/noticias/{keyword}/{page}/

    Keywords relevantes para BAP/Credicorp:
    - Empresas: credicorp, yape, bcp, mibanco, pacifico-seguros, prima-afp
    - Sector: mineria, cobre, zinc, oro, exportaciones, banca
    - Macro: dolar, tipo-cambio, inflacion, bcrp, economia-peruana, inversion
    - Eventos: paro, protesta, elecciones (riesgo político)
    """

    # Keywords organizadas por categoría
    KEYWORDS = {
        'EMPRESAS_BAP': [
            'credicorp',
            'yape',
            'bcp',
            'mibanco',
            'banco-credito-peru',
            'pacifico-seguros',
            'prima-afp'
        ],
        'SECTOR_FINANCIERO': [
            'banca',
            'bancos',
            'sistema-financiero',
            'credito',
            'sbs',
            'asbanc',
            'interbank',
            'scotiabank',
            'bbva-continental',
            'fintech'
        ],
        'COMMODITIES': [
            'mineria',
            'cobre',
            'zinc',
            'oro',
            'plata',
            'exportaciones',
            'southern-copper',
            'antamina',
            'las-bambas',
            'precio-cobre',
            'precio-oro',
            'minem'
        ],
        'MACRO_PERU': [
            'dolar',
            'tipo-cambio',
            'inflacion',
            'bcrp',
            'economia-peruana',
            'pbi',
            'inversion',
            'mef',
            'reservas-internacionales',
            'deficit-fiscal',
            'deuda-publica',
            'bonos-soberanos',
            'riesgo-pais'
        ],
        'RIESGO_POLITICO': [
            'paro',
            'protesta',
            'congreso',
            'vacancia',
            'crisis-politica',
            'elecciones',
            'inestabilidad-politica'
        ],
        'EVENTOS_CLAVE': [
            'covid-19',
            'pandemia',
            'fenomeno-nino',
            'emergencia-sanitaria',
            'cuarentena'
        ]
    }

    def __init__(self, output_dir='data/raw/gestion_keywords'):
        self.base_url = "https://gestion.pe/noticias"
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.logger = get_logger("GestionKeywordScraper")
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })

        self.processed_urls: Set[str] = set()

    def scrape_keyword_page(self, keyword: str, page: int = 1) -> List[Dict]:
        """
        Scrapea una página específica de un keyword

        Parámetros:
        -----------
        keyword : str
            Keyword a buscar (ej: 'credicorp', 'mineria')
        page : int
            Número de página

        Retorna:
        --------
        List[Dict] con noticias encontradas
        """
        if page == 1:
            url = f"{self.base_url}/{keyword}/"
        else:
            url = f"{self.base_url}/{keyword}/{page}/"

        noticias = []

        try:
            response = self.session.get(url, timeout=15)
            response.raise_for_status()

            soup = BeautifulSoup(response.content, 'html.parser')

            # Buscar noticias (mismo selector que antes)
            stories = soup.find_all('div', class_='story-item')

            if not stories:
                # Si no hay stories, probablemente llegamos al final
                return []

            for story in stories:
                # Extraer URL y título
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

                # Evitar duplicados
                if url_completa in self.processed_urls:
                    continue

                # Extraer fecha
                date_elem = story.find(class_='story-item__date')
                fecha = date_elem.get_text(strip=True) if date_elem else ""

                # Extraer autor
                author_elem = story.find('a', class_='story-item__author')
                autor = author_elem.get_text(strip=True) if author_elem else ""

                # Extraer snippet
                snippet = ""
                desc_elem = story.find(class_=lambda x: x and ('desc' in x.lower() or 'summary' in x.lower()))
                if desc_elem:
                    snippet = desc_elem.get_text(strip=True)[:200]
                else:
                    text_content = story.get_text(separator=' ', strip=True)
                    text_content = text_content.replace(titulo, '').strip()
                    snippet = text_content[:200]

                noticia = {
                    'url': url_completa,
                    'titulo': titulo,
                    'fecha': fecha,
                    'autor': autor,
                    'snippet': snippet,
                    'keyword': keyword,
                    'fuente': 'gestion.pe',
                    'fecha_extraccion': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                }

                noticias.append(noticia)
                self.processed_urls.add(url_completa)

            if noticias:
                self.logger.info(f"✅ {keyword} (p.{page}): {len(noticias)} noticias")

            return noticias

        except requests.exceptions.RequestException as e:
            self.logger.error(f"❌ Error HTTP en {keyword} p.{page}: {e}")
            return []
        except Exception as e:
            self.logger.error(f"❌ Error procesando {keyword} p.{page}: {e}")
            return []

    def scrape_keyword_all_pages(self, keyword: str, max_pages: int = 50) -> List[Dict]:
        """
        Scrapea todas las páginas disponibles de un keyword

        Parámetros:
        -----------
        keyword : str
            Keyword a buscar
        max_pages : int
            Máximo de páginas a scrapear (default: 50)

        Retorna:
        --------
        List[Dict] con todas las noticias del keyword
        """
        self.logger.info(f"🔍 Keyword: '{keyword}' - Máximo {max_pages} páginas")

        all_noticias = []
        page = 1
        empty_pages = 0

        while page <= max_pages:
            noticias = self.scrape_keyword_page(keyword, page)

            if not noticias:
                empty_pages += 1
                if empty_pages >= 2:
                    # Si 2 páginas consecutivas vacías, asumir que no hay más
                    self.logger.info(f"  📄 Fin de páginas en p.{page-1}")
                    break
            else:
                empty_pages = 0
                all_noticias.extend(noticias)

            page += 1

            # Rate limiting
            time.sleep(1)

        self.logger.info(f"✅ '{keyword}': {len(all_noticias)} noticias totales")
        return all_noticias

    def scrape_all_keywords(self, categories: List[str] = None,
                           max_pages_per_keyword: int = 50,
                           output_file: str = None) -> pd.DataFrame:
        """
        Scrapea todas las keywords configuradas

        Parámetros:
        -----------
        categories : List[str], optional
            Categorías a scrapear (si None, scrapea todas)
            Opciones: 'EMPRESAS_BAP', 'SECTOR_FINANCIERO', 'COMMODITIES',
                     'MACRO_PERU', 'RIESGO_POLITICO'
        max_pages_per_keyword : int
            Máximo de páginas por keyword
        output_file : str, optional
            Archivo de salida

        Retorna:
        --------
        pd.DataFrame con todas las noticias
        """
        self.logger.info("=" * 80)
        self.logger.info("🚀 GESTIÓN.PE KEYWORD SCRAPER")
        self.logger.info("=" * 80)

        # Seleccionar categorías
        if categories is None:
            categories = list(self.KEYWORDS.keys())

        # Contar keywords totales
        keywords_to_scrape = []
        for cat in categories:
            if cat in self.KEYWORDS:
                keywords_to_scrape.extend(self.KEYWORDS[cat])

        self.logger.info(f"Categorías: {categories}")
        self.logger.info(f"Total keywords: {len(keywords_to_scrape)}")
        self.logger.info(f"Máximo páginas/keyword: {max_pages_per_keyword}")
        self.logger.info("")

        # Scrapear todas las keywords
        all_noticias = []

        for i, keyword in enumerate(keywords_to_scrape, 1):
            self.logger.info(f"\n[{i}/{len(keywords_to_scrape)}] Procesando: {keyword}")

            noticias = self.scrape_keyword_all_pages(keyword, max_pages_per_keyword)
            all_noticias.extend(noticias)

            # Rate limiting entre keywords
            time.sleep(2)

        # Crear DataFrame
        df = pd.DataFrame(all_noticias)

        # Eliminar duplicados por URL
        if not df.empty:
            df_unique = df.drop_duplicates(subset=['url'], keep='first')
            duplicados = len(df) - len(df_unique)

            self.logger.info("")
            self.logger.info("=" * 80)
            self.logger.info("📊 RESUMEN FINAL")
            self.logger.info("=" * 80)
            self.logger.info(f"Total noticias extraídas: {len(df)}")
            self.logger.info(f"Duplicados eliminados: {duplicados}")
            self.logger.info(f"Noticias únicas: {len(df_unique)}")
            self.logger.info("")

            # Distribución por keyword
            self.logger.info("📊 Por keyword:")
            for keyword in df_unique['keyword'].value_counts().head(10).items():
                self.logger.info(f"   • {keyword[0]}: {keyword[1]} noticias")

            df = df_unique

        # Guardar
        if output_file is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_file = self.output_dir / f"gestion_keywords_{timestamp}.csv"

        if not df.empty:
            df.to_csv(output_file, index=False, encoding='utf-8')
            self.logger.info(f"\n💾 Guardado: {output_file}")

        return df


def main():
    """
    Función de prueba
    """
    print("\n" + "=" * 80)
    print("🚀 GESTIÓN.PE KEYWORD SCRAPER - PRUEBA")
    print("=" * 80)
    print("")

    scraper = GestionKeywordScraper()

    # Prueba rápida: Solo empresas BAP (5-10 páginas por keyword)
    print("📋 PRUEBA RÁPIDA: Solo categoría EMPRESAS_BAP")
    print("   Keywords: credicorp, yape, bcp, mibanco")
    print("   Máximo 10 páginas por keyword")
    print("")

    df = scraper.scrape_all_keywords(
        categories=['EMPRESAS_BAP'],
        max_pages_per_keyword=10,
        output_file='data/raw/gestion_keywords/test_empresas_bap.csv'
    )

    if not df.empty:
        print("\n✅ PRUEBA EXITOSA")
        print(f"\n📊 Muestra de noticias:")
        print(df[['fecha', 'keyword', 'titulo']].head(10).to_string())
        print(f"\n📈 Shape: {df.shape}")
    else:
        print("\n⚠️ No se encontraron noticias")


if __name__ == "__main__":
    main()
