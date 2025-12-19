"""
Script de prueba para inspeccionar la estructura de Gestión.pe
y identificar los selectores CSS correctos
"""
import requests
from bs4 import BeautifulSoup
from datetime import datetime

def inspect_gestion_structure():
    """Inspecciona la estructura HTML de Gestión.pe"""

    url = "https://gestion.pe/economia/"

    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
    }

    print(f"🔍 Inspeccionando: {url}\n")

    try:
        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()

        soup = BeautifulSoup(response.content, 'html.parser')

        # BUSCAR ARTÍCULOS - Probar diferentes selectores
        print("=" * 70)
        print("BUSCANDO SELECTORES DE ARTÍCULOS...")
        print("=" * 70)

        # Selector 1: article tags
        articles_by_tag = soup.find_all('article', limit=5)
        print(f"\n1️⃣ soup.find_all('article'): {len(articles_by_tag)} encontrados")

        # Selector 2: class con "story" (común en sitios de noticias)
        articles_by_story = soup.find_all(class_=lambda x: x and 'story' in x.lower(), limit=5)
        print(f"2️⃣ class con 'story': {len(articles_by_story)} encontrados")

        # Selector 3: class con "article"
        articles_by_article_class = soup.find_all(class_=lambda x: x and 'article' in x.lower(), limit=5)
        print(f"3️⃣ class con 'article': {len(articles_by_article_class)} encontrados")

        # Selector 4: links en h2, h3, h4 (títulos de noticias)
        titles_h2 = soup.find_all('h2', limit=10)
        titles_h3 = soup.find_all('h3', limit=10)
        print(f"4️⃣ Títulos h2: {len(titles_h2)}, h3: {len(titles_h3)}")

        # Selector 5: Buscar por href que contenga /noticias/ o fecha
        links_with_date = soup.find_all('a', href=lambda x: x and ('/2024/' in x or '/2025/' in x), limit=10)
        print(f"5️⃣ Links con fecha en URL: {len(links_with_date)} encontrados")

        # ANALIZAR el primer artículo encontrado
        print("\n" + "=" * 70)
        print("ANALIZANDO PRIMER ARTÍCULO...")
        print("=" * 70)

        # Usar el que tenga elementos (priorizar story)
        articles_to_analyze = articles_by_story if articles_by_story else articles_by_tag

        if articles_to_analyze:
            first_article = articles_to_analyze[0]
            print(f"\n📰 Estructura del primer elemento:")
            print(f"   Tag: {first_article.name}")
            print(f"   Classes: {first_article.get('class', [])}")

            # Buscar título dentro del article
            title_h2 = first_article.find('h2')
            title_h3 = first_article.find('h3')
            title_h4 = first_article.find('h4')
            title = title_h2 or title_h3 or title_h4
            if title:
                title_text = title.get_text(strip=True)
                print(f"   Título encontrado en: {title.name}")
                print(f"   Título: {title_text[:80]}...")

            # Buscar TODOS los links
            all_links = first_article.find_all('a', href=True)
            print(f"   Total links en elemento: {len(all_links)}")

            # Mostrar cada link para identificar el correcto
            for idx, link in enumerate(all_links, 1):
                href = link.get('href', '')
                text = link.get_text(strip=True)[:50]
                classes = link.get('class', [])
                print(f"   Link {idx}: {href}")
                print(f"            Texto: {text}")
                print(f"            Classes: {classes}")

            # Buscar link dentro del H2 (probablemente el correcto)
            if title:
                link_in_title = title.find('a', href=True)
                if link_in_title:
                    print(f"\n   ✅ Link dentro del título H2: {link_in_title['href']}")

            # Buscar fecha/time
            time_tag = first_article.find('time')
            if time_tag:
                print(f"   Fecha (time tag): {time_tag.get('datetime', time_tag.get_text())}")

            # Buscar por class con "date" o "time"
            date_elem = first_article.find(class_=lambda x: x and ('date' in x.lower() or 'time' in x.lower()))
            if date_elem:
                print(f"   Fecha (class): {date_elem.get_text(strip=True)}")

            # Mostrar estructura HTML resumida
            print(f"\n   HTML resumido:")
            print(f"   {str(first_article)[:500]}...")

        # MOSTRAR ALGUNOS EJEMPLOS
        print("\n" + "=" * 70)
        print("EJEMPLOS DE NOTICIAS ENCONTRADAS (primeras 5):")
        print("=" * 70)

        for i, article in enumerate(articles_to_analyze[:5], 1):
            # Usar el selector correcto para el link del artículo
            title_link = article.find('a', class_='story-item__title')

            # Buscar fecha
            date_elem = article.find(class_='story-item__date')

            # Buscar autor
            author_elem = article.find('a', class_='story-item__author')

            if title_link:
                titulo = title_link.get_text(strip=True)
                url = title_link.get('href', '')
                url_completa = f"https://gestion.pe{url}" if url.startswith('/') else url

                print(f"\n{i}. Título: {titulo[:70]}...")
                print(f"   URL: {url_completa}")

                if date_elem:
                    fecha_text = date_elem.get_text(strip=True)
                    print(f"   Fecha: {fecha_text}")

                if author_elem:
                    autor = author_elem.get_text(strip=True)
                    print(f"   Autor: {autor}")
            else:
                print(f"\n{i}. ⚠️ No se encontró link con class 'story-item__title'")

        # BUSCAR PAGINACIÓN
        print("\n" + "=" * 70)
        print("BUSCANDO PAGINACIÓN...")
        print("=" * 70)

        pagination = soup.find_all(class_=lambda x: x and 'pag' in x.lower(), limit=10)
        print(f"Elementos con 'pag' en class: {len(pagination)}")

        # Analizar cada elemento de paginación
        for idx, pag_elem in enumerate(pagination, 1):
            print(f"\nElemento paginación {idx}:")
            print(f"   Tag: {pag_elem.name}")
            print(f"   Classes: {pag_elem.get('class', [])}")
            print(f"   Texto: {pag_elem.get_text(strip=True)[:50]}")

            # Ver si tiene links dentro
            links_inside = pag_elem.find_all('a', href=True, limit=3)
            if links_inside:
                print(f"   Links dentro ({len(links_inside)}):")
                for link in links_inside:
                    print(f"      → {link.get('href', '')} | Texto: {link.get_text(strip=True)[:20]}")

        # Buscar "Ver más", "Cargar más", etc.
        load_more = soup.find('button', string=lambda x: x and ('más' in x.lower() or 'more' in x.lower()))
        if load_more:
            print(f"\n✅ Botón 'Cargar más' encontrado: {load_more.get_text(strip=True)}")
            print(f"   Probablemente usa SCROLL INFINITO (necesita Selenium)")

        next_page = soup.find('a', string=lambda x: x and 'siguiente' in x.lower())
        if next_page:
            print(f"\n✅ Link 'Siguiente': {next_page.get('href', 'No href')}")

        # Buscar números de página
        page_numbers = soup.find_all('a', href=lambda x: x and ('/page/' in x or '?page=' in x or '&page=' in x), limit=5)
        print(f"\nLinks con parámetro 'page': {len(page_numbers)}")
        if page_numbers:
            for pn in page_numbers[:3]:
                print(f"   → {pn.get('href')}")

        return soup

    except Exception as e:
        print(f"❌ Error: {e}")
        return None


if __name__ == "__main__":
    soup = inspect_gestion_structure()

    if soup:
        print("\n" + "=" * 70)
        print("✅ INSPECCIÓN COMPLETADA")
        print("=" * 70)
        print("\nPróximo paso: Identificar los selectores CSS correctos")
        print("y adaptar el código de jurisprudence_link_extractor.py")
