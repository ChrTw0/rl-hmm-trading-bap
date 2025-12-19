"""
Script para probar si Gestión.pe tiene archivo histórico o búsqueda por fecha
"""
import requests
from bs4 import BeautifulSoup
from datetime import datetime, timedelta

def test_url_pattern(url, description):
    """Prueba un patrón de URL y retorna si existe"""
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
    }

    try:
        response = requests.get(url, headers=headers, timeout=10, allow_redirects=True)

        # Verificar si la URL existe
        if response.status_code == 200:
            # Verificar que no sea una página de error disfrazada
            soup = BeautifulSoup(response.content, 'html.parser')

            # Buscar indicadores de contenido válido
            stories = soup.find_all(class_=lambda x: x and 'story' in x.lower())
            articles = soup.find_all('article')
            h2_titles = soup.find_all('h2')

            content_indicators = len(stories) + len(articles) + len(h2_titles)

            print(f"✅ {description}")
            print(f"   URL: {url}")
            print(f"   Status: {response.status_code}")
            print(f"   Redirigido a: {response.url if response.url != url else 'No'}")
            print(f"   Indicadores de contenido: {content_indicators}")
            print(f"   Stories encontradas: {len(stories)}")

            return True, response.url, len(stories)
        else:
            print(f"❌ {description}")
            print(f"   URL: {url}")
            print(f"   Status: {response.status_code}")
            return False, None, 0

    except Exception as e:
        print(f"❌ {description}")
        print(f"   URL: {url}")
        print(f"   Error: {e}")
        return False, None, 0


def explore_archive_options():
    """Explora diferentes opciones de archivo histórico"""

    print("=" * 80)
    print("EXPLORANDO OPCIONES DE ARCHIVO HISTÓRICO - GESTIÓN.PE")
    print("=" * 80)

    base_url = "https://gestion.pe"
    test_date = datetime(2020, 3, 15)  # Fecha del crash COVID

    patterns = [
        # Patrón 1: /archivo/
        (f"{base_url}/economia/archivo/", "Archivo general"),
        (f"{base_url}/archivo/economia/", "Archivo con sección"),

        # Patrón 2: Por año/mes/día
        (f"{base_url}/economia/{test_date.year}/{test_date.month:02d}/{test_date.day:02d}/",
         f"Por fecha completa: {test_date.strftime('%Y/%m/%d')}"),
        (f"{base_url}/economia/{test_date.year}/{test_date.month:02d}/",
         f"Por año/mes: {test_date.strftime('%Y/%m')}"),
        (f"{base_url}/economia/{test_date.year}/",
         f"Por año: {test_date.year}"),

        # Patrón 3: Con guiones
        (f"{base_url}/economia/{test_date.year}-{test_date.month:02d}-{test_date.day:02d}/",
         f"Fecha con guiones: {test_date.strftime('%Y-%m-%d')}"),

        # Patrón 4: Query parameters
        (f"{base_url}/economia/?fecha={test_date.strftime('%Y-%m-%d')}",
         "Query param: ?fecha="),
        (f"{base_url}/economia/?date={test_date.strftime('%Y-%m-%d')}",
         "Query param: ?date="),
        (f"{base_url}/economia/?year={test_date.year}&month={test_date.month}&day={test_date.day}",
         "Query params separados"),

        # Patrón 5: Búsqueda/filtro
        (f"{base_url}/economia/buscar/?q=&fecha={test_date.strftime('%Y-%m-%d')}",
         "Búsqueda con fecha"),
        (f"{base_url}/buscar/?seccion=economia&fecha={test_date.strftime('%Y-%m-%d')}",
         "Búsqueda global con filtros"),
    ]

    print(f"\n🔍 Probando {len(patterns)} patrones de URL...\n")

    working_patterns = []

    for url, description in patterns:
        print(f"\n{'-' * 80}")
        exists, final_url, stories = test_url_pattern(url, description)
        if exists and stories > 0:
            working_patterns.append((url, description, stories))
        print()

    # Probar sitemap.xml (suele tener TODAS las URLs)
    print("\n" + "=" * 80)
    print("PROBANDO SITEMAP.XML")
    print("=" * 80)

    sitemap_urls = [
        f"{base_url}/sitemap.xml",
        f"{base_url}/sitemap_index.xml",
        f"{base_url}/economia/sitemap.xml",
        f"{base_url}/arc/outboundfeeds/sitemap-index/",
        f"{base_url}/arcio/sitemap/",
    ]

    for sitemap_url in sitemap_urls:
        print(f"\n🗺️ Probando: {sitemap_url}")
        exists, final_url, _ = test_url_pattern(sitemap_url, "Sitemap")
        if exists:
            # Intentar parsear el sitemap
            try:
                response = requests.get(sitemap_url, timeout=10)
                if 'xml' in response.headers.get('content-type', ''):
                    print("   ✅ Es un sitemap XML válido")
                    print("   📄 Contenido (primeros 500 chars):")
                    print(f"   {response.text[:500]}")
                    working_patterns.append((sitemap_url, "Sitemap XML", -1))
            except:
                pass

    # RESUMEN
    print("\n" + "=" * 80)
    print("📊 RESUMEN DE PATRONES QUE FUNCIONAN")
    print("=" * 80)

    if working_patterns:
        print(f"\n✅ Encontrados {len(working_patterns)} patrones funcionales:\n")
        for url, desc, stories in working_patterns:
            if stories >= 0:
                print(f"   • {desc}")
                print(f"     URL: {url}")
                print(f"     Stories: {stories}")
            else:
                print(f"   • {desc}")
                print(f"     URL: {url}")
            print()
    else:
        print("\n❌ No se encontraron patrones de archivo histórico")
        print("\n💡 RECOMENDACIÓN: Usar Selenium con scroll infinito (Opción 2)")

    return working_patterns


if __name__ == "__main__":
    working = explore_archive_options()

    print("\n" + "=" * 80)
    print("✅ EXPLORACIÓN COMPLETADA")
    print("=" * 80)

    if working:
        print("\n🎯 PRÓXIMO PASO:")
        print("   Crear extractor usando el patrón que funcionó")
    else:
        print("\n🎯 PRÓXIMO PASO:")
        print("   Implementar Selenium con scroll infinito (Opción 2)")
