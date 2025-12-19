"""
Test de URLs de Gestión.pe para acceso a archivo histórico
"""
import requests
from bs4 import BeautifulSoup
from datetime import datetime

headers = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
}

# Probar diferentes formatos de URL para acceder a noticias históricas
test_dates = [
    ('2022-01-15', 'Enero 2022'),
    ('2023-06-20', 'Junio 2023'),
    ('2024-11-10', 'Noviembre 2024'),
    ('2025-12-16', 'Diciembre 2025')
]

print("=" * 100)
print("PRUEBA DE ACCESO A ARCHIVO HISTÓRICO DE GESTIÓN.PE")
print("=" * 100)
print("")

for fecha, label in test_dates:
    print(f"\n{'='*100}")
    print(f"Fecha: {label} ({fecha})")
    print(f"{'='*100}")

    # Formato 1: ?fecha=YYYY-MM-DD (actual)
    url1 = f"https://gestion.pe/economia/?fecha={fecha}"
    print(f"\n1. Formato query param: {url1}")

    try:
        response = requests.get(url1, headers=headers, timeout=10)
        soup = BeautifulSoup(response.content, 'html.parser')

        # Buscar noticias
        stories = soup.find_all('div', class_='story-item')
        print(f"   Stories encontrados: {len(stories)}")

        if stories:
            # Extraer fecha de la primera noticia
            first_story = stories[0]
            date_elem = first_story.find(class_='story-item__date')
            if date_elem:
                fecha_noticia = date_elem.get_text(strip=True)
                print(f"   Primera noticia - Fecha: {fecha_noticia}")

            title_elem = first_story.find('a', class_='story-item__title')
            if title_elem:
                print(f"   Título: {title_elem.get_text(strip=True)[:80]}...")
    except Exception as e:
        print(f"   ERROR: {e}")

    # Formato 2: Archivo mensual /economia/archivo/YYYY/MM/
    año, mes, _ = fecha.split('-')
    url2 = f"https://gestion.pe/economia/archivo/{año}/{mes}/"
    print(f"\n2. Formato archivo mensual: {url2}")

    try:
        response = requests.get(url2, headers=headers, timeout=10)
        print(f"   Status code: {response.status_code}")

        if response.status_code == 200:
            soup = BeautifulSoup(response.content, 'html.parser')
            stories = soup.find_all('div', class_='story-item')
            print(f"   Stories encontrados: {len(stories)}")

            if stories:
                first_story = stories[0]
                title_elem = first_story.find('a', class_='story-item__title')
                if title_elem:
                    print(f"   Primera noticia: {title_elem.get_text(strip=True)[:80]}...")

                date_elem = first_story.find(class_='story-item__date')
                if date_elem:
                    print(f"   Fecha: {date_elem.get_text(strip=True)}")
        else:
            print(f"   No disponible (HTTP {response.status_code})")
    except Exception as e:
        print(f"   ERROR: {e}")

    # Formato 3: Archivo diario /economia/archivo/YYYY/MM/DD/
    url3 = f"https://gestion.pe/economia/archivo/{año}/{mes}/{fecha.split('-')[2]}/"
    print(f"\n3. Formato archivo diario: {url3}")

    try:
        response = requests.get(url3, headers=headers, timeout=10)
        print(f"   Status code: {response.status_code}")

        if response.status_code == 200:
            soup = BeautifulSoup(response.content, 'html.parser')
            stories = soup.find_all('div', class_='story-item')
            print(f"   Stories encontrados: {len(stories)}")

            if stories:
                first_story = stories[0]
                title_elem = first_story.find('a', class_='story-item__title')
                if title_elem:
                    print(f"   Primera noticia: {title_elem.get_text(strip=True)[:80]}...")
        else:
            print(f"   No disponible (HTTP {response.status_code})")
    except Exception as e:
        print(f"   ERROR: {e}")

print("\n" + "=" * 100)
print("FIN DE PRUEBAS")
print("=" * 100)
