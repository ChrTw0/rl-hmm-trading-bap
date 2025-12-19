"""
Test de Google Search - Búsqueda por mes específico
Probar con keywords de fecha en texto en lugar de operadores
"""
from googlesearch import search
import time

print("=" * 100)
print("🔍 TEST - Google Search por mes (Enero 2022)")
print("=" * 100)
print("")

# Estrategia: Buscar con el mes/año en el query
queries = [
    "site:gestion.pe/economia/ credicorp enero 2022",
    "site:gestion.pe/economia/ bcp enero 2022",
    "site:gestion.pe/economia/ economia peru enero 2022",
    "site:gestion.pe banco credito enero 2022",
]

all_urls = []

for i, query in enumerate(queries, 1):
    print(f"\n{'='*100}")
    print(f"Query {i}/{len(queries)}: {query}")
    print(f"{'='*100}")

    try:
        count = 0
        for url in search(query, num_results=20, lang='es', sleep_interval=2):
            if 'gestion.pe' in url and url not in all_urls:
                count += 1
                all_urls.append(url)
                print(f"  {count}. {url}")

        if count == 0:
            print("  ⚠️ No se encontraron URLs nuevas")
        else:
            print(f"\n  ✅ {count} URLs nuevas encontradas")

    except Exception as e:
        print(f"  ❌ Error: {e}")

    # Delay entre queries
    if i < len(queries):
        print(f"\n  ⏱️ Esperando 3 segundos antes de la siguiente búsqueda...")
        time.sleep(3)

print("\n" + "=" * 100)
print("📊 RESUMEN FINAL")
print("=" * 100)
print(f"Total de URLs únicas encontradas: {len(all_urls)}")

if all_urls:
    print(f"\n✅ ÉXITO - Encontradas {len(all_urls)} URLs de Gestión.pe")
    print("\nMuestra de URLs:")
    for i, url in enumerate(all_urls[:10], 1):
        print(f"  {i}. {url}")

    # Guardar en archivo
    with open('data/raw/google_search/urls_encontradas.txt', 'w', encoding='utf-8') as f:
        for url in all_urls:
            f.write(url + '\n')
    print(f"\n💾 URLs guardadas en: data/raw/google_search/urls_encontradas.txt")
else:
    print("\n⚠️ No se encontraron URLs")
    print("\nPosibles causas:")
    print("1. Google está bloqueando las búsquedas")
    print("2. No hay noticias indexadas para enero 2022")
    print("3. Probar con otro mes más reciente")

print("=" * 100)
