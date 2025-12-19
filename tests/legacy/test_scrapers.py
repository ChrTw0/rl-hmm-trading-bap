"""
Script de prueba para los nuevos scrapers
"""
from datetime import datetime
import sys

print("=" * 100)
print("PRUEBA DE SCRAPERS - Google Search vs El Comercio")
print("=" * 100)
print("")

# Prueba 1: El Comercio (más rápido de probar)
print("\n" + "=" * 100)
print("PRUEBA 1: EL COMERCIO SCRAPER")
print("=" * 100)

try:
    from extractors.scrapers.elcomercio_scraper import ElComercioScraper

    scraper_ec = ElComercioScraper()

    # Probar solo 3 días recientes
    start_date = datetime(2024, 12, 15)
    end_date = datetime(2024, 12, 17)

    print(f"\nProbando El Comercio con rango: {start_date.strftime('%Y-%m-%d')} a {end_date.strftime('%Y-%m-%d')}")
    print("(Solo 3 días para prueba rápida)\n")

    df_ec = scraper_ec.extract_date_range(start_date, end_date)

    if not df_ec.empty:
        print(f"\n✅ EL COMERCIO: {len(df_ec)} noticias encontradas")
        print(f"\nMuestra:")
        print(df_ec[['fecha', 'titulo']].head(5).to_string())
    else:
        print("\n⚠️ EL COMERCIO: No se encontraron noticias")

except Exception as e:
    print(f"\n❌ Error en El Comercio: {e}")
    import traceback
    traceback.print_exc()

# Prueba 2: Google Search
print("\n\n" + "=" * 100)
print("PRUEBA 2: GOOGLE SEARCH SCRAPER")
print("=" * 100)

try:
    from extractors.scrapers.google_search_scraper import GoogleSearchScraper

    scraper_gs = GoogleSearchScraper(site_domain='gestion.pe/economia/')

    # Probar con enero 2022
    start_date = datetime(2022, 1, 1)
    end_date = datetime(2022, 1, 31)

    keywords = ['credicorp', 'bcp', 'economia', 'banco']

    print(f"\nProbando Google Search para Gestión.pe")
    print(f"Rango: {start_date.strftime('%Y-%m-%d')} a {end_date.strftime('%Y-%m-%d')}")
    print(f"Keywords: {keywords}")
    print("(Esto puede tomar varios minutos...)\n")

    df_gs = scraper_gs.scrape_date_range(start_date, end_date, keywords)

    if not df_gs.empty:
        print(f"\n✅ GOOGLE SEARCH: {len(df_gs)} noticias encontradas")
        print(f"\nMuestra:")
        print(df_gs[['fecha', 'titulo']].head(5).to_string())
    else:
        print("\n⚠️ GOOGLE SEARCH: No se encontraron noticias")

except Exception as e:
    print(f"\n❌ Error en Google Search: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 100)
print("FIN DE PRUEBAS")
print("=" * 100)
print("")
print("RECOMENDACIÓN:")
print("- Si El Comercio funcionó: Usar ese scraper (más confiable)")
print("- Si Google Search funcionó: Usar para obtener URLs históricas de Gestión.pe")
print("- Si ambos fallaron: Considerar otra estrategia (cambiar de fuente o usar datos sin noticias históricas)")
