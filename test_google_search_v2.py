"""
Test de Google Search con googlesearch-python
Prueba mejorada para obtener noticias históricas de Gestión.pe
"""
from datetime import datetime
from extractors.scrapers.google_search_scraper import GoogleSearchScraper

print("=" * 100)
print("🔍 GOOGLE SEARCH SCRAPER V2 - Con librería googlesearch-python")
print("=" * 100)
print("")

# Crear scraper
scraper = GoogleSearchScraper(site_domain='gestion.pe/economia/')

# Probar con un mes histórico (enero 2022)
start_date = datetime(2022, 1, 1)
end_date = datetime(2022, 1, 31)

# Keywords enfocadas en BAP/Credicorp
keywords = [
    'credicorp',
    'bcp banco',
    'yape',
    'mibanco'
]

print(f"📅 Rango de prueba: Enero 2022")
print(f"🔑 Keywords: {keywords}")
print(f"🎯 Dominio: gestion.pe/economia/")
print("")
print("⏱️ Esto tomará unos minutos (Google Search tiene rate limiting)...")
print("")

# Ejecutar scraping
df = scraper.scrape_date_range(
    start_date=start_date,
    end_date=end_date,
    keywords=keywords,
    output_file='data/raw/google_search/test_enero_2022.csv'
)

print("\n" + "=" * 100)
print("📊 RESULTADOS")
print("=" * 100)

if not df.empty:
    print(f"✅ ÉXITO: {len(df)} noticias encontradas")
    print(f"\n📋 Columnas: {df.columns.tolist()}")
    print(f"\n📄 Muestra de noticias:")
    print(df[['fecha', 'titulo']].head(10).to_string())
    print(f"\n💾 Archivo guardado: data/raw/google_search/test_enero_2022.csv")

    # Estadísticas
    print(f"\n📊 Estadísticas:")
    print(f"   Total URLs únicas: {len(df)}")
    if 'fecha' in df.columns:
        print(f"   Rango de fechas: {df['fecha'].min()} a {df['fecha'].max()}")
else:
    print("⚠️ No se encontraron noticias")
    print("\nPosibles causas:")
    print("1. Google bloqueó las requests (probar más tarde)")
    print("2. No hay noticias indexadas para esas fechas/keywords")
    print("3. Necesita ajustar los keywords o el rango de fechas")
