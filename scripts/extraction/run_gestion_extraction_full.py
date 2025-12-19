"""
Extracción COMPLETA de Gestión.pe - Desde 2019 hasta 2025
Usa el keyword scraper con todas las categorías
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.extractors.scrapers.gestion_keyword_scraper import GestionKeywordScraper
from datetime import datetime

print("=" * 100)
print("🚀 EXTRACCIÓN MASIVA GESTIÓN.PE - 2019 a 2025")
print("=" * 100)
print("")

scraper = GestionKeywordScraper()

print("📋 CONFIGURACIÓN:")
print("")
print("  Categorías a extraer:")
print("    • EMPRESAS_BAP (7 keywords) - 40 páginas")
print("    • SECTOR_FINANCIERO (10 keywords) - 30 páginas")
print("    • COMMODITIES (12 keywords) - 40 páginas")
print("    • MACRO_PERU (13 keywords) - 40 páginas")
print("    • RIESGO_POLITICO (7 keywords) - 20 páginas")
print("    • EVENTOS_CLAVE (5 keywords) - 20 páginas")
print("")
print("  Total keywords: 54")
print("  Tiempo estimado: 45-60 minutos")
print("")

input("Presiona ENTER para iniciar la extracción masiva...")

print("\n" + "=" * 100)
print("🚀 INICIANDO EXTRACCIÓN")
print("=" * 100)
print("")

# Extraer por fases (para poder guardar checkpoints)

# FASE 1: Empresas BAP (Alta prioridad - 40 páginas)
print("\n" + "=" * 100)
print("FASE 1/6: EMPRESAS_BAP")
print("=" * 100)

df1 = scraper.scrape_all_keywords(
    categories=['EMPRESAS_BAP'],
    max_pages_per_keyword=40,
    output_file='data/raw/gestion_keywords/fase1_empresas_bap.csv'
)

print(f"\n✅ FASE 1 COMPLETADA: {len(df1)} noticias")

# FASE 2: Commodities (Alta prioridad - 40 páginas)
print("\n" + "=" * 100)
print("FASE 2/6: COMMODITIES")
print("=" * 100)

df2 = scraper.scrape_all_keywords(
    categories=['COMMODITIES'],
    max_pages_per_keyword=40,
    output_file='data/raw/gestion_keywords/fase2_commodities.csv'
)

print(f"\n✅ FASE 2 COMPLETADA: {len(df2)} noticias")

# FASE 3: Macro Perú (Alta prioridad - 40 páginas)
print("\n" + "=" * 100)
print("FASE 3/6: MACRO_PERU")
print("=" * 100)

df3 = scraper.scrape_all_keywords(
    categories=['MACRO_PERU'],
    max_pages_per_keyword=40,
    output_file='data/raw/gestion_keywords/fase3_macro_peru.csv'
)

print(f"\n✅ FASE 3 COMPLETADA: {len(df3)} noticias")

# FASE 4: Sector Financiero (Media prioridad - 30 páginas)
print("\n" + "=" * 100)
print("FASE 4/6: SECTOR_FINANCIERO")
print("=" * 100)

df4 = scraper.scrape_all_keywords(
    categories=['SECTOR_FINANCIERO'],
    max_pages_per_keyword=30,
    output_file='data/raw/gestion_keywords/fase4_sector_financiero.csv'
)

print(f"\n✅ FASE 4 COMPLETADA: {len(df4)} noticias")

# FASE 5: Riesgo Político (Media prioridad - 20 páginas)
print("\n" + "=" * 100)
print("FASE 5/6: RIESGO_POLITICO")
print("=" * 100)

df5 = scraper.scrape_all_keywords(
    categories=['RIESGO_POLITICO'],
    max_pages_per_keyword=20,
    output_file='data/raw/gestion_keywords/fase5_riesgo_politico.csv'
)

print(f"\n✅ FASE 5 COMPLETADA: {len(df5)} noticias")

# FASE 6: Eventos Clave (Baja prioridad - 20 páginas)
print("\n" + "=" * 100)
print("FASE 6/6: EVENTOS_CLAVE")
print("=" * 100)

df6 = scraper.scrape_all_keywords(
    categories=['EVENTOS_CLAVE'],
    max_pages_per_keyword=20,
    output_file='data/raw/gestion_keywords/fase6_eventos_clave.csv'
)

print(f"\n✅ FASE 6 COMPLETADA: {len(df6)} noticias")

# RESUMEN FINAL
print("\n" + "=" * 100)
print("🎉 EXTRACCIÓN MASIVA COMPLETADA")
print("=" * 100)
print("")
print("📊 RESUMEN POR FASE:")
print(f"   Fase 1 (Empresas BAP): {len(df1)} noticias")
print(f"   Fase 2 (Commodities): {len(df2)} noticias")
print(f"   Fase 3 (Macro Perú): {len(df3)} noticias")
print(f"   Fase 4 (Sector Financiero): {len(df4)} noticias")
print(f"   Fase 5 (Riesgo Político): {len(df5)} noticias")
print(f"   Fase 6 (Eventos Clave): {len(df6)} noticias")
print("")

total_noticias = len(df1) + len(df2) + len(df3) + len(df4) + len(df5) + len(df6)
print(f"✅ TOTAL NOTICIAS EXTRAÍDAS: {total_noticias}")
print("")
print("📁 Archivos generados:")
print("   • data/raw/gestion_keywords/fase1_empresas_bap.csv")
print("   • data/raw/gestion_keywords/fase2_commodities.csv")
print("   • data/raw/gestion_keywords/fase3_macro_peru.csv")
print("   • data/raw/gestion_keywords/fase4_sector_financiero.csv")
print("   • data/raw/gestion_keywords/fase5_riesgo_politico.csv")
print("   • data/raw/gestion_keywords/fase6_eventos_clave.csv")
print("")
print("🎯 SIGUIENTE PASO:")
print("   1. Verificar rango de fechas obtenido")
print("   2. Unificar todos los CSVs")
print("   3. Clasificar con OpenRouter (Gemini)")
print("=" * 100)
