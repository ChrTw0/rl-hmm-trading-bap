"""
Script de búsqueda de series FRED para Perú y Cobre
"""
import sys
import os
from dotenv import load_dotenv

# Cargar variables de entorno
load_dotenv()

# Agregar al path
sys.path.append(os.path.dirname(__file__))
from extractors.api.fred_extractor import FREDExtractor

# Crear extractor
extractor = FREDExtractor()

print("\n" + "=" * 100)
print("🔍 BÚSQUEDA DE SERIES EN FRED")
print("=" * 100)

# Búsqueda 1: Perú (riesgo país, bonos, economía)
print("\n📊 BÚSQUEDA 1: Series de Perú (Riesgo País)")
extractor.search_series("Peru interest rate", limit=20)

print("\n\n")

# Búsqueda 2: Cobre
print("📊 BÚSQUEDA 2: Series de Cobre (Commodities)")
extractor.search_series("copper price", limit=10)

print("\n\n")

# Búsqueda 3: EMBI
print("📊 BÚSQUEDA 3: EMBI Spreads")
extractor.search_series("EMBI", limit=10)

print("\n\n")

# Búsqueda 4: Sovereign spreads Latin America
print("📊 BÚSQUEDA 4: Sovereign Risk Latin America")
extractor.search_series("sovereign spread latin", limit=10)
