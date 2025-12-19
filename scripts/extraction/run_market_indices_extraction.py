"""
Script para ejecutar extracción de índices de mercado (Oro, VIX, S&P 500)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.extractors.api.market_indices_extractor import MarketIndicesExtractor

print("=" * 80)
print("🚀 EXTRACCIÓN - Índices de Mercado (Oro, VIX, S&P 500)")
print("=" * 80)
print("")

# Crear extractor
extractor = MarketIndicesExtractor()

# Fechas del proyecto BAP
start_date = '2019-12-12'
end_date = '2025-12-16'

print(f"📅 Período: {start_date} a {end_date}")
print(f"📊 Índices a extraer:")
print(f"   1. Oro - Gold Futures (GC=F)")
print(f"   2. VIX - CBOE Volatility Index (^VIX)")
print(f"   3. S&P 500 Index (^GSPC)")
print("")

# Extraer
df = extractor.extract_all(
    start_date=start_date,
    end_date=end_date
)

if not df.empty:
    print("\n" + "=" * 80)
    print("✅ EXTRACCIÓN EXITOSA")
    print("=" * 80)
    print(f"\n📊 Muestra de datos (últimos 10 registros):")
    print(df.tail(10).to_string())
    print(f"\n📈 Shape: {df.shape}")
    print(f"📋 Columnas: {df.columns.tolist()}")
else:
    print("\n❌ ERROR: No se pudieron extraer datos")
