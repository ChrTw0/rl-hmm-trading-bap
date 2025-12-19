"""
Script para ejecutar extracción de índices de mercado con Alpha Vantage
(Oro, VIX, S&P 500)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from dotenv import load_dotenv
from src.extractors.api.alphavantage_extractor import AlphaVantageExtractor

# Cargar variables de entorno
load_dotenv()

print("=" * 80)
print("🚀 EXTRACCIÓN - Índices de Mercado (Alpha Vantage)")
print("=" * 80)
print("")

# Crear extractor
try:
    extractor = AlphaVantageExtractor()
except ValueError as e:
    print(f"❌ Error: {e}")
    print("\n💡 Asegúrate de tener ALPHAVANTAGE_API_KEY en .env")
    exit(1)

# Fechas del proyecto BAP
start_date = '2019-12-12'
end_date = '2025-12-16'

print(f"📅 Período: {start_date} a {end_date}")
print(f"📊 Índices a extraer:")
print(f"   1. Oro - Gold Spot Price (XAUUSD)")
print(f"   2. S&P 500 Index (SPX)")
print(f"   3. VIX - Volatility Index (VIX)")
print("")
print("⏳ Nota: Tomará ~45 segundos (rate limiting entre requests)")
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
