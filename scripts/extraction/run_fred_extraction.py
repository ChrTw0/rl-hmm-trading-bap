"""
Script para ejecutar extracción de FRED (Cobre + Zinc)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from dotenv import load_dotenv
from src.extractors.api.fred_extractor import FREDExtractor
from datetime import datetime

# Cargar variables de entorno
load_dotenv()

print("=" * 80)
print("🚀 EXTRACCIÓN FRED - Commodities + Tasas de Interés")
print("=" * 80)
print("")

# Crear extractor
try:
    extractor = FREDExtractor()
except ValueError as e:
    print(f"❌ Error: {e}")
    print("\n💡 Asegúrate de tener FRED_API_KEY en .env")
    exit(1)

# Fechas del proyecto BAP
start_date = '2019-12-12'
end_date = '2025-12-16'

print(f"📅 Período: {start_date} a {end_date}")
print(f"📊 Series a extraer:")
print(f"   1. Precio Global del Cobre (PCOPPUSDM)")
print(f"   2. Precio Global del Zinc (PZINCUSDM)")
print(f"   3. Precio del Oro (GOLDAMGBD228NLBM)")
print(f"   4. Precio del Petróleo WTI (DCOILWTICO)")
print(f"   5. Fed Funds Rate (DFF)")
print(f"   6. US Treasury 10Y (DGS10)")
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
