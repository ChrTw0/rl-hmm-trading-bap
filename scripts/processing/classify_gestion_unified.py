"""
Clasificar noticias unificadas de Gestión.pe con OpenRouter
Usa el mismo clasificador que funcionó antes
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.processing.gemini_news_classifier import GeminiNewsClassifier

print("=" * 100)
print("🚀 CLASIFICACIÓN DE NOTICIAS - Gestión.pe Unified")
print("=" * 100)
print("")

# Archivo de entrada
input_file = 'data/raw/gestion_keywords/gestion_unified_all.csv'

# Archivo de salida
output_file = 'data/processed/gestion_unified_classified.csv'

print(f"📂 Input: {input_file}")
print(f"💾 Output: {output_file}")
print("")

# Estadísticas previas
import pandas as pd
df = pd.read_csv(input_file)
print(f"📊 Total noticias a clasificar: {len(df)}")
print(f"📦 Batch size: 90")
print(f"📊 Total batches: {(len(df) // 90) + 1}")
print("")

# Estimación de tiempo
total_batches = (len(df) // 90) + 1
tiempo_estimado_min = (total_batches * 2) / 60  # 2 seg por batch aprox
print(f"⏱️ Tiempo estimado: {tiempo_estimado_min:.1f} horas")
print("")

print("💡 NOTA: El proceso tiene checkpoints automáticos.")
print("   Si se interrumpe, puedes reanudar ejecutando este script nuevamente.")
print("")

respuesta = input("¿Continuar con la clasificación? (s/n): ")

if respuesta.lower() != 's':
    print("\n❌ Clasificación cancelada")
    exit()

print("\n" + "=" * 100)
print("🚀 INICIANDO CLASIFICACIÓN")
print("=" * 100)
print("")

# Crear clasificador
try:
    classifier = GeminiNewsClassifier()
except ValueError as e:
    print(f"❌ Error: {e}")
    print("\n💡 Asegúrate de tener OPENROUTER_API_KEY en .env")
    exit(1)

# Clasificar
df_result = classifier.classify_all(
    input_csvs=[input_file],
    output_file=output_file,
    batch_size=90
)

if not df_result.empty:
    print("\n" + "=" * 100)
    print("✅ CLASIFICACIÓN COMPLETADA")
    print("=" * 100)
    print(f"\n📊 Noticias originales: {len(df)}")
    print(f"📊 Noticias relevantes (>= 6): {len(df_result)}")
    print(f"📊 Tasa de filtrado: {(len(df_result)/len(df))*100:.1f}%")
    print(f"\n💾 Archivo guardado: {output_file}")
else:
    print("\n❌ ERROR EN CLASIFICACIÓN")
