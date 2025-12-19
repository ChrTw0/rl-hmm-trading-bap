"""
Script de recuperación: Genera CSV final desde checkpoint
"""
import json
import pandas as pd
from pathlib import Path

# Cargar checkpoint
checkpoint_file = "data/processed/gestion_unified_classified_checkpoint.json"
print(f"📂 Cargando checkpoint: {checkpoint_file}")

with open(checkpoint_file, 'r', encoding='utf-8') as f:
    checkpoint_data = json.load(f)

print(f"✅ Checkpoint cargado")
print(f"   Batches completados: {checkpoint_data['batches_procesados']}/{checkpoint_data['total_batches']}")
print(f"   Timestamp: {checkpoint_data['timestamp']}")
print("")

# Convertir a DataFrames
all_batches = [pd.DataFrame(batch) for batch in checkpoint_data['batches']]
df_clasificaciones = pd.concat(all_batches, ignore_index=True)

print(f"📊 Total de registros en checkpoint: {len(df_clasificaciones)}")
print(f"📋 Columnas disponibles: {df_clasificaciones.columns.tolist()}")
print("")

# Mostrar muestra
print("📄 Muestra de datos:")
print(df_clasificaciones.head())
print("")

# Cargar datos originales para merge
input_file = "data/raw/gestion_keywords/gestion_unified_all.csv"
print(f"📂 Cargando datos originales: {input_file}")
df_all = pd.read_csv(input_file)
df_all['id_original'] = range(len(df_all))

print(f"📊 Total noticias originales: {len(df_all)}")
print("")

# Merge con datos originales
df_filtered = df_all.merge(
    df_clasificaciones,
    left_on='id_original',
    right_on='id_noticia',
    how='inner'
)

print(f"✅ Merge completado: {len(df_filtered)} noticias con clasificación")
print("")

# Guardar CSV final
output_file = "data/processed/gestion_unified_classified.csv"
df_filtered.to_csv(output_file, index=False, encoding='utf-8')

print(f"💾 Guardado: {output_file}")
print(f"✅ RECUPERACIÓN EXITOSA")
print("")

# Estadísticas
print("=" * 80)
print("📊 ESTADÍSTICAS FINALES")
print("=" * 80)
print(f"Total noticias procesadas: {len(df_all)}")
print(f"Noticias relevantes: {len(df_filtered)}")
print(f"Tasa de filtrado: {(len(df_filtered)/len(df_all))*100:.1f}%")
print("")

# Distribución por relevancia
if 'relevancia' in df_filtered.columns:
    print("📊 Distribución por relevancia:")
    for rel in sorted(df_filtered['relevancia'].unique()):
        count = len(df_filtered[df_filtered['relevancia'] == rel])
        pct = (count / len(df_filtered)) * 100
        print(f"   • {rel:.1f}/10: {count} ({pct:.1f}%)")
    print("")

# Distribución por subsidiaria afectada
if 'subsidiaria_afectada' in df_filtered.columns:
    print("📊 Distribución por subsidiaria:")
    for sub in df_filtered['subsidiaria_afectada'].value_counts().head(10).items():
        count = sub[1]
        pct = (count / len(df_filtered)) * 100
        print(f"   • {sub[0]}: {count} ({pct:.1f}%)")
    print("")

# Distribución por sentiment
if 'sentiment' in df_filtered.columns:
    print("📊 Sentiment:")
    positive = len(df_filtered[df_filtered['sentiment'] > 0])
    negative = len(df_filtered[df_filtered['sentiment'] < 0])
    neutral = len(df_filtered[df_filtered['sentiment'] == 0])
    print(f"   • Positivo: {positive} ({(positive/len(df_filtered))*100:.1f}%)")
    print(f"   • Negativo: {negative} ({(negative/len(df_filtered))*100:.1f}%)")
    print(f"   • Neutral: {neutral} ({(neutral/len(df_filtered))*100:.1f}%)")
