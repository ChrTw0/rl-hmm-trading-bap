"""
Verificar rangos de fechas y unificar CSVs de Gestión.pe
"""
import pandas as pd
from pathlib import Path
from datetime import datetime
import re

print("=" * 100)
print("📊 VERIFICACIÓN Y UNIFICACIÓN - Gestión.pe Keywords")
print("=" * 100)
print("")

# Archivos a procesar
input_dir = Path('data/raw/gestion_keywords')
files = [
    'fase1_empresas_bap.csv',
    'fase2_commodities.csv',
    'fase3_macro_peru.csv',
    'fase4_sector_financiero.csv',
    'fase5_riesgo_politico.csv',
    'fase6_eventos_clave.csv'
]

all_dfs = []

print("📂 PASO 1: Cargar y analizar archivos")
print("")

for file in files:
    file_path = input_dir / file
    if file_path.exists():
        df = pd.read_csv(file_path)
        all_dfs.append(df)

        print(f"  {file}:")
        print(f"    • Noticias: {len(df)}")

        # Analizar fechas
        if 'fecha' in df.columns and not df['fecha'].isna().all():
            # Extraer año de las fechas (formato: DD/MM/YYYY_HH:MM)
            fechas_sample = df['fecha'].dropna().head(100)
            años = []
            for fecha in fechas_sample:
                match = re.search(r'/(\d{4})_', str(fecha))
                if match:
                    años.append(int(match.group(1)))

            if años:
                print(f"    • Rango aprox: {min(años)} - {max(años)}")

        print("")
    else:
        print(f"  ⚠️ No encontrado: {file}")
        print("")

# PASO 2: Unificar
print("=" * 100)
print("📊 PASO 2: Unificar archivos")
print("=" * 100)
print("")

df_unified = pd.concat(all_dfs, ignore_index=True)
print(f"Total noticias antes de eliminar duplicados: {len(df_unified)}")

# Eliminar duplicados por URL
df_unified = df_unified.drop_duplicates(subset=['url'], keep='first')
print(f"Total noticias después de eliminar duplicados: {len(df_unified)}")
print("")

# PASO 3: Análisis de fechas detallado
print("=" * 100)
print("📊 PASO 3: Análisis de fechas")
print("=" * 100)
print("")

# Parsear fechas
def parse_fecha(fecha_str):
    """Extrae año-mes-día de formato DD/MM/YYYY_HH:MM"""
    try:
        match = re.search(r'(\d{2})/(\d{2})/(\d{4})', str(fecha_str))
        if match:
            dia, mes, año = match.groups()
            return f"{año}-{mes}-{dia}"
    except:
        pass
    return None

df_unified['fecha_parsed'] = df_unified['fecha'].apply(parse_fecha)

# Filtrar fechas válidas
df_con_fecha = df_unified[df_unified['fecha_parsed'].notna()].copy()
print(f"Noticias con fecha válida: {len(df_con_fecha)}")

if len(df_con_fecha) > 0:
    # Estadísticas por año
    df_con_fecha['año'] = df_con_fecha['fecha_parsed'].str[:4]

    print("\n📊 Distribución por año:")
    for año, count in df_con_fecha['año'].value_counts().sort_index().items():
        pct = (count / len(df_con_fecha)) * 100
        print(f"   • {año}: {count} noticias ({pct:.1f}%)")

    print(f"\n📅 Rango temporal:")
    print(f"   Fecha más antigua: {df_con_fecha['fecha_parsed'].min()}")
    print(f"   Fecha más reciente: {df_con_fecha['fecha_parsed'].max()}")

print("")

# PASO 4: Distribución por keyword
print("=" * 100)
print("📊 PASO 4: Distribución por keyword (Top 20)")
print("=" * 100)
print("")

if 'keyword' in df_unified.columns:
    top_keywords = df_unified['keyword'].value_counts().head(20)
    for keyword, count in top_keywords.items():
        pct = (count / len(df_unified)) * 100
        print(f"   • {keyword}: {count} ({pct:.1f}%)")

print("")

# PASO 5: Guardar archivo unificado
print("=" * 100)
print("💾 PASO 5: Guardar archivo unificado")
print("=" * 100)
print("")

output_file = 'data/raw/gestion_keywords/gestion_unified_all.csv'
df_unified.to_csv(output_file, index=False, encoding='utf-8')

print(f"✅ Archivo guardado: {output_file}")
print(f"📊 Total noticias únicas: {len(df_unified)}")
print("")

# Muestra de datos
print("=" * 100)
print("📄 MUESTRA DE DATOS (10 noticias más recientes)")
print("=" * 100)
print("")

if len(df_con_fecha) > 0:
    df_sample = df_con_fecha.sort_values('fecha_parsed', ascending=False).head(10)
    print(df_sample[['fecha_parsed', 'keyword', 'titulo']].to_string())
else:
    print(df_unified[['fecha', 'keyword', 'titulo']].head(10).to_string())

print("")
print("=" * 100)
print("✅ VERIFICACIÓN COMPLETADA")
print("=" * 100)
print("")
print("🎯 PRÓXIMO PASO:")
print("   Clasificar con OpenRouter: python classify_gestion_unified.py")
print("=" * 100)
