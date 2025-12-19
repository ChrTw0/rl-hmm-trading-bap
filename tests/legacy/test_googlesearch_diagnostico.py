"""
Diagnóstico básico de googlesearch-python
Prueba si la librería funciona en absoluto
"""
print("=" * 100)
print("🔬 DIAGNÓSTICO - googlesearch-python")
print("=" * 100)
print("")

# Test 1: Importar librería
print("Test 1: Importando librería...")
try:
    from googlesearch import search
    print("  ✅ Librería importada correctamente")
except Exception as e:
    print(f"  ❌ Error importando: {e}")
    exit(1)

print("")

# Test 2: Búsqueda SUPER simple (sin site:, sin filtros)
print("Test 2: Búsqueda simple - 'python programming'")
print("  (Esto debería funcionar si la librería está OK)")
print("")

try:
    count = 0
    print("  Resultados:")
    for url in search("python programming", num_results=5, lang='en', sleep_interval=1):
        count += 1
        print(f"    {count}. {url}")

    if count > 0:
        print(f"\n  ✅ ÉXITO - La librería funciona ({count} resultados)")
    else:
        print("\n  ⚠️ No se encontraron resultados")
except Exception as e:
    print(f"\n  ❌ Error: {e}")
    import traceback
    traceback.print_exc()

print("")
print("-" * 100)
print("")

# Test 3: Búsqueda con site: (sin fechas)
print("Test 3: Búsqueda con site: - 'site:gestion.pe economia'")
print("")

try:
    count = 0
    print("  Resultados:")
    for url in search("site:gestion.pe economia", num_results=5, lang='es', sleep_interval=2):
        count += 1
        print(f"    {count}. {url}")

    if count > 0:
        print(f"\n  ✅ ÉXITO - site: funciona ({count} resultados)")
    else:
        print("\n  ⚠️ No se encontraron resultados")
        print("  Posible causa: Google no indexa bien gestion.pe")
except Exception as e:
    print(f"\n  ❌ Error: {e}")
    import traceback
    traceback.print_exc()

print("")
print("=" * 100)
print("CONCLUSIÓN:")
print("")
print("Si Test 2 funcionó pero Test 3 no:")
print("  → La librería está OK, pero Google no devuelve resultados de gestion.pe")
print("")
print("Si ambos funcionaron:")
print("  → El problema son los operadores de fecha (after:/before:)")
print("")
print("Si ninguno funcionó:")
print("  → Problema con la librería o con tu conexión a Google")
print("=" * 100)
