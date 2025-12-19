"""
Script de prueba simple para diagnosticar el problema con yfinance
"""
import sys

print("=== TEST DE YFINANCE ===\n")

# 1. Verificar curl_cffi
print("1. Verificando curl_cffi...")
try:
    from curl_cffi import requests as cureq
    print("   ✅ curl_cffi instalado")
    CURL_OK = True
except ImportError as e:
    print(f"   ❌ curl_cffi NO instalado: {e}")
    CURL_OK = False

# 2. Verificar yfinance
print("\n2. Verificando yfinance...")
try:
    import yfinance as yf
    print(f"   ✅ yfinance versión: {yf.__version__}")
except Exception as e:
    print(f"   ❌ Error: {e}")
    sys.exit(1)

# 3. Probar descarga simple (método tradicional)
print("\n3. Probando descarga tradicional (AAPL)...")
try:
    data = yf.download("AAPL", start="2024-01-01", end="2024-01-10", progress=False)
    if not data.empty:
        print(f"   ✅ Descarga exitosa: {len(data)} registros")
        print(f"   Primeros precios: {data['Close'].head(3).tolist()}")
    else:
        print("   ⚠️ DataFrame vacío")
except Exception as e:
    print(f"   ❌ Error: {e}")

# 4. Probar con curl_cffi session
if CURL_OK:
    print("\n4. Probando con curl_cffi session (BAP)...")
    try:
        session = cureq.Session(impersonate="chrome")
        ticker = yf.Ticker("BAP", session=session)
        data = ticker.history(start="2024-01-01", end="2024-01-10")

        if not data.empty:
            print(f"   ✅ Descarga exitosa: {len(data)} registros")
            print(f"   Primeros precios: {data['Close'].head(3).tolist()}")
        else:
            print("   ⚠️ DataFrame vacío")
    except Exception as e:
        print(f"   ❌ Error: {e}")

# 5. Probar ticker.info para ver si el ticker existe
print("\n5. Verificando metadata del ticker BAP...")
try:
    if CURL_OK:
        session = cureq.Session(impersonate="chrome")
        ticker = yf.Ticker("BAP", session=session)
    else:
        ticker = yf.Ticker("BAP")

    info = ticker.info

    if info:
        print(f"   ✅ Ticker encontrado:")
        print(f"      - Nombre: {info.get('longName', 'N/A')}")
        print(f"      - Exchange: {info.get('exchange', 'N/A')}")
        print(f"      - Precio actual: {info.get('currentPrice', 'N/A')}")
    else:
        print("   ⚠️ No se pudo obtener info")

except Exception as e:
    print(f"   ❌ Error: {e}")

print("\n=== FIN DEL TEST ===")
