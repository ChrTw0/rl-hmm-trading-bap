"""
Configuración central del proyecto
"""
import os
from dotenv import load_dotenv

# Cargar variables de entorno
load_dotenv('config/credentials.env')

# API Keys
FINNHUB_API_KEY = os.getenv('FINNHUB_API_KEY', None)
NEWSAPI_KEY = os.getenv('NEWSAPI_KEY', None)
GEMINI_API_KEY = os.getenv('GEMINI_API_KEY', None)

# Configuración de scraping
HEADLESS_MODE = True
RATE_LIMIT_DELAY = 2  # segundos entre requests

# Paths
DATA_DIR = 'data'
RAW_DATA_DIR = f'{DATA_DIR}/raw'
PROCESSED_DATA_DIR = f'{DATA_DIR}/processed'
LOG_DIR = 'logs'

# Fechas
START_DATE = '2020-01-01'
END_DATE = '2025-12-16'
