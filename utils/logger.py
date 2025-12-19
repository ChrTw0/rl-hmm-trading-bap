"""
Sistema de logging centralizado
"""
from loguru import logger
import sys
from pathlib import Path

# Configurar logger
LOG_DIR = Path('logs')
LOG_DIR.mkdir(exist_ok=True)

logger.remove()  # Remover handler por defecto

# Console handler (solo INFO+)
logger.add(
    sys.stdout,
    format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan> - <level>{message}</level>",
    level="INFO"
)

# File handler (todo)
logger.add(
    LOG_DIR / "extraccion_{time:YYYY-MM-DD}.log",
    rotation="1 day",
    retention="30 days",
    level="DEBUG",
    format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name} - {message}"
)

def get_logger(name: str):
    """
    Retorna logger con nombre específico
    """
    return logger.bind(name=name)
