"""
Script wrapper para hyperparameter tuning
Ejecutar desde raíz: python run_hyperparameter_tuning.py
"""
import sys
from pathlib import Path
import runpy

# Agregar src/ al path
sys.path.insert(0, str(Path(__file__).parent))

# Ahora ejecutar el script original con runpy
if __name__ == "__main__":
    runpy.run_path("src/models/hyperparameter_tuning.py", run_name="__main__")
