"""
Script wrapper para re-etiquetar estados HMM
Ejecutar desde raíz: python run_relabel_states.py
"""
import sys
from pathlib import Path

# Agregar src/ al path
sys.path.insert(0, str(Path(__file__).parent))

# Ahora importar y ejecutar
from src.models.relabel_hmm_states import StateRelabeler

if __name__ == "__main__":
    print("=" * 80)
    print("🚀 RE-ETIQUETADO DE ESTADOS HMM")
    print("=" * 80)

    relabeler = StateRelabeler()
    relabeler.run_full_relabeling()

    print("\n✅ Estados HMM re-etiquetados exitosamente")
