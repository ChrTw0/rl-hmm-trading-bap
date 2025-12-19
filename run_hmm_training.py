"""
Script wrapper para entrenar HMM
Ejecutar desde raíz: python run_hmm_training.py
"""
import sys
from pathlib import Path

# Agregar src/ al path
sys.path.insert(0, str(Path(__file__).parent))

# Ahora importar y ejecutar
from src.models.hmm_trainer import HMMTrainer

if __name__ == "__main__":
    print("=" * 80)
    print("🚀 ENTRENAMIENTO HMM")
    print("=" * 80)

    trainer = HMMTrainer(n_states=3, n_iter=100)
    trainer.run_full_training()

    print("\n✅ HMM entrenado y guardado exitosamente")
