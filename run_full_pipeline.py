"""
Script para ejecutar el pipeline completo de RL+HMM
Ejecutar desde raíz: python run_full_pipeline.py
"""
import sys
from pathlib import Path
import runpy

# Agregar src/ al path
sys.path.insert(0, str(Path(__file__).parent))

from src.models.hmm_trainer import HMMTrainer
from src.models.relabel_hmm_states import StateRelabeler

def main():
    print("=" * 100)
    print("🚀 PIPELINE COMPLETO - RL+HMM TRADING SYSTEM")
    print("=" * 100)
    print("\nEste script ejecutará:")
    print("  1. Entrenamiento HMM (3 estados)")
    print("  2. Re-etiquetado de estados")
    print("  3. Comparación de baselines")
    print("  4. Hyperparameter tuning (10 configs, ~25 min)")
    print("  5. Evaluación final")
    print("\n⏱️ Tiempo total estimado: 30-40 minutos")
    print("=" * 100)

    respuesta = input("\n¿Continuar? (s/n): ")
    if respuesta.lower() != 's':
        print("\n❌ Pipeline cancelado")
        return

    # =========================================================================
    # FASE 1: ENTRENAR HMM
    # =========================================================================
    print("\n" + "=" * 100)
    print("FASE 1/5: ENTRENAMIENTO HMM")
    print("=" * 100)

    trainer = HMMTrainer(n_states=3, n_iter=100)
    trainer.run_full_training()
    print("\n✅ Fase 1 completada")

    # =========================================================================
    # FASE 2: RE-ETIQUETAR ESTADOS
    # =========================================================================
    print("\n" + "=" * 100)
    print("FASE 2/5: RE-ETIQUETADO DE ESTADOS")
    print("=" * 100)

    relabeler = StateRelabeler()
    relabeler.run_full_relabeling()
    print("\n✅ Fase 2 completada")

    # =========================================================================
    # FASE 3: COMPARACIÓN BASELINES
    # =========================================================================
    print("\n" + "=" * 100)
    print("FASE 3/5: COMPARACIÓN BASELINES")
    print("=" * 100)

    runpy.run_path("src/models/baseline_comparison.py", run_name="__main__")
    print("\n✅ Fase 3 completada")

    # =========================================================================
    # FASE 4: HYPERPARAMETER TUNING
    # =========================================================================
    print("\n" + "=" * 100)
    print("FASE 4/5: HYPERPARAMETER TUNING")
    print("=" * 100)
    print("⚠️ Esta fase tomará ~25 minutos (10 configuraciones)")

    respuesta = input("\n¿Ejecutar tuning? (s/n): ")
    if respuesta.lower() == 's':
        runpy.run_path("src/models/hyperparameter_tuning.py", run_name="__main__")
        print("\n✅ Fase 4 completada")
    else:
        print("\n⏭️ Fase 4 omitida")

    # =========================================================================
    # FASE 5: EVALUACIÓN FINAL
    # =========================================================================
    print("\n" + "=" * 100)
    print("FASE 5/5: EVALUACIÓN FINAL")
    print("=" * 100)

    runpy.run_path("src/models/compare_best_vs_baselines.py", run_name="__main__")
    print("\n✅ Fase 5 completada")

    # =========================================================================
    # COMPLETADO
    # =========================================================================
    print("\n" + "=" * 100)
    print("🎉 PIPELINE COMPLETADO EXITOSAMENTE")
    print("=" * 100)
    print("\n📊 Resultados guardados en:")
    print("  - results/hmm/")
    print("  - results/baseline_comparison/")
    print("  - results/hyperparameter_tuning/")
    print("  - results/final_evaluation/")
    print("\n✅ Revisa los archivos .png y .csv para ver los resultados")

if __name__ == "__main__":
    main()
