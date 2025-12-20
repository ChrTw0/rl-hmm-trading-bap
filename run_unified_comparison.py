"""
Script wrapper para comparación unificada de 10 modelos
Ejecutar desde raíz: python run_unified_comparison.py
"""
import sys
from pathlib import Path

# Agregar src/ al path
sys.path.insert(0, str(Path(__file__).parent))

from src.models.unified_model_comparison import UnifiedModelComparison

if __name__ == "__main__":
    print("=" * 100)
    print("🚀 COMPARACIÓN UNIFICADA - MODELOS DE PREDICCIÓN DE ESTADO")
    print("=" * 100)
    print("\nEste script comparará modelos diferentes:")
    print("  1. HMM Gaussian (re-entrenado)")
    print("  2. Random Forest")
    print("  3. XGBoost")
    print("  4. K-Means Clustering")
    print("  5. Gaussian Mixture Model")
    print("  6. SVM (RBF kernel)")
    print("  7. Logistic Regression")
    print("  8. Decision Tree")
    print("  9. HMM Multinomial")
    print(" 10. LSTM (MLP simplificado)")
    print("\nTodos usan el mismo RL Agent (Q-Learning) para decisiones de trading.")
    print("\n⏱️ Tiempo estimado: 10-15 minutos")
    print("=" * 100)

    # Preguntar si incluir modelo optimizado
    print("\n¿Incluir HMM_Optimized (modelo #11 - pre-entrenado del pipeline)?")
    print("  Este es el modelo HMM oficial entrenado con run_hmm_training.py")
    include_opt = input("Incluir HMM_Optimized? (s/n): ")
    include_optimized = include_opt.lower() == 's'

    n_models = 11 if include_optimized else 10

    print(f"\n{'=' * 100}")
    print(f"Se compararán {n_models} modelos")
    print("=" * 100)

    respuesta = input("\n¿Continuar? (s/n): ")
    if respuesta.lower() != 's':
        print("\n❌ Comparación cancelada")
        sys.exit(0)

    # Crear comparador
    comparator = UnifiedModelComparison()

    # Ejecutar comparación completa
    # n_episodes=100 para rapidez (puedes aumentar a 200 para mejor performance)
    df_results = comparator.run_full_comparison(
        n_episodes=100,
        gamma=0.99,
        include_optimized=include_optimized
    )

    print("\n" + "=" * 100)
    print("✅ COMPARACIÓN COMPLETADA EXITOSAMENTE")
    print("=" * 100)
    print(f"\n🏆 MODELO GANADOR: {df_results.iloc[0]['Model']}")
    print(f"   📊 Sharpe Ratio:  {df_results.iloc[0]['Sharpe Ratio']:.4f}")
    print(f"   💰 Total Return:  {df_results.iloc[0]['Total Return']:.2%}")
    print(f"   📉 Max Drawdown:  {df_results.iloc[0]['Max Drawdown']:.2%}")
    print(f"\n📂 Resultados guardados en: results/unified_comparison/")
    print("   - comparison_metrics_10_models.csv")
    print("   - sharpe_ratio_comparison.png")
    print("   - return_vs_risk.png")
    print("   - portfolio_evolution_top5.png")
    print("   - metrics_heatmap.png")
    print("   - all_results.pkl")
    print()
