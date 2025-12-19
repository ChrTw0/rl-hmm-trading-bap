"""
Compara Mejor Agente RL (Tuned) vs Baselines
==============================================

Compara el mejor agente encontrado en hyperparameter tuning (Higher_Gamma_0.99)
contra las 4 estrategias baseline para validar la mejora.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys
import os
import pickle

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from src.utils.logger import get_logger

# Importar clases necesarias
from src.models.rl_trading_agent import TradingEnvironment, QLearningAgent, TradingMetrics
from src.models.baseline_comparison import BaselineStrategies

# Configuración
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


def main():
    """Función principal"""
    logger = get_logger(__name__)

    logger.info("="*80)
    logger.info("COMPARACIÓN AGENTE RL OPTIMIZADO VS BASELINES")
    logger.info("="*80)

    # Cargar datos
    # Ruta desde raíz del proyecto (src/models -> raíz)
    project_root = Path(__file__).parent.parent.parent
    data_path = project_root / 'data' / 'processed' / 'hmm_dataset_with_states_corrected.csv'
    logger.info(f"\n📂 Cargando datos desde: {data_path}")

    df = pd.read_csv(data_path)
    df['fecha'] = pd.to_datetime(df['fecha'])
    logger.info(f"✅ Datos cargados: {df.shape[0]} registros × {df.shape[1]} columnas")

    # Dividir en train/test (70/30 para simplificar - entrenar en train, evaluar en test)
    n = len(df)
    train_size = int(n * 0.70)

    train_df = df.iloc[:train_size].copy()
    test_df = df.iloc[train_size:].copy()

    logger.info(f"\n📊 Split de datos:")
    logger.info(f"  Train: {len(train_df)} días ({len(train_df)/n*100:.1f}%)")
    logger.info(f"  Test: {len(test_df)} días ({len(test_df)/n*100:.1f}%)")

    # =========================================================================
    # ENTRENAR MEJOR AGENTE RL (OPTIMIZADO)
    # =========================================================================

    logger.info(f"\n{'='*80}")
    logger.info("🎯 ENTRENANDO AGENTE RL OPTIMIZADO")
    logger.info(f"{'='*80}")
    logger.info("\nConfiguración: Higher_Gamma_0.99")
    logger.info("  Episodes: 200")
    logger.info("  Learning Rate: 0.001")
    logger.info("  Gamma: 0.99 (énfasis en recompensas futuras)")
    logger.info("  Epsilon Decay: 0.995")

    # Crear y entrenar agente optimizado
    agent_optimized = QLearningAgent(
        n_actions=3,
        learning_rate=0.001,
        discount_factor=0.99,  # ⭐ CLAVE: Gamma alto
        epsilon=1.0,
        epsilon_min=0.01,
        epsilon_decay=0.995
    )

    train_env = TradingEnvironment(train_df)
    agent_optimized.train(train_env, n_episodes=200)

    # Evaluar en test set
    test_env_rl = TradingEnvironment(test_df)
    rl_result = agent_optimized.evaluate(test_env_rl)
    rl_portfolio = rl_result['portfolio_history']

    logger.info(f"\n✅ Agente RL Optimizado evaluado")

    # =========================================================================
    # EJECUTAR BASELINES
    # =========================================================================

    logger.info(f"\n{'='*80}")
    logger.info("📊 EJECUTANDO ESTRATEGIAS BASELINE")
    logger.info(f"{'='*80}")

    baseline_strat = BaselineStrategies(test_df, initial_capital=10000.0)

    # 1. Buy and Hold
    logger.info("\n1️⃣  Buy and Hold...")
    bh_result = baseline_strat.buy_and_hold()
    bh_portfolio = bh_result['portfolio_history']

    # 2. Random Strategy
    logger.info("2️⃣  Random Strategy...")
    random_result = baseline_strat.random_strategy(seed=42)
    random_portfolio = random_result['portfolio_history']

    # 3. Moving Average Crossover
    logger.info("3️⃣  Moving Average Crossover...")
    ma_result = baseline_strat.moving_average_crossover()
    ma_portfolio = ma_result['portfolio_history']

    # 4. HMM States Only
    logger.info("4️⃣  HMM States Only...")
    hmm_result = baseline_strat.hmm_states_only()
    hmm_portfolio = hmm_result['portfolio_history']

    # =========================================================================
    # CALCULAR MÉTRICAS
    # =========================================================================

    logger.info(f"\n{'='*80}")
    logger.info("📈 CALCULANDO MÉTRICAS")
    logger.info(f"{'='*80}")

    strategies = {
        'RL Optimized (gamma=0.99)': rl_portfolio,
        'Buy-and-Hold': bh_portfolio,
        'HMM States Only': hmm_portfolio,
        'MA Crossover': ma_portfolio,
        'Random': random_portfolio
    }

    results = []
    for name, portfolio in strategies.items():
        metrics = TradingMetrics.calculate_all_metrics(portfolio)

        results.append({
            'Strategy': name,
            'Total Return': metrics['Total Return'] * 100,
            'Sharpe Ratio': metrics['Sharpe Ratio'],
            'Sortino Ratio': metrics['Sortino Ratio'],
            'Max Drawdown': metrics['Maximum Drawdown'] * 100,
            'Calmar Ratio': metrics['Calmar Ratio'],
            'Win Rate': metrics['Win Rate'] * 100,
            'Final Value': metrics['Final Portfolio Value']
        })

        logger.info(f"\n{name}:")
        logger.info(f"  Total Return: {metrics['Total Return']*100:.2f}%")
        logger.info(f"  Sharpe Ratio: {metrics['Sharpe Ratio']:.2f}")
        logger.info(f"  Max Drawdown: {metrics['Maximum Drawdown']*100:.2f}%")
        logger.info(f"  Win Rate: {metrics['Win Rate']*100:.2f}%")

    # Crear DataFrame
    df_results = pd.DataFrame(results)
    df_results = df_results.sort_values('Sharpe Ratio', ascending=False)

    # =========================================================================
    # GUARDAR RESULTADOS
    # =========================================================================

    output_dir = Path('results/final_evaluation')
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / 'optimized_vs_baselines.csv'
    df_results.to_csv(csv_path, index=False)
    logger.info(f"\n✅ Resultados guardados en: {csv_path}")

    # =========================================================================
    # CREAR VISUALIZACIONES
    # =========================================================================

    logger.info(f"\n{'='*80}")
    logger.info("📊 CREANDO VISUALIZACIONES")
    logger.info(f"{'='*80}")

    # 1. Portfolio Evolution Comparison
    fig, ax = plt.subplots(figsize=(14, 8))

    dates = test_df['fecha'].values
    for name, portfolio in strategies.items():
        returns = [(v - 10000) / 10000 * 100 for v in portfolio]

        if name == 'RL Optimized (gamma=0.99)':
            ax.plot(dates, returns, label=name, linewidth=3, color='darkgreen', zorder=5)
        else:
            ax.plot(dates, returns, label=name, linewidth=1.5, alpha=0.7, linestyle='--')

    ax.set_xlabel('Fecha', fontsize=12)
    ax.set_ylabel('Retorno Acumulado (%)', fontsize=12)
    ax.set_title('Evolución de Portfolio: RL Optimizado vs Baselines (Test Set)', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.xticks(rotation=45)
    plt.tight_layout()

    path = output_dir / 'optimized_portfolio_evolution.png'
    plt.savefig(path, dpi=300, bbox_inches='tight')
    logger.info(f"✅ Visualización guardada: {path}")
    plt.close()

    # 2. Métricas Comparison (Bar charts)
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()

    metrics_to_plot = [
        ('Total Return', 'Total Return (%)', 'green'),
        ('Sharpe Ratio', 'Sharpe Ratio', 'blue'),
        ('Sortino Ratio', 'Sortino Ratio', 'purple'),
        ('Max Drawdown', 'Max Drawdown (%)', 'red'),
        ('Calmar Ratio', 'Calmar Ratio', 'orange'),
        ('Win Rate', 'Win Rate (%)', 'teal')
    ]

    for i, (metric, ylabel, color) in enumerate(metrics_to_plot):
        ax = axes[i]

        # Crear barras
        bars = ax.barh(df_results['Strategy'], df_results[metric], color=color, alpha=0.7)

        # Destacar RL Optimized
        rl_idx = df_results[df_results['Strategy'] == 'RL Optimized (gamma=0.99)'].index[0]
        bars[rl_idx].set_color('darkgreen')
        bars[rl_idx].set_alpha(1.0)
        bars[rl_idx].set_edgecolor('black')
        bars[rl_idx].set_linewidth(2)

        ax.set_xlabel(ylabel, fontsize=10)
        ax.set_title(f'{ylabel} por Estrategia', fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')

        # Agregar valores
        for j, (strat, val) in enumerate(zip(df_results['Strategy'], df_results[metric])):
            ax.text(val, j, f' {val:.2f}', va='center', fontsize=9)

    plt.tight_layout()
    path = output_dir / 'optimized_metrics_comparison.png'
    plt.savefig(path, dpi=300, bbox_inches='tight')
    logger.info(f"✅ Visualización guardada: {path}")
    plt.close()

    # 3. Ranking Heatmap
    fig, ax = plt.subplots(figsize=(12, 6))

    # Normalizar métricas (0-1 scale, donde 1 es mejor)
    heatmap_data = df_results.copy()

    # Para estas métricas, más alto es mejor
    for col in ['Total Return', 'Sharpe Ratio', 'Sortino Ratio', 'Calmar Ratio', 'Win Rate']:
        if col in heatmap_data.columns:
            heatmap_data[col] = (heatmap_data[col] - heatmap_data[col].min()) / (heatmap_data[col].max() - heatmap_data[col].min())

    # Para Max Drawdown, más bajo es mejor (invertir)
    if 'Max Drawdown' in heatmap_data.columns:
        heatmap_data['Max Drawdown'] = 1 - (heatmap_data['Max Drawdown'] - heatmap_data['Max Drawdown'].min()) / (heatmap_data['Max Drawdown'].max() - heatmap_data['Max Drawdown'].min())

    # Seleccionar columnas para heatmap
    heatmap_cols = ['Total Return', 'Sharpe Ratio', 'Sortino Ratio', 'Max Drawdown', 'Calmar Ratio', 'Win Rate']
    heatmap_matrix = heatmap_data[heatmap_cols].values

    sns.heatmap(
        heatmap_matrix,
        annot=True,
        fmt='.2f',
        cmap='RdYlGn',
        cbar_kws={'label': 'Performance Normalizada (0=worst, 1=best)'},
        xticklabels=heatmap_cols,
        yticklabels=heatmap_data['Strategy'],
        ax=ax,
        vmin=0,
        vmax=1
    )

    ax.set_title('Ranking Heatmap: RL Optimizado vs Baselines', fontsize=14, fontweight='bold')
    plt.tight_layout()

    path = output_dir / 'optimized_ranking_heatmap.png'
    plt.savefig(path, dpi=300, bbox_inches='tight')
    logger.info(f"✅ Visualización guardada: {path}")
    plt.close()

    # =========================================================================
    # RESUMEN FINAL
    # =========================================================================

    logger.info(f"\n{'='*80}")
    logger.info("🏆 RANKING FINAL")
    logger.info(f"{'='*80}")
    logger.info(f"\n{df_results.to_string(index=False)}")

    # Encontrar posición de RL Optimized
    rl_rank = df_results[df_results['Strategy'] == 'RL Optimized (gamma=0.99)'].index[0] + 1

    logger.info(f"\n{'='*80}")
    logger.info("📊 RESULTADO FINAL")
    logger.info(f"{'='*80}")
    logger.info(f"\n🎯 RL Optimizado (gamma=0.99) - Ranking: #{rl_rank}/5")

    rl_metrics = df_results[df_results['Strategy'] == 'RL Optimized (gamma=0.99)'].iloc[0]
    logger.info(f"\n  Sharpe Ratio: {rl_metrics['Sharpe Ratio']:.2f}")
    logger.info(f"  Total Return: {rl_metrics['Total Return']:.2f}%")
    logger.info(f"  Max Drawdown: {rl_metrics['Max Drawdown']:.2f}%")
    logger.info(f"  Win Rate: {rl_metrics['Win Rate']:.2f}%")

    # Comparar vs Buy-and-Hold
    bh_metrics = df_results[df_results['Strategy'] == 'Buy-and-Hold'].iloc[0]

    logger.info(f"\n🆚 vs Buy-and-Hold:")
    logger.info(f"  Sharpe: {rl_metrics['Sharpe Ratio']:.2f} vs {bh_metrics['Sharpe Ratio']:.2f} ({(rl_metrics['Sharpe Ratio']/bh_metrics['Sharpe Ratio']-1)*100:+.1f}%)")
    logger.info(f"  Return: {rl_metrics['Total Return']:.2f}% vs {bh_metrics['Total Return']:.2f}% ({rl_metrics['Total Return'] - bh_metrics['Total Return']:+.2f}pp)")
    logger.info(f"  Drawdown: {rl_metrics['Max Drawdown']:.2f}% vs {bh_metrics['Max Drawdown']:.2f}% ({rl_metrics['Max Drawdown'] - bh_metrics['Max Drawdown']:+.2f}pp)")

    logger.info(f"\n{'='*80}")
    logger.info("✅ COMPARACIÓN COMPLETADA")
    logger.info(f"{'='*80}")


if __name__ == "__main__":
    main()
