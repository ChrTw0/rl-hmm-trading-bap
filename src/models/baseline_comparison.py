"""
Comparación de Estrategias: RL+HMM vs Baselines
===============================================

Compara el agente RL+HMM contra estrategias baseline:
1. Buy-and-Hold (comprar y mantener)
2. Random (acciones aleatorias)
3. Moving Average Crossover (SMA 20/50)
4. HMM States Only (sin RL, solo estados HMM)

Métricas:
- Total Return
- Sharpe Ratio
- Sortino Ratio
- Maximum Drawdown
- Calmar Ratio
- Win Rate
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
from models.rl_trading_agent import TradingEnvironment, QLearningAgent, TradingMetrics

# Configuración
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


class BaselineStrategies:
    """Estrategias baseline para comparación"""

    def __init__(self, df: pd.DataFrame, initial_capital: float = 10000.0):
        self.logger = get_logger("BaselineStrategies")
        self.df = df.reset_index(drop=True)
        self.initial_capital = initial_capital
        self.transaction_cost = 0.001

    def buy_and_hold(self) -> dict:
        """
        Estrategia Buy-and-Hold
        Compra al inicio y mantiene hasta el final
        """
        self.logger.info("\n📊 Ejecutando: Buy-and-Hold")

        # Comprar al inicio
        initial_price = self.df.iloc[0]['bap_close']
        shares = self.initial_capital / (initial_price * (1 + self.transaction_cost))

        # Calcular portfolio value cada día
        portfolio_values = []
        for idx, row in self.df.iterrows():
            current_price = row['bap_close']
            portfolio_value = shares * current_price
            portfolio_values.append(portfolio_value)

        # Vender al final (para calcular valor final con costos)
        final_price = self.df.iloc[-1]['bap_close']
        final_value = shares * final_price * (1 - self.transaction_cost)

        self.logger.info(f"   • Capital inicial: ${self.initial_capital:,.2f}")
        self.logger.info(f"   • Capital final:   ${final_value:,.2f}")
        self.logger.info(f"   • Return:          {(final_value/self.initial_capital - 1)*100:.2f}%")

        return {
            'portfolio_history': portfolio_values,
            'action_history': [1] * len(self.df),  # Siempre long
            'final_value': final_value
        }

    def random_strategy(self, seed: int = 42) -> dict:
        """
        Estrategia Random
        Toma acciones aleatorias (Hold, Buy, Sell)
        """
        self.logger.info("\n📊 Ejecutando: Random Strategy")

        np.random.seed(seed)

        capital = self.initial_capital
        shares = 0
        position = 0  # 0 = cash, 1 = long
        portfolio_values = [self.initial_capital]
        actions = []

        for idx, row in self.df.iterrows():
            if idx == 0:
                continue

            current_price = row['bap_close']

            # Acción aleatoria: 0=Hold, 1=Buy, 2=Sell
            action = np.random.randint(0, 3)

            # Ejecutar acción
            if action == 1 and position == 0:  # Buy
                shares = capital / (current_price * (1 + self.transaction_cost))
                capital = 0
                position = 1

            elif action == 2 and position == 1:  # Sell
                capital = shares * current_price * (1 - self.transaction_cost)
                shares = 0
                position = 0

            # Calcular portfolio value
            if position == 1:
                portfolio_value = shares * current_price
            else:
                portfolio_value = capital

            portfolio_values.append(portfolio_value)
            actions.append(action)

        final_value = portfolio_values[-1]

        self.logger.info(f"   • Capital inicial: ${self.initial_capital:,.2f}")
        self.logger.info(f"   • Capital final:   ${final_value:,.2f}")
        self.logger.info(f"   • Return:          {(final_value/self.initial_capital - 1)*100:.2f}%")

        return {
            'portfolio_history': portfolio_values,
            'action_history': actions,
            'final_value': final_value
        }

    def moving_average_crossover(self, short_window: int = 20, long_window: int = 50) -> dict:
        """
        Estrategia Moving Average Crossover
        Compra cuando SMA corta cruza por encima de SMA larga
        Vende cuando SMA corta cruza por debajo de SMA larga
        """
        self.logger.info(f"\n📊 Ejecutando: MA Crossover (SMA{short_window}/{long_window})")

        # Calcular SMAs
        self.df['sma_short'] = self.df['bap_close'].rolling(window=short_window).mean()
        self.df['sma_long'] = self.df['bap_close'].rolling(window=long_window).mean()

        capital = self.initial_capital
        shares = 0
        position = 0
        portfolio_values = [self.initial_capital]
        actions = []

        for idx, row in self.df.iterrows():
            if idx == 0:
                continue

            current_price = row['bap_close']
            sma_short = row['sma_short']
            sma_long = row['sma_long']

            # Skip si no tenemos suficientes datos para SMAs
            if pd.isna(sma_short) or pd.isna(sma_long):
                portfolio_values.append(portfolio_values[-1])
                actions.append(0)
                continue

            # Señal de compra: SMA corta > SMA larga
            if sma_short > sma_long and position == 0:
                shares = capital / (current_price * (1 + self.transaction_cost))
                capital = 0
                position = 1
                action = 1

            # Señal de venta: SMA corta < SMA larga
            elif sma_short < sma_long and position == 1:
                capital = shares * current_price * (1 - self.transaction_cost)
                shares = 0
                position = 0
                action = 2

            else:
                action = 0  # Hold

            # Calcular portfolio value
            if position == 1:
                portfolio_value = shares * current_price
            else:
                portfolio_value = capital

            portfolio_values.append(portfolio_value)
            actions.append(action)

        final_value = portfolio_values[-1]

        self.logger.info(f"   • Capital inicial: ${self.initial_capital:,.2f}")
        self.logger.info(f"   • Capital final:   ${final_value:,.2f}")
        self.logger.info(f"   • Return:          {(final_value/self.initial_capital - 1)*100:.2f}%")

        return {
            'portfolio_history': portfolio_values,
            'action_history': actions,
            'final_value': final_value
        }

    def hmm_states_only(self) -> dict:
        """
        Estrategia HMM States Only (sin RL)
        Regla simple:
        - Bullish → Buy (long)
        - Sideways → Hold
        - Bearish → Sell (cash)
        """
        self.logger.info("\n📊 Ejecutando: HMM States Only")

        capital = self.initial_capital
        shares = 0
        position = 0
        portfolio_values = [self.initial_capital]
        actions = []

        for idx, row in self.df.iterrows():
            if idx == 0:
                continue

            current_price = row['bap_close']
            hmm_state = row['hmm_state']

            # Regla basada en estado HMM
            if hmm_state == 2 and position == 0:  # Bullish → Buy
                shares = capital / (current_price * (1 + self.transaction_cost))
                capital = 0
                position = 1
                action = 1

            elif hmm_state == 0 and position == 1:  # Bearish → Sell
                capital = shares * current_price * (1 - self.transaction_cost)
                shares = 0
                position = 0
                action = 2

            else:  # Sideways or ya en posición correcta → Hold
                action = 0

            # Calcular portfolio value
            if position == 1:
                portfolio_value = shares * current_price
            else:
                portfolio_value = capital

            portfolio_values.append(portfolio_value)
            actions.append(action)

        final_value = portfolio_values[-1]

        self.logger.info(f"   • Capital inicial: ${self.initial_capital:,.2f}")
        self.logger.info(f"   • Capital final:   ${final_value:,.2f}")
        self.logger.info(f"   • Return:          {(final_value/self.initial_capital - 1)*100:.2f}%")

        return {
            'portfolio_history': portfolio_values,
            'action_history': actions,
            'final_value': final_value
        }


class StrategyComparator:
    """Compara todas las estrategias"""

    def __init__(self, df_test: pd.DataFrame):
        self.logger = get_logger("StrategyComparator")
        self.df_test = df_test
        self.results = {}
        self.output_dir = Path('results/baseline_comparison')
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def run_all_baselines(self):
        """Ejecuta todas las estrategias baseline"""
        self.logger.info("=" * 80)
        self.logger.info("📊 COMPARACIÓN DE ESTRATEGIAS")
        self.logger.info("=" * 80)

        baselines = BaselineStrategies(self.df_test)

        # 1. Buy-and-Hold
        self.results['Buy-and-Hold'] = baselines.buy_and_hold()

        # 2. Random
        self.results['Random'] = baselines.random_strategy(seed=42)

        # 3. MA Crossover
        self.results['MA Crossover'] = baselines.moving_average_crossover(20, 50)

        # 4. HMM States Only
        self.results['HMM States Only'] = baselines.hmm_states_only()

    def add_rl_results(self, rl_results: dict):
        """Añade resultados del agente RL"""
        self.results['RL+HMM (Ours)'] = rl_results

    def calculate_all_metrics(self) -> pd.DataFrame:
        """Calcula métricas para todas las estrategias"""
        self.logger.info("")
        self.logger.info("=" * 80)
        self.logger.info("📊 CALCULANDO MÉTRICAS")
        self.logger.info("=" * 80)

        metrics_list = []

        for strategy_name, results in self.results.items():
            metrics = TradingMetrics.calculate_all_metrics(results['portfolio_history'])
            metrics['Strategy'] = strategy_name
            metrics_list.append(metrics)

        df_metrics = pd.DataFrame(metrics_list)

        # Reordenar columnas
        cols = ['Strategy', 'Total Return', 'Sharpe Ratio', 'Sortino Ratio',
                'Maximum Drawdown', 'Calmar Ratio', 'Win Rate', 'Final Portfolio Value']
        df_metrics = df_metrics[cols]

        # Ordenar por Sharpe Ratio (descendente)
        df_metrics = df_metrics.sort_values('Sharpe Ratio', ascending=False)

        return df_metrics

    def create_comparison_visualizations(self, df_metrics: pd.DataFrame):
        """Crea visualizaciones comparativas"""
        self.logger.info("")
        self.logger.info("=" * 80)
        self.logger.info("📊 CREANDO VISUALIZACIONES")
        self.logger.info("=" * 80)

        # 1. Portfolio Evolution Comparison
        self.logger.info("\n1️⃣ Evolución del portfolio...")

        fig, ax = plt.subplots(figsize=(14, 7))

        for strategy_name, results in self.results.items():
            portfolio_values = results['portfolio_history']

            # Normalizar a retorno acumulado (%)
            normalized_values = [(v / 10000 - 1) * 100 for v in portfolio_values]

            # Estilo especial para RL+HMM
            if strategy_name == 'RL+HMM (Ours)':
                ax.plot(normalized_values, linewidth=2.5, label=strategy_name, linestyle='-', alpha=0.9)
            else:
                ax.plot(normalized_values, linewidth=1.5, label=strategy_name, linestyle='--', alpha=0.7)

        ax.set_title('Comparación de Estrategias - Evolución del Portfolio', fontsize=14, fontweight='bold')
        ax.set_xlabel('Días de Trading')
        ax.set_ylabel('Retorno Acumulado (%)')
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5, alpha=0.5)
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(self.output_dir / 'portfolio_evolution_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()

        self.logger.info(f"   ✅ Guardado: {self.output_dir / 'portfolio_evolution_comparison.png'}")

        # 2. Metrics Comparison (bar chart)
        self.logger.info("\n2️⃣ Comparación de métricas...")

        fig, axes = plt.subplots(2, 3, figsize=(16, 10))
        axes = axes.flatten()

        metrics_to_plot = [
            ('Total Return', '%'),
            ('Sharpe Ratio', ''),
            ('Sortino Ratio', ''),
            ('Maximum Drawdown', '%'),
            ('Calmar Ratio', ''),
            ('Win Rate', '%')
        ]

        for idx, (metric, unit) in enumerate(metrics_to_plot):
            ax = axes[idx]

            # Datos
            strategies = df_metrics['Strategy'].tolist()
            values = df_metrics[metric].tolist()

            # Convertir a % si es necesario
            if unit == '%' and metric != 'Maximum Drawdown':
                values = [v * 100 for v in values]
            elif metric == 'Maximum Drawdown':
                values = [v * 100 for v in values]

            # Colores: RL+HMM en verde, otros en gris
            colors = ['green' if 'RL+HMM' in s else 'steelblue' for s in strategies]

            # Bar chart
            bars = ax.barh(strategies, values, color=colors, alpha=0.7)

            # Agregar valores en las barras
            for bar in bars:
                width = bar.get_width()
                ax.text(width, bar.get_y() + bar.get_height()/2,
                       f'{width:.2f}{unit}',
                       ha='left', va='center', fontsize=9)

            ax.set_xlabel(f'{metric} {f"({unit})" if unit else ""}')
            ax.set_title(metric, fontsize=11, fontweight='bold')
            ax.grid(True, alpha=0.3, axis='x')

        plt.tight_layout()
        plt.savefig(self.output_dir / 'metrics_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()

        self.logger.info(f"   ✅ Guardado: {self.output_dir / 'metrics_comparison.png'}")

        # 3. Ranking table (heatmap)
        self.logger.info("\n3️⃣ Tabla de ranking...")

        fig, ax = plt.subplots(figsize=(12, 6))

        # Preparar datos para heatmap
        heatmap_data = df_metrics.set_index('Strategy')[
            ['Total Return', 'Sharpe Ratio', 'Sortino Ratio', 'Maximum Drawdown', 'Calmar Ratio', 'Win Rate']
        ]

        # Normalizar columnas (0-1) para colormap
        heatmap_normalized = heatmap_data.copy()
        for col in heatmap_normalized.columns:
            if col == 'Maximum Drawdown':
                # Para MDD, invertir (menor es mejor)
                heatmap_normalized[col] = 1 - (heatmap_normalized[col] / heatmap_normalized[col].max())
            else:
                heatmap_normalized[col] = heatmap_normalized[col] / heatmap_normalized[col].max()

        # Heatmap
        sns.heatmap(
            heatmap_normalized,
            annot=heatmap_data.round(3),
            fmt='',
            cmap='RdYlGn',
            center=0.5,
            linewidths=1,
            cbar_kws={'label': 'Performance Normalizado'},
            ax=ax
        )

        ax.set_title('Ranking de Estrategias - Todas las Métricas', fontsize=14, fontweight='bold')
        ax.set_xlabel('')
        ax.set_ylabel('Estrategia')

        plt.tight_layout()
        plt.savefig(self.output_dir / 'ranking_heatmap.png', dpi=300, bbox_inches='tight')
        plt.close()

        self.logger.info(f"   ✅ Guardado: {self.output_dir / 'ranking_heatmap.png'}")

        self.logger.info(f"\n📊 Todas las visualizaciones guardadas en: {self.output_dir}")

    def generate_report(self, df_metrics: pd.DataFrame):
        """Genera reporte de comparación"""
        self.logger.info("")
        self.logger.info("=" * 80)
        self.logger.info("📄 REPORTE DE COMPARACIÓN")
        self.logger.info("=" * 80)

        # Mostrar tabla
        self.logger.info("\n📊 Tabla de Métricas:")
        self.logger.info("")
        self.logger.info(df_metrics.to_string(index=False))

        # Guardar CSV
        csv_path = self.output_dir / 'comparison_metrics.csv'
        df_metrics.to_csv(csv_path, index=False)
        self.logger.info(f"\n💾 Métricas guardadas en: {csv_path}")

        # Análisis de superioridad
        rl_row = df_metrics[df_metrics['Strategy'] == 'RL+HMM (Ours)'].iloc[0]

        self.logger.info("\n🏆 ANÁLISIS DE SUPERIORIDAD:")

        for metric in ['Total Return', 'Sharpe Ratio', 'Sortino Ratio', 'Calmar Ratio']:
            rl_value = rl_row[metric]
            best_baseline = df_metrics[df_metrics['Strategy'] != 'RL+HMM (Ours)'][metric].max()

            if rl_value > best_baseline:
                improvement = (rl_value / best_baseline - 1) * 100
                self.logger.info(f"   ✅ {metric:25s}: {improvement:+6.2f}% mejor que mejor baseline")
            else:
                degradation = (rl_value / best_baseline - 1) * 100
                self.logger.info(f"   ❌ {metric:25s}: {degradation:+6.2f}% peor que mejor baseline")

        # MDD (menor es mejor)
        rl_mdd = rl_row['Maximum Drawdown']
        best_baseline_mdd = df_metrics[df_metrics['Strategy'] != 'RL+HMM (Ours)']['Maximum Drawdown'].min()

        if rl_mdd < best_baseline_mdd:
            improvement = (1 - rl_mdd / best_baseline_mdd) * 100
            self.logger.info(f"   ✅ {'Maximum Drawdown':25s}: {improvement:+6.2f}% mejor (menor) que mejor baseline")
        else:
            degradation = (rl_mdd / best_baseline_mdd - 1) * 100
            self.logger.info(f"   ⚠️ {'Maximum Drawdown':25s}: {degradation:+6.2f}% peor (mayor) que mejor baseline")


def main():
    """Ejecuta comparación completa"""
    logger = get_logger("Main")

    # Cargar datos test
    df_test = pd.read_csv('data/processed/hmm_dataset_with_states_corrected.csv')
    df_test['fecha'] = pd.to_datetime(df_test['fecha'])

    # Split (solo test set)
    n = len(df_test)
    test_start = int(n * 0.85)
    df_test = df_test.iloc[test_start:]

    logger.info("=" * 80)
    logger.info("🚀 COMPARACIÓN DE ESTRATEGIAS - RL+HMM vs BASELINES")
    logger.info("=" * 80)
    logger.info(f"\nTest set: {len(df_test)} días ({df_test['fecha'].min().date()} a {df_test['fecha'].max().date()})")
    logger.info("")

    # Crear comparador
    comparator = StrategyComparator(df_test)

    # Ejecutar baselines
    comparator.run_all_baselines()

    # Ejecutar RL agent (PRIMERO ENTRENAR)
    logger.info("\n📊 Ejecutando: RL+HMM Agent")
    logger.info("   (Re-entrenando agente con datos de train...)")

    # Cargar datos completos y split train
    df_full = pd.read_csv('data/processed/hmm_dataset_with_states_corrected.csv')
    df_full['fecha'] = pd.to_datetime(df_full['fecha'])
    n_full = len(df_full)
    train_end = int(n_full * 0.70)
    df_train = df_full.iloc[:train_end]

    # Entrenar agente
    env_train = TradingEnvironment(df_train, initial_capital=10000.0)
    agent = QLearningAgent(
        n_actions=3,
        learning_rate=0.001,
        discount_factor=0.95,
        epsilon=1.0,
        epsilon_decay=0.995,
        epsilon_min=0.01
    )
    agent.train(env_train, n_episodes=100)

    # Ahora evaluar en test
    env_test = TradingEnvironment(df_test, initial_capital=10000.0)
    rl_results = agent.evaluate(env_test)

    logger.info(f"   • Capital inicial: $10,000.00")
    logger.info(f"   • Capital final:   ${rl_results['portfolio_value']:,.2f}")
    logger.info(f"   • Return:          {(rl_results['portfolio_value']/10000 - 1)*100:.2f}%")

    comparator.add_rl_results(rl_results)

    # Calcular métricas
    df_metrics = comparator.calculate_all_metrics()

    # Visualizaciones
    comparator.create_comparison_visualizations(df_metrics)

    # Reporte
    comparator.generate_report(df_metrics)

    logger.info("")
    logger.info("=" * 80)
    logger.info("✅ COMPARACIÓN COMPLETADA")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
