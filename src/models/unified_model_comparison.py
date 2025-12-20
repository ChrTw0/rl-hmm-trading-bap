"""
Comparación Unificada de 10 Modelos
====================================

Framework unificado que compara 10 predictores diferentes de estado de mercado,
todos usando el mismo RL Agent (Q-Learning) para decisiones de trading.

Objetivo: Determinar qué predictor de estado funciona mejor para trading algorítmico.

Pipeline:
1. Cargar datos con estados HMM (ground truth)
2. Split train/test (70/30)
3. Para cada uno de los 10 modelos:
   a. Entrenar predictor de estado
   b. Generar predicciones para todo el dataset
   c. Crear nuevo dataset con predicted_states
   d. Entrenar RL Agent con predicted states
   e. Evaluar en test set
4. Comparar métricas: Sharpe, Return, Drawdown, etc.
5. Generar visualizaciones

Modelos comparados:
1. HMM Gaussian (baseline)
2. Random Forest
3. XGBoost
4. K-Means
5. GMM
6. SVM
7. Logistic Regression
8. Decision Tree
9. HMM Multinomial
10. LSTM (MLP)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys
import os
from typing import Dict, List
import pickle
from tqdm import tqdm
import warnings

warnings.filterwarnings('ignore')

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from src.utils.logger import get_logger
from src.models.state_predictors import get_all_predictors
from src.models.rl_trading_agent import TradingEnvironment, QLearningAgent, TradingMetrics

# Configuración
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


class UnifiedModelComparison:
    """Comparador unificado de 10 modelos"""

    def __init__(
        self,
        data_path: str = 'data/processed/hmm_dataset_with_states_corrected.csv',
        output_dir: str = 'results/unified_comparison'
    ):
        self.logger = get_logger("UnifiedModelComparison")
        self.data_path = Path(data_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Data
        self.df = None
        self.train_df = None
        self.test_df = None

        # Observables para predictores (5 features)
        self.observable_cols = [
            'bap_return_z',
            'bap_volatility_z',
            'bap_volume_norm_z',
            'news_sentiment_mean_z',
            'vix_z'
        ]

        # Resultados
        self.results = {}

    def load_data(self):
        """Carga datos con estados HMM"""
        self.logger.info("=" * 100)
        self.logger.info("📊 COMPARACIÓN UNIFICADA - 10 MODELOS DE PREDICCIÓN DE ESTADO")
        self.logger.info("=" * 100)
        self.logger.info("")

        self.df = pd.read_csv(self.data_path)
        self.df['fecha'] = pd.to_datetime(self.df['fecha'])

        self.logger.info(f"✅ Dataset cargado: {self.df.shape}")
        self.logger.info(f"📅 Rango: {self.df['fecha'].min().date()} a {self.df['fecha'].max().date()}")
        self.logger.info("")

        # Verificar columnas necesarias
        required_cols = self.observable_cols + ['hmm_state', 'bap_close']
        missing_cols = [col for col in required_cols if col not in self.df.columns]

        if missing_cols:
            self.logger.error(f"❌ Columnas faltantes: {missing_cols}")
            raise ValueError(f"Missing columns: {missing_cols}")

        self.logger.info(f"✅ Todas las columnas necesarias presentes")

    def split_data(self, test_size: float = 0.3):
        """Split train/test (70/30)"""
        self.logger.info("")
        self.logger.info("=" * 100)
        self.logger.info("✂️ SPLIT TRAIN/TEST")
        self.logger.info("=" * 100)

        split_idx = int(len(self.df) * (1 - test_size))

        self.train_df = self.df.iloc[:split_idx].copy()
        self.test_df = self.df.iloc[split_idx:].copy()

        self.logger.info(f"\n📈 Train set: {len(self.train_df)} días ({self.train_df['fecha'].min().date()} → {self.train_df['fecha'].max().date()})")
        self.logger.info(f"📉 Test set:  {len(self.test_df)} días ({self.test_df['fecha'].min().date()} → {self.test_df['fecha'].max().date()})")

        # Distribución de estados en train
        train_state_dist = self.train_df['hmm_state'].value_counts(normalize=True).sort_index()
        self.logger.info(f"\n📊 Distribución estados (Train):")
        self.logger.info(f"   Bearish (0):  {train_state_dist.get(0, 0):.1%}")
        self.logger.info(f"   Sideways (1): {train_state_dist.get(1, 0):.1%}")
        self.logger.info(f"   Bullish (2):  {train_state_dist.get(2, 0):.1%}")

    def compare_all_models(self, n_episodes: int = 100, gamma: float = 0.99, include_optimized: bool = False):
        """
        Compara los modelos

        Args:
            n_episodes: Episodios de entrenamiento RL
            gamma: Discount factor para RL
            include_optimized: Si True, incluye HMM_Optimized (modelo #11)
        """
        n_models = 11 if include_optimized else 10
        self.logger.info("")
        self.logger.info("=" * 100)
        self.logger.info(f"🔬 ENTRENANDO Y EVALUANDO {n_models} MODELOS")
        self.logger.info("=" * 100)
        self.logger.info(f"\nRL Config: {n_episodes} episodios, gamma={gamma}")
        if include_optimized:
            self.logger.info("✨ Incluye HMM_Optimized (modelo pre-entrenado)")
        self.logger.info("")

        # Obtener todos los predictores
        predictors = get_all_predictors(include_optimized=include_optimized)

        # Preparar datos para entrenamiento
        X_train = self.train_df[self.observable_cols].values
        y_train = self.train_df['hmm_state'].values

        X_full = self.df[self.observable_cols].values

        # Iterar sobre cada modelo
        for i, predictor in enumerate(predictors, 1):
            self.logger.info("=" * 100)
            self.logger.info(f"MODELO {i}/{len(predictors)}: {predictor.name}")
            self.logger.info("=" * 100)
            self.logger.info("")

            try:
                # 1. Entrenar predictor de estado
                self.logger.info(f"🔧 PASO 1: Entrenando predictor '{predictor.name}'...")

                if predictor.name in ['HMM_Gaussian', 'HMM_Multinomial', 'KMeans', 'GMM', 'HMM_Optimized']:
                    # Modelos no supervisados (no necesitan y_train)
                    predictor.fit(X_train)
                else:
                    # Modelos supervisados
                    predictor.fit(X_train, y_train)

                # 2. Predecir estados para TODO el dataset
                self.logger.info(f"🔮 PASO 2: Prediciendo estados para dataset completo...")
                predicted_states = predictor.predict(X_full)

                # Validar predicciones
                unique_states = np.unique(predicted_states)
                self.logger.info(f"   Estados predichos: {unique_states}")

                # Agregar predicted_states al dataframe
                df_with_predictions = self.df.copy()
                df_with_predictions['predicted_state'] = predicted_states

                # 3. Entrenar RL Agent con predicted states
                self.logger.info(f"🎓 PASO 3: Entrenando RL Agent con estados predichos...")

                # Reemplazar hmm_state con predicted_state
                df_rl = df_with_predictions.copy()
                df_rl['hmm_state'] = df_rl['predicted_state']

                # Split para RL (mismo split que antes)
                split_idx = len(self.train_df)
                train_rl = df_rl.iloc[:split_idx].copy()
                test_rl = df_rl.iloc[split_idx:].copy()

                # Crear entorno de entrenamiento
                env_train = TradingEnvironment(train_rl, initial_capital=10000.0)

                # Crear agente RL
                agent = QLearningAgent(
                    n_actions=3,
                    learning_rate=0.001,
                    discount_factor=gamma,
                    epsilon=1.0,
                    epsilon_decay=0.995,
                    epsilon_min=0.01
                )

                # Entrenar agente
                agent.train(env_train, n_episodes=n_episodes)

                # 4. Evaluar en test set
                self.logger.info(f"📊 PASO 4: Evaluando en test set...")

                env_test = TradingEnvironment(test_rl, initial_capital=10000.0)
                test_results = agent.evaluate(env_test)

                # Calcular métricas
                metrics = TradingMetrics.calculate_all_metrics(
                    test_results['portfolio_history']
                )

                # Normalizar keys a snake_case para consistencia
                metrics_normalized = {
                    'sharpe_ratio': metrics['Sharpe Ratio'],
                    'total_return': metrics['Total Return'],
                    'max_drawdown': metrics['Maximum Drawdown'],
                    'sortino_ratio': metrics['Sortino Ratio'],
                    'calmar_ratio': metrics['Calmar Ratio'],
                    'win_rate': metrics['Win Rate'],
                    'final_portfolio_value': metrics['Final Portfolio Value'],
                    'total_days': metrics['Total Days']
                }

                # Guardar resultados
                self.results[predictor.name] = {
                    'predictor': predictor,
                    'agent': agent,
                    'test_results': test_results,
                    'metrics': metrics_normalized,
                    'predicted_states': predicted_states,
                    'train_size': len(train_rl),
                    'test_size': len(test_rl)
                }

                # Log métricas
                self.logger.info("")
                self.logger.info(f"✅ RESULTADOS - {predictor.name}:")
                self.logger.info(f"   Sharpe Ratio:    {metrics_normalized['sharpe_ratio']:8.4f}")
                self.logger.info(f"   Total Return:    {metrics_normalized['total_return']:8.2%}")
                self.logger.info(f"   Max Drawdown:    {metrics_normalized['max_drawdown']:8.2%}")
                self.logger.info(f"   Sortino Ratio:   {metrics_normalized['sortino_ratio']:8.4f}")
                self.logger.info(f"   Win Rate:        {metrics_normalized['win_rate']:8.2%}")
                self.logger.info(f"   Portfolio Final: ${test_results['portfolio_value']:,.2f}")
                self.logger.info("")

            except Exception as e:
                self.logger.error(f"❌ Error con modelo {predictor.name}: {str(e)}")
                import traceback
                traceback.print_exc()
                continue

        self.logger.info("=" * 100)
        self.logger.info("✅ COMPARACIÓN COMPLETADA")
        self.logger.info("=" * 100)

    def generate_comparison_table(self):
        """Genera tabla comparativa de resultados"""
        self.logger.info("")
        self.logger.info("=" * 100)
        self.logger.info("📋 TABLA COMPARATIVA DE RESULTADOS")
        self.logger.info("=" * 100)
        self.logger.info("")

        # Crear DataFrame con resultados
        rows = []
        for name, data in self.results.items():
            metrics = data['metrics']
            rows.append({
                'Model': name,
                'Sharpe Ratio': metrics['sharpe_ratio'],
                'Total Return': metrics['total_return'],
                'Max Drawdown': metrics['max_drawdown'],
                'Sortino Ratio': metrics['sortino_ratio'],
                'Win Rate': metrics['win_rate'],
                'Calmar Ratio': metrics['calmar_ratio'],
                'Portfolio Final': data['test_results']['portfolio_value']
            })

        df_results = pd.DataFrame(rows)

        # Ordenar por Sharpe Ratio (descendente)
        df_results = df_results.sort_values('Sharpe Ratio', ascending=False).reset_index(drop=True)
        df_results.index = df_results.index + 1  # Ranking 1-10

        # Guardar CSV
        csv_path = self.output_dir / 'comparison_metrics_10_models.csv'
        df_results.to_csv(csv_path)
        self.logger.info(f"✅ CSV guardado: {csv_path}")

        # Mostrar tabla formateada
        self.logger.info("\n" + "=" * 120)
        self.logger.info(f"{'Rank':<5} {'Model':<25} {'Sharpe':<10} {'Return':<12} {'MaxDD':<12} {'Sortino':<10} {'WinRate':<10}")
        self.logger.info("=" * 120)

        for idx, row in df_results.iterrows():
            rank_emoji = "🥇" if idx == 1 else "🥈" if idx == 2 else "🥉" if idx == 3 else "  "
            self.logger.info(
                f"{rank_emoji} {idx:<3} {row['Model']:<25} "
                f"{row['Sharpe Ratio']:8.4f}   "
                f"{row['Total Return']:9.2%}   "
                f"{row['Max Drawdown']:9.2%}   "
                f"{row['Sortino Ratio']:8.4f}   "
                f"{row['Win Rate']:7.2%}"
            )

        self.logger.info("=" * 120)

        return df_results

    def generate_visualizations(self, df_results: pd.DataFrame):
        """Genera visualizaciones comparativas"""
        self.logger.info("")
        self.logger.info("=" * 100)
        self.logger.info("📊 GENERANDO VISUALIZACIONES")
        self.logger.info("=" * 100)
        self.logger.info("")

        # 1. Bar plot de Sharpe Ratio
        self.logger.info("📊 Gráfico 1: Sharpe Ratio por modelo...")
        fig, ax = plt.subplots(figsize=(14, 8))

        models = df_results['Model'].values
        sharpes = df_results['Sharpe Ratio'].values

        colors = ['#2ecc71' if s > 0 else '#e74c3c' for s in sharpes]

        ax.barh(models, sharpes, color=colors, alpha=0.8, edgecolor='black')
        ax.axvline(x=0, color='black', linestyle='--', linewidth=1)
        ax.set_xlabel('Sharpe Ratio', fontsize=12, fontweight='bold')
        ax.set_title('Comparación Sharpe Ratio - 10 Modelos de Predicción de Estado', fontsize=14, fontweight='bold')
        ax.grid(axis='x', alpha=0.3)

        for i, (model, sharpe) in enumerate(zip(models, sharpes)):
            ax.text(sharpe + 0.05, i, f'{sharpe:.3f}', va='center', fontsize=10)

        plt.tight_layout()
        plt.savefig(self.output_dir / 'sharpe_ratio_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        self.logger.info(f"   ✅ Guardado: sharpe_ratio_comparison.png")

        # 2. Scatter: Return vs Risk (Max Drawdown)
        self.logger.info("📊 Gráfico 2: Return vs Risk...")
        fig, ax = plt.subplots(figsize=(12, 8))

        returns = df_results['Total Return'].values * 100
        drawdowns = df_results['Max Drawdown'].values * 100

        ax.scatter(drawdowns, returns, s=200, alpha=0.6, c=sharpes, cmap='RdYlGn', edgecolors='black', linewidths=2)

        for i, model in enumerate(models):
            ax.annotate(model, (drawdowns[i], returns[i]), fontsize=9, ha='right', va='bottom')

        ax.set_xlabel('Max Drawdown (%)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Total Return (%)', fontsize=12, fontweight='bold')
        ax.set_title('Return vs Risk - 10 Modelos', fontsize=14, fontweight='bold')
        ax.grid(alpha=0.3)

        # Colorbar
        sm = plt.cm.ScalarMappable(cmap='RdYlGn', norm=plt.Normalize(vmin=sharpes.min(), vmax=sharpes.max()))
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax)
        cbar.set_label('Sharpe Ratio', fontsize=10)

        plt.tight_layout()
        plt.savefig(self.output_dir / 'return_vs_risk.png', dpi=300, bbox_inches='tight')
        plt.close()
        self.logger.info(f"   ✅ Guardado: return_vs_risk.png")

        # 3. Portfolio Evolution (Top 5 modelos)
        self.logger.info("📊 Gráfico 3: Evolución de portfolio (Top 5)...")
        fig, ax = plt.subplots(figsize=(14, 8))

        top_5_models = df_results.head(5)['Model'].values

        for model_name in top_5_models:
            portfolio_history = self.results[model_name]['test_results']['portfolio_history']
            ax.plot(portfolio_history, label=model_name, linewidth=2, alpha=0.8)

        ax.set_xlabel('Días (Test Set)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Portfolio Value ($)', fontsize=12, fontweight='bold')
        ax.set_title('Evolución de Portfolio - Top 5 Modelos', fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(self.output_dir / 'portfolio_evolution_top5.png', dpi=300, bbox_inches='tight')
        plt.close()
        self.logger.info(f"   ✅ Guardado: portfolio_evolution_top5.png")

        # 4. Heatmap de métricas
        self.logger.info("📊 Gráfico 4: Heatmap de métricas...")
        fig, ax = plt.subplots(figsize=(12, 10))

        # Normalizar métricas para heatmap (0-1)
        metrics_for_heatmap = df_results[['Sharpe Ratio', 'Total Return', 'Sortino Ratio', 'Win Rate']].copy()
        metrics_for_heatmap['Max Drawdown'] = -df_results['Max Drawdown']  # Invertir (menor es mejor)

        # Normalizar a 0-1
        metrics_normalized = (metrics_for_heatmap - metrics_for_heatmap.min()) / (metrics_for_heatmap.max() - metrics_for_heatmap.min())
        metrics_normalized.index = df_results['Model']

        sns.heatmap(metrics_normalized.T, annot=True, fmt='.2f', cmap='RdYlGn', linewidths=0.5,
                    cbar_kws={'label': 'Normalized Score (0-1)'}, ax=ax)

        ax.set_title('Heatmap de Métricas Normalizadas - 10 Modelos', fontsize=14, fontweight='bold')
        ax.set_ylabel('Métrica', fontsize=12, fontweight='bold')
        ax.set_xlabel('Modelo', fontsize=12, fontweight='bold')

        plt.tight_layout()
        plt.savefig(self.output_dir / 'metrics_heatmap.png', dpi=300, bbox_inches='tight')
        plt.close()
        self.logger.info(f"   ✅ Guardado: metrics_heatmap.png")

        self.logger.info("")
        self.logger.info("✅ Visualizaciones completadas")

    def save_results(self):
        """Guarda resultados completos (sin objetos no-serializables)"""
        results_path = self.output_dir / 'all_results.pkl'

        # Crear copia de resultados sin objetos problemáticos (predictor, agent tienen logger)
        results_to_save = {}
        for model_name, data in self.results.items():
            results_to_save[model_name] = {
                'test_results': data['test_results'],
                'metrics': data['metrics'],
                'predicted_states': data['predicted_states'],
                'train_size': data['train_size'],
                'test_size': data['test_size']
            }

        with open(results_path, 'wb') as f:
            pickle.dump(results_to_save, f)

        self.logger.info(f"✅ Resultados guardados: {results_path}")

    def run_full_comparison(self, n_episodes: int = 100, gamma: float = 0.99, include_optimized: bool = False):
        """
        Ejecuta comparación completa

        Args:
            n_episodes: Episodios de entrenamiento RL
            gamma: Discount factor
            include_optimized: Si True, incluye HMM_Optimized (11 modelos en total)
        """
        # Cargar datos
        self.load_data()

        # Split train/test
        self.split_data(test_size=0.3)

        # Comparar todos los modelos
        self.compare_all_models(n_episodes=n_episodes, gamma=gamma, include_optimized=include_optimized)

        # Generar tabla
        df_results = self.generate_comparison_table()

        # Generar visualizaciones
        self.generate_visualizations(df_results)

        # Guardar resultados
        self.save_results()

        self.logger.info("")
        self.logger.info("=" * 100)
        self.logger.info("🎉 COMPARACIÓN UNIFICADA COMPLETADA EXITOSAMENTE")
        self.logger.info("=" * 100)
        self.logger.info(f"\n📂 Resultados guardados en: {self.output_dir.absolute()}")
        self.logger.info("")

        return df_results


def main():
    """Función principal"""
    comparator = UnifiedModelComparison()

    # Ejecutar comparación completa
    # Usar gamma=0.99 (optimizado) y 100 episodios (rápido para prueba)
    df_results = comparator.run_full_comparison(n_episodes=100, gamma=0.99)

    print("\n" + "=" * 100)
    print("✅ PROCESO COMPLETADO")
    print("=" * 100)
    print(f"\n🏆 GANADOR: {df_results.iloc[0]['Model']}")
    print(f"   Sharpe Ratio: {df_results.iloc[0]['Sharpe Ratio']:.4f}")
    print(f"   Total Return: {df_results.iloc[0]['Total Return']:.2%}")
    print()


if __name__ == "__main__":
    main()
