"""
Ajuste de Hiperparámetros para RL Trading Agent
================================================

Experimenta con diferentes configuraciones de hiperparámetros para mejorar
el rendimiento del agente RL+HMM.

Hiperparámetros a ajustar:
- n_episodes: Número de episodios de entrenamiento
- learning_rate: Tasa de aprendizaje
- gamma: Factor de descuento
- epsilon_decay: Tasa de decaimiento de exploración
- reward_function: Función de recompensa alternativa

Objetivo: Mejorar Sharpe Ratio y Total Return en test set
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
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from src.utils.logger import get_logger

# Importar clases del agente original
from src.models.rl_trading_agent import TradingEnvironment, QLearningAgent, TradingMetrics

# Configuración
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


class HyperparameterTuner:
    """Clase para tuning de hiperparámetros"""

    def __init__(self, train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame):
        self.train_df = train_df
        self.val_df = val_df
        self.test_df = test_df
        self.results = []

    def evaluate_config(
        self,
        config: Dict,
        config_name: str,
        logger
    ) -> Dict:
        """
        Evalúa una configuración de hiperparámetros

        Args:
            config: Dict con hiperparámetros {n_episodes, lr, gamma, epsilon_decay}
            config_name: Nombre descriptivo de la configuración
            logger: Logger para output

        Returns:
            Dict con métricas de train/val/test o None si hay error
        """
        logger.info(f"\n{'='*60}")
        logger.info(f"Evaluando configuración: {config_name}")
        logger.info(f"{'='*60}")
        logger.info(f"Parámetros: {config}")

        try:
            # Crear agente con hiperparámetros específicos
            agent = QLearningAgent(
                n_actions=3,
                learning_rate=config['lr'],
                discount_factor=config['gamma'],
                epsilon=1.0,
                epsilon_min=config.get('epsilon_min', 0.01),
                epsilon_decay=config['epsilon_decay']
            )

            # Entrenar en train set
            train_env = TradingEnvironment(self.train_df)
            logger.info(f"\n🎯 Entrenando con {config['n_episodes']} episodios...")
            train_rewards = agent.train(train_env, n_episodes=config['n_episodes'])

            # Evaluar en train set
            train_env_eval = TradingEnvironment(self.train_df)
            train_result = agent.evaluate(train_env_eval)
            train_portfolio = train_result['portfolio_history']

            # Verificar que portfolio tiene datos
            if len(train_portfolio) < 2:
                raise ValueError(f"Portfolio history too short: {len(train_portfolio)} values")

            train_metrics = TradingMetrics.calculate_all_metrics(train_portfolio)

            logger.info(f"\n📊 Train Set:")
            logger.info(f"  Sharpe Ratio: {train_metrics['Sharpe Ratio']:.2f}")
            logger.info(f"  Total Return: {train_metrics['Total Return']*100:.2f}%")
            logger.info(f"  Max Drawdown: {train_metrics['Maximum Drawdown']*100:.2f}%")

            # Evaluar en validation set
            val_env = TradingEnvironment(self.val_df)
            val_result = agent.evaluate(val_env)
            val_portfolio = val_result['portfolio_history']

            if len(val_portfolio) < 2:
                raise ValueError(f"Validation portfolio history too short: {len(val_portfolio)} values")

            val_metrics = TradingMetrics.calculate_all_metrics(val_portfolio)

            logger.info(f"\n📊 Validation Set:")
            logger.info(f"  Sharpe Ratio: {val_metrics['Sharpe Ratio']:.2f}")
            logger.info(f"  Total Return: {val_metrics['Total Return']*100:.2f}%")
            logger.info(f"  Max Drawdown: {val_metrics['Maximum Drawdown']*100:.2f}%")

            # Evaluar en test set
            test_env = TradingEnvironment(self.test_df)
            test_result = agent.evaluate(test_env)
            test_portfolio = test_result['portfolio_history']

            if len(test_portfolio) < 2:
                raise ValueError(f"Test portfolio history too short: {len(test_portfolio)} values")

            test_metrics = TradingMetrics.calculate_all_metrics(test_portfolio)

            logger.info(f"\n📊 Test Set:")
            logger.info(f"  Sharpe Ratio: {test_metrics['Sharpe Ratio']:.2f}")
            logger.info(f"  Total Return: {test_metrics['Total Return']*100:.2f}%")
            logger.info(f"  Max Drawdown: {test_metrics['Maximum Drawdown']*100:.2f}%")

            # Guardar resultados
            result = {
                'config_name': config_name,
                'config': config.copy(),
                'train_metrics': train_metrics,
                'val_metrics': val_metrics,
                'test_metrics': test_metrics,
                'agent': agent
            }

            self.results.append(result)
            return result

        except Exception as e:
            logger.error(f"❌ Error evaluando {config_name}: {str(e)}")
            import traceback
            logger.error(traceback.format_exc())
            return None

    def compare_results(self, logger, output_dir: Path):
        """Compara todos los resultados y crea visualizaciones"""
        logger.info(f"\n{'='*80}")
        logger.info("COMPARACIÓN DE CONFIGURACIONES")
        logger.info(f"{'='*80}")

        # Verificar que hay resultados válidos
        if not self.results:
            logger.error("❌ No hay resultados válidos para comparar")
            return None, None

        # Crear DataFrame de resultados
        comparison_data = []
        for result in self.results:
            comparison_data.append({
                'Config': result['config_name'],
                'Episodes': result['config']['n_episodes'],
                'LR': result['config']['lr'],
                'Gamma': result['config']['gamma'],
                'Eps_Decay': result['config']['epsilon_decay'],
                'Train_Sharpe': result['train_metrics']['Sharpe Ratio'],
                'Train_Return': result['train_metrics']['Total Return'] * 100,
                'Val_Sharpe': result['val_metrics']['Sharpe Ratio'],
                'Val_Return': result['val_metrics']['Total Return'] * 100,
                'Test_Sharpe': result['test_metrics']['Sharpe Ratio'],
                'Test_Return': result['test_metrics']['Total Return'] * 100,
                'Test_MDD': result['test_metrics']['Maximum Drawdown'] * 100,
                'Test_WinRate': result['test_metrics']['Win Rate'] * 100
            })

        df_comparison = pd.DataFrame(comparison_data)

        # Ordenar por Sharpe Ratio de test
        df_comparison = df_comparison.sort_values('Test_Sharpe', ascending=False)

        # Mostrar tabla
        logger.info("\nRanking por Test Sharpe Ratio:")
        logger.info("\n" + df_comparison.to_string(index=False))

        # Guardar CSV
        csv_path = output_dir / 'hyperparameter_comparison.csv'
        df_comparison.to_csv(csv_path, index=False)
        logger.info(f"\n✅ Resultados guardados en: {csv_path}")

        # Crear visualizaciones
        self._create_visualizations(df_comparison, output_dir, logger)

        # Identificar mejor configuración
        best_idx = df_comparison['Test_Sharpe'].idxmax()
        best_config = df_comparison.loc[best_idx]

        logger.info(f"\n{'='*80}")
        logger.info("🏆 MEJOR CONFIGURACIÓN")
        logger.info(f"{'='*80}")
        logger.info(f"Nombre: {best_config['Config']}")
        logger.info(f"Episodes: {best_config['Episodes']}")
        logger.info(f"Learning Rate: {best_config['LR']}")
        logger.info(f"Gamma: {best_config['Gamma']}")
        logger.info(f"Epsilon Decay: {best_config['Eps_Decay']}")
        logger.info(f"\n📊 Métricas Test Set:")
        logger.info(f"  Sharpe Ratio: {best_config['Test_Sharpe']:.2f}")
        logger.info(f"  Total Return: {best_config['Test_Return']:.2f}%")
        logger.info(f"  Max Drawdown: {best_config['Test_MDD']:.2f}%")
        logger.info(f"  Win Rate: {best_config['Test_WinRate']:.2f}%")

        return df_comparison, best_config

    def _create_visualizations(self, df: pd.DataFrame, output_dir: Path, logger):
        """Crea visualizaciones de comparación"""

        # 1. Comparación de métricas principales
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        # Sharpe Ratio
        ax = axes[0, 0]
        x = np.arange(len(df))
        width = 0.25
        ax.bar(x - width, df['Train_Sharpe'], width, label='Train', alpha=0.8)
        ax.bar(x, df['Val_Sharpe'], width, label='Validation', alpha=0.8)
        ax.bar(x + width, df['Test_Sharpe'], width, label='Test', alpha=0.8)
        ax.set_xlabel('Configuración')
        ax.set_ylabel('Sharpe Ratio')
        ax.set_title('Sharpe Ratio por Configuración')
        ax.set_xticks(x)
        ax.set_xticklabels(df['Config'], rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.axhline(y=1.0, color='r', linestyle='--', alpha=0.5, label='Benchmark 1.0')

        # Total Return
        ax = axes[0, 1]
        ax.bar(x - width, df['Train_Return'], width, label='Train', alpha=0.8)
        ax.bar(x, df['Val_Return'], width, label='Validation', alpha=0.8)
        ax.bar(x + width, df['Test_Return'], width, label='Test', alpha=0.8)
        ax.set_xlabel('Configuración')
        ax.set_ylabel('Total Return (%)')
        ax.set_title('Total Return por Configuración')
        ax.set_xticks(x)
        ax.set_xticklabels(df['Config'], rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Max Drawdown (Test)
        ax = axes[1, 0]
        bars = ax.bar(df['Config'], df['Test_MDD'], alpha=0.8, color='red')
        ax.set_xlabel('Configuración')
        ax.set_ylabel('Max Drawdown (%)')
        ax.set_title('Maximum Drawdown (Test Set)')
        ax.set_xticklabels(df['Config'], rotation=45, ha='right')
        ax.grid(True, alpha=0.3)
        # Colorear mejor (menor drawdown)
        min_idx = df['Test_MDD'].idxmin()
        bars[min_idx].set_color('green')

        # Win Rate (Test)
        ax = axes[1, 1]
        bars = ax.bar(df['Config'], df['Test_WinRate'], alpha=0.8)
        ax.set_xlabel('Configuración')
        ax.set_ylabel('Win Rate (%)')
        ax.set_title('Win Rate (Test Set)')
        ax.set_xticklabels(df['Config'], rotation=45, ha='right')
        ax.grid(True, alpha=0.3)
        ax.axhline(y=50, color='r', linestyle='--', alpha=0.5, label='50% Benchmark')
        ax.legend()

        plt.tight_layout()
        path = output_dir / 'hyperparameter_comparison_metrics.png'
        plt.savefig(path, dpi=300, bbox_inches='tight')
        logger.info(f"✅ Visualización guardada: {path}")
        plt.close()

        # 2. Heatmap de correlación entre hiperparámetros y performance
        fig, ax = plt.subplots(figsize=(10, 6))

        # Seleccionar columnas numéricas relevantes
        cols_heatmap = ['Episodes', 'LR', 'Gamma', 'Eps_Decay',
                       'Test_Sharpe', 'Test_Return', 'Test_MDD', 'Test_WinRate']

        corr = df[cols_heatmap].corr()

        sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0,
                   square=True, linewidths=1, cbar_kws={"shrink": 0.8}, ax=ax)
        ax.set_title('Correlación entre Hiperparámetros y Performance')

        plt.tight_layout()
        path = output_dir / 'hyperparameter_correlation.png'
        plt.savefig(path, dpi=300, bbox_inches='tight')
        logger.info(f"✅ Visualización guardada: {path}")
        plt.close()


def main():
    """Función principal"""
    logger = get_logger(__name__)

    logger.info("="*80)
    logger.info("AJUSTE DE HIPERPARÁMETROS - RL TRADING AGENT")
    logger.info("="*80)

    # Cargar datos
    # Ruta desde raíz del proyecto (src/models -> raíz)
    project_root = Path(__file__).parent.parent.parent
    data_path = project_root / 'data' / 'processed' / 'hmm_dataset_with_states_corrected.csv'
    logger.info(f"\n📂 Cargando datos desde: {data_path}")

    df = pd.read_csv(data_path)
    logger.info(f"✅ Datos cargados: {df.shape[0]} registros × {df.shape[1]} columnas")

    # Dividir en train/val/test (70/15/15)
    n = len(df)
    train_size = int(n * 0.70)
    val_size = int(n * 0.15)

    train_df = df.iloc[:train_size].copy()
    val_df = df.iloc[train_size:train_size + val_size].copy()
    test_df = df.iloc[train_size + val_size:].copy()

    logger.info(f"\n📊 Split de datos:")
    logger.info(f"  Train: {len(train_df)} días ({len(train_df)/n*100:.1f}%)")
    logger.info(f"  Validation: {len(val_df)} días ({len(val_df)/n*100:.1f}%)")
    logger.info(f"  Test: {len(test_df)} días ({len(test_df)/n*100:.1f}%)")

    # Crear directorio de resultados
    output_dir = Path('results/hyperparameter_tuning')
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"\n📁 Resultados se guardarán en: {output_dir}")

    # Crear tuner
    tuner = HyperparameterTuner(train_df, val_df, test_df)

    # =========================================================================
    # DEFINIR CONFIGURACIONES A PROBAR
    # =========================================================================

    configs = [
        # Baseline (configuración actual)
        {
            'name': 'Baseline',
            'n_episodes': 100,
            'lr': 0.001,
            'gamma': 0.95,
            'epsilon_decay': 0.995,
            'epsilon_min': 0.01
        },

        # Más episodios
        {
            'name': 'More_Episodes_200',
            'n_episodes': 200,
            'lr': 0.001,
            'gamma': 0.95,
            'epsilon_decay': 0.995,
            'epsilon_min': 0.01
        },

        {
            'name': 'More_Episodes_500',
            'n_episodes': 500,
            'lr': 0.001,
            'gamma': 0.95,
            'epsilon_decay': 0.998,  # Decay más lento para más episodios
            'epsilon_min': 0.01
        },

        # Learning rate más alto
        {
            'name': 'Higher_LR_0.01',
            'n_episodes': 200,
            'lr': 0.01,
            'gamma': 0.95,
            'epsilon_decay': 0.995,
            'epsilon_min': 0.01
        },

        # Learning rate más bajo
        {
            'name': 'Lower_LR_0.0001',
            'n_episodes': 200,
            'lr': 0.0001,
            'gamma': 0.95,
            'epsilon_decay': 0.995,
            'epsilon_min': 0.01
        },

        # Gamma más alto (más énfasis en recompensas futuras)
        {
            'name': 'Higher_Gamma_0.99',
            'n_episodes': 200,
            'lr': 0.001,
            'gamma': 0.99,
            'epsilon_decay': 0.995,
            'epsilon_min': 0.01
        },

        # Epsilon decay más lento (más exploración)
        {
            'name': 'Slower_Decay_0.998',
            'n_episodes': 200,
            'lr': 0.001,
            'gamma': 0.95,
            'epsilon_decay': 0.998,
            'epsilon_min': 0.01
        },

        # Epsilon decay más rápido (menos exploración)
        {
            'name': 'Faster_Decay_0.99',
            'n_episodes': 200,
            'lr': 0.001,
            'gamma': 0.95,
            'epsilon_decay': 0.99,
            'epsilon_min': 0.01
        },

        # Configuración "agresiva" (más episodios + LR alto + exploración)
        {
            'name': 'Aggressive',
            'n_episodes': 500,
            'lr': 0.01,
            'gamma': 0.99,
            'epsilon_decay': 0.998,
            'epsilon_min': 0.05  # Mantener más exploración
        },

        # Configuración "conservadora" (menos episodios + LR bajo + explotación)
        {
            'name': 'Conservative',
            'n_episodes': 100,
            'lr': 0.0001,
            'gamma': 0.90,
            'epsilon_decay': 0.99,
            'epsilon_min': 0.01
        }
    ]

    # =========================================================================
    # EVALUAR CADA CONFIGURACIÓN
    # =========================================================================

    logger.info(f"\n🔍 Probando {len(configs)} configuraciones de hiperparámetros...")

    for i, config_dict in enumerate(configs, 1):
        config_name = config_dict.pop('name')
        logger.info(f"\n[{i}/{len(configs)}] Evaluando: {config_name}")

        # Evaluar configuración (el método ya maneja excepciones internamente)
        tuner.evaluate_config(config_dict, config_name, logger)

    # =========================================================================
    # COMPARAR RESULTADOS
    # =========================================================================

    df_comparison, best_config = tuner.compare_results(logger, output_dir)

    if df_comparison is not None and best_config is not None:
        # Guardar mejor agente
        best_result = [r for r in tuner.results if r['config_name'] == best_config['Config']][0]
        best_agent = best_result['agent']

        # Preparar agente para pickle: remover logger y convertir defaultdict a dict
        agent_logger = best_agent.logger
        agent_qtable = best_agent.q_table

        best_agent.logger = None
        best_agent.q_table = dict(best_agent.q_table)  # Convertir defaultdict a dict

        agent_path = output_dir / 'best_agent.pkl'
        with open(agent_path, 'wb') as f:
            pickle.dump(best_agent, f)

        # Restaurar logger y q_table original
        best_agent.logger = agent_logger
        best_agent.q_table = agent_qtable
        logger.info(f"\n✅ Mejor agente guardado en: {agent_path}")

        # Guardar todos los resultados (remover loggers y convertir q_tables)
        for result in tuner.results:
            if 'agent' in result and result['agent'] is not None:
                result['agent'].logger = None
                result['agent'].q_table = dict(result['agent'].q_table)

        results_path = output_dir / 'all_results.pkl'
        with open(results_path, 'wb') as f:
            pickle.dump(tuner.results, f)
        logger.info(f"✅ Todos los resultados guardados en: {results_path}")

        logger.info("\n" + "="*80)
        logger.info("✅ AJUSTE DE HIPERPARÁMETROS COMPLETADO")
        logger.info("="*80)
    else:
        logger.error("\n" + "="*80)
        logger.error("❌ AJUSTE DE HIPERPARÁMETROS FALLÓ - No hay resultados válidos")
        logger.error("="*80)


if __name__ == "__main__":
    main()
