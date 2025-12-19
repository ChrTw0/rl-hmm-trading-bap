"""
Agente de Reinforcement Learning para Trading de BAP
=====================================================

Implementa un agente Q-Learning que usa estados HMM para tomar decisiones de trading.

Componentes:
- Estado: HMM state + features (returns, volatility, position, capital)
- Acciones: Buy (1), Hold (0), Sell (-1)
- Recompensa: Returns ponderados por riesgo (Sharpe-like)
- Algoritmo: Q-Learning con función de aproximación

Métricas de Evaluación:
- Sharpe Ratio
- Sortino Ratio
- Maximum Drawdown
- Win Rate
- Calmar Ratio
- Total Return
- Alpha vs Buy-and-Hold
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys
import os
from typing import Tuple, Dict
import pickle
from collections import defaultdict

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from src.utils.logger import get_logger

# Configuración
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


class TradingEnvironment:
    """Entorno de trading para RL"""

    def __init__(
        self,
        df: pd.DataFrame,
        initial_capital: float = 10000.0,
        transaction_cost: float = 0.001  # 0.1%
    ):
        self.df = df.reset_index(drop=True)
        self.initial_capital = initial_capital
        self.transaction_cost = transaction_cost

        # Estado del entorno
        self.current_step = 0
        self.position = 0  # -1 (short), 0 (neutral), 1 (long)
        self.shares = 0
        self.capital = initial_capital
        self.portfolio_value = initial_capital

        # Historial
        self.portfolio_history = []
        self.action_history = []
        self.reward_history = []

    def reset(self) -> np.ndarray:
        """Reinicia el entorno"""
        self.current_step = 0
        self.position = 0
        self.shares = 0
        self.capital = self.initial_capital
        self.portfolio_value = self.initial_capital

        self.portfolio_history = [self.initial_capital]
        self.action_history = []
        self.reward_history = []

        return self._get_state()

    def _get_state(self) -> np.ndarray:
        """
        Construye el estado actual

        Estado = [hmm_state, returns, volatility, vix, position, portfolio_pct_change]
        """
        row = self.df.iloc[self.current_step]

        # Features
        hmm_state = row['hmm_state']
        returns = row['bap_return_z']
        volatility = row['bap_volatility_z']
        vix = row['vix_z']

        # Posición actual (0=cash, 1=long)
        position = self.position

        # Cambio en portfolio (normalizado)
        if len(self.portfolio_history) > 1 and self.portfolio_history[-1] > 0:
            portfolio_pct_change = (self.portfolio_value - self.portfolio_history[-1]) / self.portfolio_history[-1]
        else:
            portfolio_pct_change = 0.0

        state = np.array([
            hmm_state,
            returns,
            volatility,
            vix,
            position,
            portfolio_pct_change
        ])

        return state

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        Ejecuta una acción en el entorno

        Acciones:
        - 0: Hold (mantener posición actual)
        - 1: Buy (comprar / ir long si no estamos)
        - 2: Sell (vender / ir cash si estamos long)

        Retorna:
        - next_state: Siguiente estado
        - reward: Recompensa
        - done: Si terminó el episodio
        - info: Información adicional
        """
        # Precio actual
        current_price = self.df.iloc[self.current_step]['bap_close']

        # Calcular portfolio value ANTES de la acción
        if self.position == 1:  # Long
            self.portfolio_value = self.shares * current_price
        else:  # Cash
            self.portfolio_value = self.capital

        # Ejecutar acción
        if action == 1:  # Buy (ir long)
            if self.position == 0:  # Solo si estamos en cash
                # Comprar acciones con TODO el capital
                self.shares = self.capital / (current_price * (1 + self.transaction_cost))
                self.capital = 0
                self.entry_price = current_price
                self.position = 1

        elif action == 2:  # Sell (volver a cash)
            if self.position == 1:  # Solo si estamos long
                # Vender todas las acciones
                self.capital = self.shares * current_price * (1 - self.transaction_cost)
                self.shares = 0
                self.position = 0

        # Calcular portfolio value DESPUÉS de la acción
        if self.position == 1:  # Long
            self.portfolio_value = self.shares * current_price
        else:  # Cash
            self.portfolio_value = self.capital

        # Avanzar al siguiente paso
        self.current_step += 1

        # Verificar si terminó
        done = self.current_step >= len(self.df) - 1

        # Calcular recompensa
        reward = self._calculate_reward()

        # Siguiente estado
        next_state = self._get_state() if not done else None

        # Guardar historial
        self.portfolio_history.append(self.portfolio_value)
        self.action_history.append(action)
        self.reward_history.append(reward)

        # Info adicional
        info = {
            'portfolio_value': self.portfolio_value,
            'position': self.position,
            'shares': self.shares,
            'capital': self.capital
        }

        return next_state, reward, done, info

    def _calculate_reward(self) -> float:
        """
        Calcula recompensa

        Recompensa = Returns ponderados por riesgo (Sharpe-like)
        """
        if len(self.portfolio_history) < 2:
            return 0.0

        # Returns del portfolio (con protección contra división por cero)
        prev_value = self.portfolio_history[-1]
        if prev_value <= 0:
            return -10.0  # Penalización fuerte si perdemos todo

        returns = (self.portfolio_value - prev_value) / prev_value

        # Penalizar alta volatilidad (últimos 30 días)
        if len(self.portfolio_history) >= 30:
            # Calcular returns de los últimos 30 períodos
            recent_values = np.array(self.portfolio_history[-30:])

            # Filtrar valores <= 0 para evitar divisiones por cero
            mask = recent_values[:-1] > 0
            if mask.sum() > 0:
                recent_returns = np.diff(recent_values)[mask] / recent_values[:-1][mask]
                volatility = np.std(recent_returns)

                # Sharpe-like reward
                if volatility > 0:
                    reward = returns / (volatility + 1e-6)
                else:
                    reward = returns
            else:
                reward = returns
        else:
            reward = returns

        # Penalizar drawdown
        max_value = max(self.portfolio_history)
        if max_value > 0 and self.portfolio_value < max_value:
            drawdown = (max_value - self.portfolio_value) / max_value
            reward -= drawdown * 0.5

        return reward


class QLearningAgent:
    """Agente Q-Learning para trading"""

    def __init__(
        self,
        n_actions: int = 3,
        learning_rate: float = 0.001,
        discount_factor: float = 0.95,
        epsilon: float = 1.0,
        epsilon_decay: float = 0.995,
        epsilon_min: float = 0.01
    ):
        self.logger = get_logger("QLearningAgent")

        self.n_actions = n_actions
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min

        # Q-table (usaremos diccionario con discretización de estados)
        self.q_table = defaultdict(lambda: np.zeros(n_actions))

        # Historial de training
        self.training_history = {
            'episode': [],
            'total_reward': [],
            'epsilon': [],
            'portfolio_value': []
        }

    def _discretize_state(self, state: np.ndarray) -> tuple:
        """
        Discretiza estado continuo para Q-table

        Estado: [hmm_state, returns, volatility, vix, position, portfolio_pct_change]
        """
        hmm_state = int(state[0])
        returns_bin = np.digitize(state[1], bins=[-2, -1, 0, 1, 2])
        volatility_bin = np.digitize(state[2], bins=[-1, 0, 1, 2])
        vix_bin = np.digitize(state[3], bins=[-1, 0, 1, 2])
        position = int(state[4] + 1)  # -1,0,1 → 0,1,2
        portfolio_bin = np.digitize(state[5], bins=[-0.1, -0.05, 0, 0.05, 0.1])

        return (hmm_state, returns_bin, volatility_bin, vix_bin, position, portfolio_bin)

    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        """Selecciona acción usando epsilon-greedy"""
        state_key = self._discretize_state(state)

        # Exploración vs explotación
        if training and np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)
        else:
            return np.argmax(self.q_table[state_key])

    def update(self, state: np.ndarray, action: int, reward: float,
               next_state: np.ndarray, done: bool):
        """Actualiza Q-table con Q-Learning"""
        state_key = self._discretize_state(state)

        if not done:
            next_state_key = self._discretize_state(next_state)
            next_max = np.max(self.q_table[next_state_key])

            # Q-Learning update
            target = reward + self.gamma * next_max
        else:
            target = reward

        # Actualizar Q-value
        self.q_table[state_key][action] += self.lr * (target - self.q_table[state_key][action])

    def train(self, env: TradingEnvironment, n_episodes: int = 100):
        """Entrena el agente"""
        self.logger.info("=" * 80)
        self.logger.info("🎓 ENTRENANDO AGENTE Q-LEARNING")
        self.logger.info("=" * 80)
        self.logger.info(f"\nEpisodios: {n_episodes}")
        self.logger.info(f"Learning rate: {self.lr}")
        self.logger.info(f"Discount factor: {self.gamma}")
        self.logger.info(f"Epsilon inicial: {self.epsilon}")
        self.logger.info("")

        for episode in range(n_episodes):
            state = env.reset()
            done = False
            total_reward = 0

            while not done:
                # Seleccionar acción
                action = self.select_action(state, training=True)

                # Ejecutar acción
                next_state, reward, done, info = env.step(action)

                # Actualizar Q-table
                if not done:
                    self.update(state, action, reward, next_state, done)

                total_reward += reward
                state = next_state

            # Decay epsilon
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

            # Guardar historial
            self.training_history['episode'].append(episode)
            self.training_history['total_reward'].append(total_reward)
            self.training_history['epsilon'].append(self.epsilon)
            self.training_history['portfolio_value'].append(env.portfolio_value)

            # Log cada 10 episodios
            if (episode + 1) % 10 == 0:
                avg_reward = np.mean(self.training_history['total_reward'][-10:])
                avg_value = np.mean(self.training_history['portfolio_value'][-10:])

                self.logger.info(
                    f"Episodio {episode + 1:3d}/{n_episodes} | "
                    f"Avg Reward: {avg_reward:8.4f} | "
                    f"Avg Portfolio: ${avg_value:10,.2f} | "
                    f"Epsilon: {self.epsilon:.4f}"
                )

        self.logger.info("")
        self.logger.info("✅ Entrenamiento completado")

    def evaluate(self, env: TradingEnvironment) -> Dict:
        """Evalúa el agente (sin exploración)"""
        state = env.reset()
        done = False

        while not done:
            action = self.select_action(state, training=False)
            next_state, reward, done, info = env.step(action)
            state = next_state

        return {
            'portfolio_value': env.portfolio_value,
            'portfolio_history': env.portfolio_history,
            'action_history': env.action_history,
            'reward_history': env.reward_history
        }


class TradingMetrics:
    """Calcula métricas de trading"""

    @staticmethod
    def calculate_returns(portfolio_values: list) -> np.ndarray:
        """Calcula returns"""
        returns = np.diff(portfolio_values) / np.array(portfolio_values[:-1])
        return returns

    @staticmethod
    def sharpe_ratio(returns: np.ndarray, risk_free_rate: float = 0.02) -> float:
        """Calcula Sharpe Ratio (anualizado)"""
        if len(returns) == 0 or np.std(returns) == 0:
            return 0.0

        excess_returns = returns - risk_free_rate / 252  # Daily risk-free rate
        sharpe = np.mean(excess_returns) / np.std(excess_returns) * np.sqrt(252)
        return sharpe

    @staticmethod
    def sortino_ratio(returns: np.ndarray, risk_free_rate: float = 0.02) -> float:
        """Calcula Sortino Ratio (solo penaliza downside)"""
        if len(returns) == 0:
            return 0.0

        excess_returns = returns - risk_free_rate / 252
        downside_returns = returns[returns < 0]

        if len(downside_returns) == 0 or np.std(downside_returns) == 0:
            return 0.0

        sortino = np.mean(excess_returns) / np.std(downside_returns) * np.sqrt(252)
        return sortino

    @staticmethod
    def maximum_drawdown(portfolio_values: list) -> float:
        """Calcula Maximum Drawdown"""
        cummax = np.maximum.accumulate(portfolio_values)
        drawdowns = (np.array(portfolio_values) - cummax) / cummax
        return abs(np.min(drawdowns))

    @staticmethod
    def calmar_ratio(returns: np.ndarray, portfolio_values: list) -> float:
        """Calcula Calmar Ratio (return / max drawdown)"""
        total_return = (portfolio_values[-1] - portfolio_values[0]) / portfolio_values[0]
        mdd = TradingMetrics.maximum_drawdown(portfolio_values)

        if mdd == 0:
            return 0.0

        return total_return / mdd

    @staticmethod
    def win_rate(returns: np.ndarray) -> float:
        """Calcula Win Rate (% de días positivos)"""
        if len(returns) == 0:
            return 0.0

        wins = np.sum(returns > 0)
        return wins / len(returns)

    @staticmethod
    def total_return(portfolio_values: list) -> float:
        """Calcula Total Return"""
        return (portfolio_values[-1] - portfolio_values[0]) / portfolio_values[0]

    @staticmethod
    def calculate_all_metrics(portfolio_values: list, risk_free_rate: float = 0.02) -> Dict:
        """Calcula todas las métricas"""
        returns = TradingMetrics.calculate_returns(portfolio_values)

        metrics = {
            'Total Return': TradingMetrics.total_return(portfolio_values),
            'Sharpe Ratio': TradingMetrics.sharpe_ratio(returns, risk_free_rate),
            'Sortino Ratio': TradingMetrics.sortino_ratio(returns, risk_free_rate),
            'Maximum Drawdown': TradingMetrics.maximum_drawdown(portfolio_values),
            'Calmar Ratio': TradingMetrics.calmar_ratio(returns, portfolio_values),
            'Win Rate': TradingMetrics.win_rate(returns),
            'Final Portfolio Value': portfolio_values[-1],
            'Total Days': len(portfolio_values)
        }

        return metrics


def main():
    """Función principal de entrenamiento y evaluación"""
    logger = get_logger("Main")

    # Cargar datos con estados HMM
    logger.info("=" * 80)
    logger.info("🚀 AGENTE RL PARA TRADING DE BAP")
    logger.info("=" * 80)
    logger.info("")

    df = pd.read_csv('data/processed/hmm_dataset_with_states_corrected.csv')
    df['fecha'] = pd.to_datetime(df['fecha'])

    logger.info(f"✅ Dataset cargado: {df.shape}")
    logger.info(f"📅 Rango: {df['fecha'].min().date()} a {df['fecha'].max().date()}")
    logger.info("")

    # Split train/validation/test (70/15/15)
    n = len(df)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

    df_train = df.iloc[:train_end]
    df_val = df.iloc[train_end:val_end]
    df_test = df.iloc[val_end:]

    logger.info("📊 Data Split:")
    logger.info(f"   • Train:      {len(df_train)} días ({df_train['fecha'].min().date()} a {df_train['fecha'].max().date()})")
    logger.info(f"   • Validation: {len(df_val)} días ({df_val['fecha'].min().date()} a {df_val['fecha'].max().date()})")
    logger.info(f"   • Test:       {len(df_test)} días ({df_test['fecha'].min().date()} a {df_test['fecha'].max().date()})")
    logger.info("")

    # Crear entornos
    env_train = TradingEnvironment(df_train, initial_capital=10000.0)
    env_val = TradingEnvironment(df_val, initial_capital=10000.0)
    env_test = TradingEnvironment(df_test, initial_capital=10000.0)

    # Crear agente
    agent = QLearningAgent(
        n_actions=3,
        learning_rate=0.001,
        discount_factor=0.95,
        epsilon=1.0,
        epsilon_decay=0.995,
        epsilon_min=0.01
    )

    # Entrenar
    agent.train(env_train, n_episodes=100)

    # Evaluar en validation
    logger.info("\n" + "=" * 80)
    logger.info("📊 EVALUACIÓN EN VALIDATION SET")
    logger.info("=" * 80)

    val_results = agent.evaluate(env_val)
    val_metrics = TradingMetrics.calculate_all_metrics(val_results['portfolio_history'])

    logger.info("\n📈 Métricas de Trading (Validation):")
    for metric, value in val_metrics.items():
        if 'Ratio' in metric or 'Rate' in metric or 'Return' in metric or 'Drawdown' in metric:
            logger.info(f"   • {metric:25s}: {value:10.4f}")
        else:
            logger.info(f"   • {metric:25s}: ${value:10,.2f}" if 'Value' in metric else f"   • {metric:25s}: {value}")

    # Evaluar en test
    logger.info("\n" + "=" * 80)
    logger.info("📊 EVALUACIÓN EN TEST SET")
    logger.info("=" * 80)

    test_results = agent.evaluate(env_test)
    test_metrics = TradingMetrics.calculate_all_metrics(test_results['portfolio_history'])

    logger.info("\n📈 Métricas de Trading (Test):")
    for metric, value in test_metrics.items():
        if 'Ratio' in metric or 'Rate' in metric or 'Return' in metric or 'Drawdown' in metric:
            logger.info(f"   • {metric:25s}: {value:10.4f}")
        else:
            logger.info(f"   • {metric:25s}: ${value:10,.2f}" if 'Value' in metric else f"   • {metric:25s}: {value}")

    logger.info("\n" + "=" * 80)
    logger.info("✅ ENTRENAMIENTO Y EVALUACIÓN COMPLETADOS")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
