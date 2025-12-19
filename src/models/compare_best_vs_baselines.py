"""
Compara Mejor Agente RL (Tuned) vs 9 Baselines (Total 10 Modelos)
=================================================================
Genera logs detallados de ejecución y métricas financieras comparativas.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from src.utils.logger import get_logger

# Importar clases necesarias
from src.models.rl_trading_agent import TradingEnvironment, QLearningAgent, TradingMetrics
from src.models.baseline_comparison import BaselineStrategies

# Configuración visual
plt.style.use('seaborn-v0_8-darkgrid')
# Colores para las 10 estrategias
COLORS = plt.cm.tab10(np.linspace(0, 1, 10))

class ExtraStrategies:
    """Implementación de estrategias técnicas adicionales."""
    def __init__(self, df, initial_capital=10000.0):
        self.df = df.copy()
        self.price_col = 'close' if 'close' in self.df.columns else 'Adj Close'
        if self.price_col not in self.df.columns:
            cols = [c for c in self.df.columns if c not in ['fecha', 'Date']]
            self.price_col = cols[0]
        self.prices = self.df[self.price_col].values
        self.initial_capital = initial_capital

    def _simulate_signals(self, signals):
        capital = self.initial_capital
        position = 0
        portfolio_history = []
        
        for i in range(len(self.prices)):
            price = self.prices[i]
            signal = signals[i]
            if signal == 1 and capital > 0: # Buy
                shares = capital / price
                position += shares
                capital = 0
            elif signal == -1 and position > 0: # Sell
                capital += position * price
                position = 0
            total_value = capital + (position * price)
            portfolio_history.append(total_value)
        return portfolio_history

    def rsi_strategy(self, window=14, low=30, high=70):
        delta = pd.Series(self.prices).diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        signals = np.zeros(len(self.prices))
        signals[rsi < low] = 1
        signals[rsi > high] = -1
        return self._simulate_signals(signals)

    def bollinger_bands(self, window=20, std_dev=2):
        sma = pd.Series(self.prices).rolling(window).mean()
        std = pd.Series(self.prices).rolling(window).std()
        upper = sma + (std * std_dev)
        lower = sma - (std * std_dev)
        signals = np.zeros(len(self.prices))
        signals[self.prices < lower] = 1
        signals[self.prices > upper] = -1
        return self._simulate_signals(signals)

    def macd(self, fast=12, slow=26, signal=9):
        exp1 = pd.Series(self.prices).ewm(span=fast, adjust=False).mean()
        exp2 = pd.Series(self.prices).ewm(span=slow, adjust=False).mean()
        macd = exp1 - exp2
        sig = macd.ewm(span=signal, adjust=False).mean()
        signals = np.zeros(len(self.prices))
        signals[macd > sig] = 1
        signals[macd < sig] = -1
        return self._simulate_signals(signals)

    def momentum(self, period=10):
        mom = pd.Series(self.prices).diff(period)
        signals = np.zeros(len(self.prices))
        signals[mom > 0] = 1
        signals[mom < 0] = -1
        return self._simulate_signals(signals)

    def mean_reversion(self, window=50, threshold=0.05):
        sma = pd.Series(self.prices).rolling(window).mean()
        dist = (self.prices - sma) / sma
        signals = np.zeros(len(self.prices))
        signals[dist < -threshold] = 1
        signals[dist > threshold] = -1
        return self._simulate_signals(signals)

def run_strategy_with_log(logger, name, strategy_func, initial_capital=10000.0, **kwargs):
    """Ejecuta una estrategia y loguea los resultados con el formato solicitado."""
    logger.info(f"\n📊 Ejecutando: {name}")
    
    # Ejecutar la función
    result = strategy_func(**kwargs)
    
    # Manejar si devuelve dict (Baselines) o lista (Extra)
    if isinstance(result, dict) and 'portfolio_history' in result:
        portfolio = result['portfolio_history']
    else:
        portfolio = result
        
    final_val = portfolio[-1]
    ret = (final_val - initial_capital) / initial_capital * 100
    
    logger.info(f"   • Capital inicial: ${initial_capital:,.2f}")
    logger.info(f"   • Capital final:   ${final_val:,.2f}")
    logger.info(f"   • Return:          {ret:.2f}%")
    
    return portfolio

def main():
    logger = get_logger(__name__)
    logger.info("="*80)
    logger.info("COMPARACIÓN AGENTE RL vs 9 ESTRATEGIAS (10 MODELOS TOTAL)")
    logger.info("="*80)

    # 1. Cargar datos
    project_root = Path(__file__).parent.parent.parent
    data_path = project_root / 'data' / 'processed' / 'hmm_dataset_with_states_corrected.csv'
    
    if not data_path.exists():
        logger.error(f"No se encuentra: {data_path}")
        return

    df = pd.read_csv(data_path)
    df['fecha'] = pd.to_datetime(df['fecha'])
    logger.info(f"✅ Datos cargados: {len(df)} registros")

    # Split
    train_size = int(len(df) * 0.70)
    train_df = df.iloc[:train_size].copy()
    test_df = df.iloc[train_size:].copy()

    # =========================================================================
    # 1. RL AGENT
    # =========================================================================
    logger.info("\n🛠️  Entrenando Agente RL (Modelo 1/10)...")
    
    # Configuración manual de logs para simular el formato solicitado si la clase no lo hace
    logger.info("="*80)
    logger.info("🎓 ENTRENANDO AGENTE Q-LEARNING")
    logger.info("="*80)
    logger.info("\nEpisodios: 200")
    logger.info("Learning rate: 0.001")
    logger.info("Discount factor: 0.99")
    logger.info("Epsilon inicial: 1.0\n")

    agent = QLearningAgent(n_actions=3, learning_rate=0.001, discount_factor=0.99, epsilon=1.0)
    agent.train(TradingEnvironment(train_df), n_episodes=200)
    logger.info("\n✅ Entrenamiento completado")
    
    rl_res = agent.evaluate(TradingEnvironment(test_df))
    rl_portfolio = rl_res['portfolio_history']
    
    # Mostrar métricas del RL igual que los demás
    final_rl = rl_portfolio[-1]
    ret_rl = (final_rl - 10000)/10000*100
    logger.info(f"\n📊 Ejecutando: RL Agent (Tuned)")
    logger.info(f"   • Capital inicial: $10,000.00")
    logger.info(f"   • Capital final:   ${final_rl:,.2f}")
    logger.info(f"   • Return:          {ret_rl:.2f}%")

    # =========================================================================
    # 2. BASELINES ESTÁNDAR
    # =========================================================================
    logger.info("\n⚙️  Ejecutando Baselines estándar (Modelos 2-5/10)...")
    base = BaselineStrategies(test_df, 10000.0)
    
    bh_port = run_strategy_with_log(logger, "Buy-and-Hold", base.buy_and_hold)
    rnd_port = run_strategy_with_log(logger, "Random Strategy", base.random_strategy, seed=42)
    ma_port = run_strategy_with_log(logger, "MA Crossover (SMA20/50)", base.moving_average_crossover)
    hmm_port = run_strategy_with_log(logger, "HMM States Only", base.hmm_states_only)

    # =========================================================================
    # 3. EXTRA STRATEGIES
    # =========================================================================
    logger.info("\n⚙️  Ejecutando Estrategias Técnicas Extra (Modelos 6-10/10)...")
    extra = ExtraStrategies(test_df, 10000.0)
    
    rsi_port = run_strategy_with_log(logger, "RSI Strategy", extra.rsi_strategy)
    boll_port = run_strategy_with_log(logger, "Bollinger Bands", extra.bollinger_bands)
    macd_port = run_strategy_with_log(logger, "MACD Trend", extra.macd)
    mom_port = run_strategy_with_log(logger, "Momentum (ROC)", extra.momentum)
    mr_port = run_strategy_with_log(logger, "Mean Reversion", extra.mean_reversion)

    # =========================================================================
    # CONSOLIDAR RESULTADOS
    # =========================================================================
    all_strats = {
        '1. RL Agent (Tuned)': rl_portfolio,
        '2. Buy & Hold': bh_port,
        '3. HMM Only': hmm_port,
        '4. MA Crossover': ma_port,
        '5. RSI Strategy': rsi_port,
        '6. Bollinger Bands': boll_port,
        '7. MACD Trend': macd_port,
        '8. Momentum (ROC)': mom_port,
        '9. Mean Reversion': mr_port,
        '10. Random': rnd_port
    }

    results = []
    logger.info(f"\n{'='*80}")
    logger.info("📈 RESULTADOS COMPARATIVOS (TOP 10)")
    logger.info(f"{'='*80}")

    for name, port in all_strats.items():
        metrics = TradingMetrics.calculate_all_metrics(port)
        results.append({
            'Strategy': name,
            'Total Return': metrics['Total Return'] * 100,
            'Sharpe Ratio': metrics['Sharpe Ratio'],
            'Max Drawdown': metrics['Maximum Drawdown'] * 100
        })

    df_res = pd.DataFrame(results).sort_values('Sharpe Ratio', ascending=False)
    
    # Imprimir tabla limpia
    print("\n" + df_res.to_string(index=False))

    # Guardar CSV
    out_dir = Path('results/final_evaluation')
    out_dir.mkdir(parents=True, exist_ok=True)
    df_res.to_csv(out_dir / 'comparison_10_models.csv', index=False)

    # =========================================================================
    # GRÁFICOS
    # =========================================================================
    logger.info("\n📊 Generando gráficos...")
    
    # 1. Evolución
    plt.figure(figsize=(14, 7))
    dates = test_df['fecha'].values
    for name, port in all_strats.items():
        rets = [(v - 10000)/10000*100 for v in port]
        lw = 3 if 'RL' in name else 1.5
        alpha = 1.0 if 'RL' in name else 0.6
        plt.plot(dates, rets, label=name, linewidth=lw, alpha=alpha)
    
    plt.title('Comparación: Agente RL vs 9 Estrategias', fontsize=14, fontweight='bold')
    plt.ylabel('Retorno Acumulado (%)')
    plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(out_dir / '10_models_evolution.png', dpi=300)
    plt.close()

    # 2. Sharpe Barplot (Corrección del warning)
    plt.figure(figsize=(10, 6))
    # Asignamos 'hue' a Strategy y ponemos legend=False para evitar el warning
    sns.barplot(data=df_res, x='Sharpe Ratio', y='Strategy', hue='Strategy', palette='viridis', legend=False)
    plt.title('Ranking por Sharpe Ratio', fontsize=14)
    plt.tight_layout()
    plt.savefig(out_dir / '10_models_sharpe.png', dpi=300)
    plt.close()

    logger.info(f"\n✅ Todo listo. Resultados guardados en: {out_dir}")

if __name__ == "__main__":
    main()