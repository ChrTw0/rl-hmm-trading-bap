"""
Hidden Markov Model (HMM) para Trading de BAP
==============================================

Implementa un HMM con 3 estados ocultos para identificar regímenes de mercado:
- Estado 0: Bearish (mercado bajista)
- Estado 1: Sideways (mercado lateral)
- Estado 2: Bullish (mercado alcista)

Usa 5 observables:
- bap_return_z (retornos normalizados)
- bap_volatility_z (volatilidad normalizada)
- bap_volume_norm_z (volumen normalizado)
- news_sentiment_mean_z (sentiment de noticias)
- vix_z (índice de volatilidad VIX)

Algoritmos:
- Entrenamiento: Baum-Welch (Expectation-Maximization)
- Decodificación: Viterbi
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys
import os
import pickle
from datetime import datetime

# HMM library
from hmmlearn import hmm

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from utils.logger import get_logger

# Configuración
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


class HMMTrainer:
    """Entrenador de Hidden Markov Model para trading"""

    def __init__(
        self,
        n_states: int = 3,
        n_iter: int = 100,
        random_state: int = 42
    ):
        self.logger = get_logger("HMMTrainer")
        self.n_states = n_states
        self.n_iter = n_iter
        self.random_state = random_state

        # Paths
        self.data_path = Path('data/processed/hmm_dataset.csv')
        self.output_dir = Path('models/hmm_results')
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Data
        self.df = None
        self.observations = None
        self.dates = None

        # Model
        self.model = None
        self.states = None
        self.log_likelihood = None

        # State names
        self.state_names = {
            0: "Bearish",
            1: "Sideways",
            2: "Bullish"
        }

    def load_data(self):
        """Carga dataset HMM y matriz de observables"""
        self.logger.info("=" * 80)
        self.logger.info("🚀 ENTRENAMIENTO DE HIDDEN MARKOV MODEL (HMM)")
        self.logger.info("=" * 80)
        self.logger.info("")

        # Cargar dataset
        self.df = pd.read_csv(self.data_path)
        self.df['fecha'] = pd.to_datetime(self.df['fecha'])

        # Extraer observables
        observable_cols = [
            'bap_return_z',
            'bap_volatility_z',
            'bap_volume_norm_z',
            'news_sentiment_mean_z',
            'vix_z'
        ]

        self.observations = self.df[observable_cols].values
        self.dates = self.df['fecha'].values

        self.logger.info(f"✅ Dataset cargado:")
        self.logger.info(f"   • Registros:   {len(self.observations)}")
        self.logger.info(f"   • Observables: {self.observations.shape[1]}")
        self.logger.info(f"   • Rango:       {self.df['fecha'].min().date()} a {self.df['fecha'].max().date()}")
        self.logger.info("")

        return self.observations

    def initialize_model(self):
        """Inicializa el modelo HMM con parámetros iniciales"""
        self.logger.info("=" * 80)
        self.logger.info("🔧 INICIALIZANDO MODELO HMM")
        self.logger.info("=" * 80)

        # Crear modelo Gaussian HMM
        self.model = hmm.GaussianHMM(
            n_components=self.n_states,
            covariance_type="full",  # Matriz de covarianza completa
            n_iter=self.n_iter,
            random_state=self.random_state,
            verbose=True
        )

        self.logger.info(f"\n📊 Configuración del modelo:")
        self.logger.info(f"   • Estados ocultos:   {self.n_states}")
        self.logger.info(f"   • Tipo covarianza:   full")
        self.logger.info(f"   • Iteraciones max:   {self.n_iter}")
        self.logger.info(f"   • Random state:      {self.random_state}")
        self.logger.info("")

        # Inicializar con valores razonables basados en análisis previo
        # Priors uniformes para empezar (1/3 cada estado)
        self.model.startprob_ = np.array([1/3, 1/3, 1/3])

        # Matriz de transición inicial (favoreciendo persistencia)
        # Asumimos que los estados tienden a persistir
        self.model.transmat_ = np.array([
            [0.70, 0.20, 0.10],  # Bearish -> Bearish (70%), Sideways (20%), Bullish (10%)
            [0.15, 0.70, 0.15],  # Sideways -> Sideways (70%), Bearish/Bullish (15%)
            [0.10, 0.20, 0.70]   # Bullish -> Bullish (70%), Sideways (20%), Bearish (10%)
        ])

        # Medias iniciales (basadas en intuición)
        # Bearish: returns negativos, volatilidad alta, VIX alto
        # Sideways: returns ~0, volatilidad media, VIX medio
        # Bullish: returns positivos, volatilidad baja, VIX bajo
        self.model.means_ = np.array([
            [-0.5, 1.0, 0.0, -0.2, 1.0],   # Bearish: returns-, vol+, VIX+
            [0.0, 0.0, 0.0, 0.0, 0.0],     # Sideways: todo neutral
            [0.5, -0.5, 0.0, 0.2, -0.5]    # Bullish: returns+, vol-, VIX-
        ])

        self.logger.info("✅ Modelo inicializado con parámetros heurísticos")

        return self.model

    def train_model(self):
        """Entrena el HMM con Baum-Welch (EM algorithm)"""
        self.logger.info("")
        self.logger.info("=" * 80)
        self.logger.info("🎓 ENTRENANDO HMM CON BAUM-WELCH")
        self.logger.info("=" * 80)
        self.logger.info("")

        self.logger.info("⏳ Entrenando... (esto puede tomar 1-2 minutos)")
        self.logger.info("")

        # Fit del modelo
        self.model.fit(self.observations)

        # Log-likelihood final
        self.log_likelihood = self.model.score(self.observations)

        self.logger.info("")
        self.logger.info("✅ ENTRENAMIENTO COMPLETADO")
        self.logger.info(f"   • Log-Likelihood: {self.log_likelihood:.2f}")
        self.logger.info(f"   • Convergencia:   {'Sí' if self.model.monitor_.converged else 'No (iteraciones máximas)'}")
        self.logger.info("")

        return self.model

    def decode_states(self):
        """Decodifica secuencia de estados con Viterbi"""
        self.logger.info("=" * 80)
        self.logger.info("🔍 DECODIFICANDO ESTADOS CON VITERBI")
        self.logger.info("=" * 80)

        # Algoritmo de Viterbi
        self.states = self.model.predict(self.observations)

        # Agregar a DataFrame
        self.df['hmm_state'] = self.states
        self.df['hmm_state_name'] = self.df['hmm_state'].map(self.state_names)

        # Estadísticas de estados
        state_counts = self.df['hmm_state'].value_counts().sort_index()
        state_pcts = (state_counts / len(self.df) * 100).round(2)

        self.logger.info(f"\n📊 Distribución de estados:")
        for state_id in range(self.n_states):
            count = state_counts.get(state_id, 0)
            pct = state_pcts.get(state_id, 0)
            name = self.state_names[state_id]

            self.logger.info(f"   • Estado {state_id} ({name:8s}): {count:4d} días ({pct:5.2f}%)")

        self.logger.info("")
        self.logger.info("✅ Estados decodificados")

        return self.states

    def analyze_learned_parameters(self):
        """Analiza parámetros aprendidos por el HMM"""
        self.logger.info("")
        self.logger.info("=" * 80)
        self.logger.info("📊 PARÁMETROS APRENDIDOS POR EL HMM")
        self.logger.info("=" * 80)

        # 1. Matriz de transición
        self.logger.info("\n1️⃣ Matriz de Transición (A):")
        self.logger.info("   Probabilidades de transitar de estado i → j\n")

        transmat_df = pd.DataFrame(
            self.model.transmat_,
            index=[self.state_names[i] for i in range(self.n_states)],
            columns=[self.state_names[i] for i in range(self.n_states)]
        )

        self.logger.info(transmat_df.to_string())

        # 2. Medias de observables por estado
        self.logger.info("\n2️⃣ Medias de Observables por Estado (μ):")

        observable_names = ['return', 'volatility', 'volume', 'sentiment', 'vix']
        means_df = pd.DataFrame(
            self.model.means_,
            index=[self.state_names[i] for i in range(self.n_states)],
            columns=observable_names
        )

        self.logger.info("")
        self.logger.info(means_df.to_string())

        # 3. Interpretación de estados
        self.logger.info("\n3️⃣ Interpretación de Estados:")

        for state_id in range(self.n_states):
            name = self.state_names[state_id]
            means = self.model.means_[state_id]

            self.logger.info(f"\n   📌 Estado {state_id} ({name}):")
            self.logger.info(f"      • Returns:    {means[0]:7.4f}  ({'↑ Positivo' if means[0] > 0 else '↓ Negativo'})")
            self.logger.info(f"      • Volatility: {means[1]:7.4f}  ({'↑ Alta' if means[1] > 0 else '↓ Baja'})")
            self.logger.info(f"      • Volume:     {means[2]:7.4f}")
            self.logger.info(f"      • Sentiment:  {means[3]:7.4f}  ({'😊 Positivo' if means[3] > 0 else '😟 Negativo'})")
            self.logger.info(f"      • VIX:        {means[4]:7.4f}  ({'⚠️ Alto' if means[4] > 0 else '✅ Bajo'})")

        # Guardar parámetros
        params = {
            'transmat': self.model.transmat_,
            'means': self.model.means_,
            'covars': self.model.covars_,
            'startprob': self.model.startprob_,
            'log_likelihood': self.log_likelihood
        }

        with open(self.output_dir / 'hmm_parameters.pkl', 'wb') as f:
            pickle.dump(params, f)

        self.logger.info(f"\n💾 Parámetros guardados en: {self.output_dir / 'hmm_parameters.pkl'}")

        return transmat_df, means_df

    def evaluate_states(self):
        """Evalúa calidad de estados identificados"""
        self.logger.info("")
        self.logger.info("=" * 80)
        self.logger.info("🎯 EVALUACIÓN DE ESTADOS")
        self.logger.info("=" * 80)

        # Calcular returns promedio por estado
        state_stats = self.df.groupby('hmm_state').agg({
            'bap_close': ['mean', 'std'],
            'bap_return_z': ['mean', 'std'],
            'bap_volatility_z': ['mean'],
            'vix_z': ['mean']
        }).round(4)

        self.logger.info("\n📊 Estadísticas por Estado:")
        self.logger.info("")
        self.logger.info(state_stats.to_string())

        # Calcular retorno promedio real (sin normalizar)
        self.logger.info("\n📈 Retornos Diarios Reales por Estado:")

        for state_id in range(self.n_states):
            state_mask = self.df['hmm_state'] == state_id
            returns_real = self.df.loc[state_mask, 'bap_close'].pct_change().dropna()

            mean_return = returns_real.mean() * 100  # En porcentaje
            std_return = returns_real.std() * 100

            name = self.state_names[state_id]

            self.logger.info(f"   • {name:8s}: {mean_return:6.3f}% ± {std_return:5.3f}%")

        # Duración promedio en cada estado
        self.logger.info("\n⏱️ Duración Promedio en cada Estado:")

        state_durations = []
        current_state = self.states[0]
        duration = 1

        for state in self.states[1:]:
            if state == current_state:
                duration += 1
            else:
                state_durations.append((current_state, duration))
                current_state = state
                duration = 1

        # Último estado
        state_durations.append((current_state, duration))

        # Calcular duración promedio por estado
        for state_id in range(self.n_states):
            durations = [d for s, d in state_durations if s == state_id]
            if durations:
                avg_duration = np.mean(durations)
                max_duration = np.max(durations)
                name = self.state_names[state_id]

                self.logger.info(f"   • {name:8s}: {avg_duration:.1f} días (max: {max_duration} días)")

        # Guardar evaluación
        eval_results = {
            'state_stats': state_stats,
            'state_durations': state_durations
        }

        with open(self.output_dir / 'hmm_evaluation.pkl', 'wb') as f:
            pickle.dump(eval_results, f)

        return state_stats

    def create_visualizations(self):
        """Crea visualizaciones del HMM"""
        self.logger.info("")
        self.logger.info("=" * 80)
        self.logger.info("📊 CREANDO VISUALIZACIONES")
        self.logger.info("=" * 80)

        # 1. Serie temporal con estados
        self.logger.info("\n1️⃣ Creando serie temporal con estados...")

        fig, axes = plt.subplots(3, 1, figsize=(16, 10))

        # Subplot 1: Precio BAP con estados (fondo coloreado)
        ax1 = axes[0]

        # Colorear fondo según estado
        state_colors = {0: 'red', 1: 'gray', 2: 'green'}
        alpha = 0.2

        for i in range(len(self.df) - 1):
            state = self.df.iloc[i]['hmm_state']
            color = state_colors[state]

            ax1.axvspan(
                self.df.iloc[i]['fecha'],
                self.df.iloc[i + 1]['fecha'],
                facecolor=color,
                alpha=alpha
            )

        # Precio BAP
        ax1.plot(self.df['fecha'], self.df['bap_close'], color='black', linewidth=1.5, label='BAP Close')
        ax1.set_title('BAP Price con Estados HMM', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Precio (USD)')
        ax1.legend(loc='upper left')
        ax1.grid(True, alpha=0.3)

        # Subplot 2: VIX con estados
        ax2 = axes[1]

        for i in range(len(self.df) - 1):
            state = self.df.iloc[i]['hmm_state']
            color = state_colors[state]

            ax2.axvspan(
                self.df.iloc[i]['fecha'],
                self.df.iloc[i + 1]['fecha'],
                facecolor=color,
                alpha=alpha
            )

        # Cargar VIX original (desnormalizar)
        vix_original = self.df['vix_z'] * 7.9131 + 20.9877  # μ=20.99, σ=7.91
        ax2.plot(self.df['fecha'], vix_original, color='orange', linewidth=1.2, label='VIX')
        ax2.axhline(y=30, color='red', linestyle='--', linewidth=1, alpha=0.5, label='VIX Panic (30)')
        ax2.set_title('VIX (Volatility Index) con Estados HMM', fontsize=14, fontweight='bold')
        ax2.set_ylabel('VIX')
        ax2.legend(loc='upper left')
        ax2.grid(True, alpha=0.3)

        # Subplot 3: Estados HMM
        ax3 = axes[2]

        state_numeric = self.df['hmm_state'].values
        colors = [state_colors[s] for s in state_numeric]

        ax3.scatter(self.df['fecha'], state_numeric, c=colors, alpha=0.6, s=10)
        ax3.set_yticks([0, 1, 2])
        ax3.set_yticklabels(['Bearish', 'Sideways', 'Bullish'])
        ax3.set_title('Secuencia de Estados HMM', fontsize=14, fontweight='bold')
        ax3.set_ylabel('Estado')
        ax3.set_xlabel('Fecha')
        ax3.grid(True, alpha=0.3, axis='x')

        plt.tight_layout()
        plt.savefig(self.output_dir / 'hmm_states_timeseries.png', dpi=300, bbox_inches='tight')
        plt.close()

        self.logger.info(f"   ✅ Guardado: {self.output_dir / 'hmm_states_timeseries.png'}")

        # 2. Matriz de transición (heatmap)
        self.logger.info("\n2️⃣ Creando matriz de transición...")

        fig, ax = plt.subplots(figsize=(8, 6))

        sns.heatmap(
            self.model.transmat_,
            annot=True,
            fmt='.3f',
            cmap='YlOrRd',
            square=True,
            linewidths=1,
            xticklabels=['Bearish', 'Sideways', 'Bullish'],
            yticklabels=['Bearish', 'Sideways', 'Bullish'],
            ax=ax,
            cbar_kws={'label': 'Probabilidad'}
        )

        ax.set_title('Matriz de Transición de Estados HMM', fontsize=14, fontweight='bold')
        ax.set_xlabel('Estado Siguiente')
        ax.set_ylabel('Estado Actual')

        plt.tight_layout()
        plt.savefig(self.output_dir / 'hmm_transition_matrix.png', dpi=300, bbox_inches='tight')
        plt.close()

        self.logger.info(f"   ✅ Guardado: {self.output_dir / 'hmm_transition_matrix.png'}")

        # 3. Distribuciones de observables por estado
        self.logger.info("\n3️⃣ Creando distribuciones por estado...")

        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()

        observables = ['bap_return_z', 'bap_volatility_z', 'bap_volume_norm_z', 'news_sentiment_mean_z', 'vix_z']
        titles = ['Returns', 'Volatility', 'Volume', 'Sentiment', 'VIX']

        for i, (obs, title) in enumerate(zip(observables, titles)):
            ax = axes[i]

            for state_id in range(self.n_states):
                state_mask = self.df['hmm_state'] == state_id
                data = self.df.loc[state_mask, obs]

                ax.hist(data, bins=30, alpha=0.5, label=self.state_names[state_id], density=True)

            ax.set_title(f'{title} por Estado', fontsize=11, fontweight='bold')
            ax.set_xlabel('Valor (Z-score)')
            ax.set_ylabel('Densidad')
            ax.legend()
            ax.grid(True, alpha=0.3)

        # Ocultar subplot extra
        axes[-1].axis('off')

        plt.tight_layout()
        plt.savefig(self.output_dir / 'hmm_observable_distributions.png', dpi=300, bbox_inches='tight')
        plt.close()

        self.logger.info(f"   ✅ Guardado: {self.output_dir / 'hmm_observable_distributions.png'}")

        # 4. Diagrama de estados (red de transiciones)
        self.logger.info("\n4️⃣ Creando diagrama de estados...")

        # Este es más complejo, lo guardaremos como texto por ahora
        # (NetworkX requeriría instalación adicional)

        self.logger.info(f"\n📊 Todas las visualizaciones guardadas en: {self.output_dir}")

    def save_model_and_results(self):
        """Guarda modelo entrenado y resultados"""
        self.logger.info("")
        self.logger.info("=" * 80)
        self.logger.info("💾 GUARDANDO MODELO Y RESULTADOS")
        self.logger.info("=" * 80)

        # 1. Guardar modelo completo
        model_path = self.output_dir / 'hmm_model.pkl'
        with open(model_path, 'wb') as f:
            pickle.dump(self.model, f)

        self.logger.info(f"\n✅ Modelo guardado: {model_path}")

        # 2. Guardar dataset con estados
        output_csv = Path('data/processed/hmm_dataset_with_states.csv')
        self.df.to_csv(output_csv, index=False, encoding='utf-8')

        self.logger.info(f"✅ Dataset con estados: {output_csv}")

        # 3. Guardar resumen
        summary = {
            'n_states': self.n_states,
            'n_observations': len(self.observations),
            'n_features': self.observations.shape[1],
            'log_likelihood': self.log_likelihood,
            'converged': self.model.monitor_.converged,
            'date_range': f"{self.df['fecha'].min().date()} a {self.df['fecha'].max().date()}",
            'state_distribution': self.df['hmm_state'].value_counts().to_dict()
        }

        summary_path = self.output_dir / 'hmm_summary.pkl'
        with open(summary_path, 'wb') as f:
            pickle.dump(summary, f)

        self.logger.info(f"✅ Resumen: {summary_path}")

        return model_path, output_csv

    def run_full_training(self):
        """Ejecuta pipeline completo de entrenamiento HMM"""
        # Cargar datos
        self.load_data()

        # Inicializar modelo
        self.initialize_model()

        # Entrenar
        self.train_model()

        # Decodificar estados
        self.decode_states()

        # Analizar parámetros
        self.analyze_learned_parameters()

        # Evaluar estados
        self.evaluate_states()

        # Visualizaciones
        self.create_visualizations()

        # Guardar
        self.save_model_and_results()

        self.logger.info("")
        self.logger.info("=" * 80)
        self.logger.info("✅ ENTRENAMIENTO HMM COMPLETADO")
        self.logger.info("=" * 80)

        return self.model, self.states


def main():
    """Ejecutar entrenamiento HMM"""
    trainer = HMMTrainer(
        n_states=3,
        n_iter=100,
        random_state=42
    )

    model, states = trainer.run_full_training()

    print("\n" + "=" * 80)
    print("🎉 HMM ENTRENADO EXITOSAMENTE")
    print("=" * 80)
    print(f"\nPróximo paso: Implementar agente RL usando estos estados como input")


if __name__ == "__main__":
    main()
