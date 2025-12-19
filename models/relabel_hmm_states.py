"""
Re-etiquetado de Estados HMM
============================

Corrige las etiquetas de estados basándose en características aprendidas:

Mapeo correcto basado en análisis:
- Estado Original 0 (mal llamado "Bearish")  → Nuevo Estado 2 (Bullish)  - returns+, vol baja, VIX bajo
- Estado Original 1 ("Sideways")             → Nuevo Estado 1 (Sideways) - neutral
- Estado Original 2 (mal llamado "Bullish")  → Nuevo Estado 0 (Bearish)  - returns-, vol alta, VIX alto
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
from utils.logger import get_logger

# Configuración
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


class StateRelabeler:
    """Re-etiquetador de estados HMM"""

    def __init__(self):
        self.logger = get_logger("StateRelabeler")

        # Paths
        self.data_path = Path('data/processed/hmm_dataset_with_states.csv')
        self.model_path = Path('models/hmm_results/hmm_model.pkl')
        self.output_dir = Path('models/hmm_results')

        # Data
        self.df = None
        self.model = None

        # Mapeo de estados (old → new)
        # Basado en características aprendidas
        self.state_mapping = {
            0: 2,  # Old 0 (returns+, vol baja) → New 2 (Bullish)
            1: 1,  # Old 1 (neutral)            → New 1 (Sideways)
            2: 0   # Old 2 (returns-, vol alta) → New 0 (Bearish)
        }

        # Nombres correctos (new state_id → name)
        self.state_names = {
            0: "Bearish",   # Volatilidad alta, VIX alto, returns negativos
            1: "Sideways",  # Neutral
            2: "Bullish"    # Volatilidad baja, VIX bajo, returns positivos
        }

        # Colores (new state_id → color)
        self.state_colors = {
            0: 'red',       # Bearish
            1: 'gray',      # Sideways
            2: 'green'      # Bullish
        }

    def load_data(self):
        """Carga dataset y modelo"""
        self.logger.info("=" * 80)
        self.logger.info("🔄 RE-ETIQUETADO DE ESTADOS HMM")
        self.logger.info("=" * 80)
        self.logger.info("")

        # Cargar dataset
        self.df = pd.read_csv(self.data_path)
        self.df['fecha'] = pd.to_datetime(self.df['fecha'])

        # Cargar modelo
        with open(self.model_path, 'rb') as f:
            self.model = pickle.load(f)

        self.logger.info(f"✅ Dataset cargado: {self.df.shape}")
        self.logger.info(f"✅ Modelo cargado")
        self.logger.info("")

        return self.df, self.model

    def analyze_original_states(self):
        """Analiza estados originales para confirmar mapeo"""
        self.logger.info("=" * 80)
        self.logger.info("🔍 ANÁLISIS DE ESTADOS ORIGINALES")
        self.logger.info("=" * 80)

        self.logger.info("\nCaracterísticas por estado ORIGINAL:")

        for old_state in [0, 1, 2]:
            state_mask = self.df['hmm_state'] == old_state

            returns_mean = self.df.loc[state_mask, 'bap_return_z'].mean()
            vol_mean = self.df.loc[state_mask, 'bap_volatility_z'].mean()
            vix_mean = self.df.loc[state_mask, 'vix_z'].mean()

            new_state = self.state_mapping[old_state]
            new_name = self.state_names[new_state]

            self.logger.info(f"\n📊 Estado Original {old_state} → Nuevo {new_state} ({new_name}):")
            self.logger.info(f"   • Returns:    {returns_mean:7.4f}  ({'positivo' if returns_mean > 0 else 'negativo'})")
            self.logger.info(f"   • Volatility: {vol_mean:7.4f}  ({'alta' if vol_mean > 0.3 else 'baja' if vol_mean < -0.3 else 'media'})")
            self.logger.info(f"   • VIX:        {vix_mean:7.4f}  ({'alto' if vix_mean > 0.3 else 'bajo' if vix_mean < -0.3 else 'medio'})")

    def relabel_states(self):
        """Re-etiqueta estados según mapeo correcto"""
        self.logger.info("")
        self.logger.info("=" * 80)
        self.logger.info("🔄 APLICANDO RE-ETIQUETADO")
        self.logger.info("=" * 80)

        # Aplicar mapeo
        self.df['hmm_state_old'] = self.df['hmm_state'].copy()
        self.df['hmm_state'] = self.df['hmm_state_old'].map(self.state_mapping)
        self.df['hmm_state_name'] = self.df['hmm_state'].map(self.state_names)

        self.logger.info("\n✅ Estados re-etiquetados correctamente")

        # Mostrar distribución nueva
        state_counts = self.df['hmm_state'].value_counts().sort_index()
        state_pcts = (state_counts / len(self.df) * 100).round(2)

        self.logger.info(f"\n📊 Nueva distribución de estados:")
        for state_id in [0, 1, 2]:
            count = state_counts.get(state_id, 0)
            pct = state_pcts.get(state_id, 0)
            name = self.state_names[state_id]

            self.logger.info(f"   • Estado {state_id} ({name:8s}): {count:4d} días ({pct:5.2f}%)")

        return self.df

    def validate_relabeling(self):
        """Valida que el re-etiquetado es correcto"""
        self.logger.info("")
        self.logger.info("=" * 80)
        self.logger.info("✅ VALIDACIÓN DE RE-ETIQUETADO")
        self.logger.info("=" * 80)

        self.logger.info("\nCaracterísticas por estado NUEVO (corregido):")

        for new_state in [0, 1, 2]:
            state_mask = self.df['hmm_state'] == new_state

            returns_mean = self.df.loc[state_mask, 'bap_return_z'].mean()
            vol_mean = self.df.loc[state_mask, 'bap_volatility_z'].mean()
            vix_mean = self.df.loc[state_mask, 'vix_z'].mean()
            sentiment_mean = self.df.loc[state_mask, 'news_sentiment_mean_z'].mean()

            # Retorno real (%)
            returns_real = self.df.loc[state_mask, 'bap_close'].pct_change().dropna().mean() * 100

            name = self.state_names[new_state]

            self.logger.info(f"\n📊 Estado {new_state} ({name}):")
            self.logger.info(f"   • Returns (Z):    {returns_mean:7.4f}")
            self.logger.info(f"   • Returns (real): {returns_real:7.4f}%/día")
            self.logger.info(f"   • Volatility:     {vol_mean:7.4f}")
            self.logger.info(f"   • VIX:            {vix_mean:7.4f}")
            self.logger.info(f"   • Sentiment:      {sentiment_mean:7.4f}")

            # Verificar que tenga sentido
            if new_state == 0:  # Bearish
                check = vol_mean > 0 and vix_mean > 0
                self.logger.info(f"   • ✅ Correcto: Alta volatilidad y VIX alto" if check else "   • ⚠️ Revisar")
            elif new_state == 2:  # Bullish
                check = vol_mean < 0 and vix_mean < 0
                self.logger.info(f"   • ✅ Correcto: Baja volatilidad y VIX bajo" if check else "   • ⚠️ Revisar")

    def create_corrected_visualizations(self):
        """Re-crea visualizaciones con etiquetas corregidas"""
        self.logger.info("")
        self.logger.info("=" * 80)
        self.logger.info("📊 CREANDO VISUALIZACIONES CORREGIDAS")
        self.logger.info("=" * 80)

        # 1. Serie temporal con estados CORREGIDOS
        self.logger.info("\n1️⃣ Serie temporal con estados corregidos...")

        fig, axes = plt.subplots(3, 1, figsize=(16, 10))

        # Subplot 1: Precio BAP con estados (fondo coloreado)
        ax1 = axes[0]

        for i in range(len(self.df) - 1):
            state = self.df.iloc[i]['hmm_state']
            color = self.state_colors[state]

            ax1.axvspan(
                self.df.iloc[i]['fecha'],
                self.df.iloc[i + 1]['fecha'],
                facecolor=color,
                alpha=0.2
            )

        ax1.plot(self.df['fecha'], self.df['bap_close'], color='black', linewidth=1.5, label='BAP Close')
        ax1.set_title('BAP Price con Estados HMM (Corregidos)', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Precio (USD)')

        # Leyenda con colores
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='green', alpha=0.3, label='Bullish'),
            Patch(facecolor='gray', alpha=0.3, label='Sideways'),
            Patch(facecolor='red', alpha=0.3, label='Bearish')
        ]
        ax1.legend(handles=legend_elements, loc='upper left')
        ax1.grid(True, alpha=0.3)

        # Subplot 2: VIX con estados
        ax2 = axes[1]

        for i in range(len(self.df) - 1):
            state = self.df.iloc[i]['hmm_state']
            color = self.state_colors[state]

            ax2.axvspan(
                self.df.iloc[i]['fecha'],
                self.df.iloc[i + 1]['fecha'],
                facecolor=color,
                alpha=0.2
            )

        # VIX original (desnormalizar)
        vix_original = self.df['vix_z'] * 7.9131 + 20.9877
        ax2.plot(self.df['fecha'], vix_original, color='orange', linewidth=1.2, label='VIX')
        ax2.axhline(y=30, color='red', linestyle='--', linewidth=1, alpha=0.5, label='VIX Panic (30)')
        ax2.set_title('VIX (Volatility Index) con Estados HMM', fontsize=14, fontweight='bold')
        ax2.set_ylabel('VIX')
        ax2.legend(loc='upper left')
        ax2.grid(True, alpha=0.3)

        # Subplot 3: Estados HMM
        ax3 = axes[2]

        state_numeric = self.df['hmm_state'].values
        colors = [self.state_colors[s] for s in state_numeric]

        ax3.scatter(self.df['fecha'], state_numeric, c=colors, alpha=0.6, s=10)
        ax3.set_yticks([0, 1, 2])
        ax3.set_yticklabels(['Bearish', 'Sideways', 'Bullish'])
        ax3.set_title('Secuencia de Estados HMM (Corregidos)', fontsize=14, fontweight='bold')
        ax3.set_ylabel('Estado')
        ax3.set_xlabel('Fecha')
        ax3.grid(True, alpha=0.3, axis='x')

        plt.tight_layout()
        plt.savefig(self.output_dir / 'hmm_states_timeseries_corrected.png', dpi=300, bbox_inches='tight')
        plt.close()

        self.logger.info(f"   ✅ Guardado: {self.output_dir / 'hmm_states_timeseries_corrected.png'}")

        # 2. Matriz de transición CORREGIDA
        self.logger.info("\n2️⃣ Matriz de transición corregida...")

        # Calcular matriz de transición con nuevos estados
        transition_counts = np.zeros((3, 3))

        for i in range(len(self.df) - 1):
            current_state = self.df.iloc[i]['hmm_state']
            next_state = self.df.iloc[i + 1]['hmm_state']
            transition_counts[current_state, next_state] += 1

        # Normalizar (convertir a probabilidades)
        transition_probs = transition_counts / transition_counts.sum(axis=1, keepdims=True)

        fig, ax = plt.subplots(figsize=(8, 6))

        sns.heatmap(
            transition_probs,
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

        ax.set_title('Matriz de Transición HMM (Corregida)', fontsize=14, fontweight='bold')
        ax.set_xlabel('Estado Siguiente')
        ax.set_ylabel('Estado Actual')

        plt.tight_layout()
        plt.savefig(self.output_dir / 'hmm_transition_matrix_corrected.png', dpi=300, bbox_inches='tight')
        plt.close()

        self.logger.info(f"   ✅ Guardado: {self.output_dir / 'hmm_transition_matrix_corrected.png'}")

        # 3. Distribuciones por estado CORREGIDAS
        self.logger.info("\n3️⃣ Distribuciones por estado corregidas...")

        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()

        observables = ['bap_return_z', 'bap_volatility_z', 'bap_volume_norm_z', 'news_sentiment_mean_z', 'vix_z']
        titles = ['Returns', 'Volatility', 'Volume', 'Sentiment', 'VIX']

        for i, (obs, title) in enumerate(zip(observables, titles)):
            ax = axes[i]

            for state_id in [0, 1, 2]:
                state_mask = self.df['hmm_state'] == state_id
                data = self.df.loc[state_mask, obs]

                ax.hist(
                    data,
                    bins=30,
                    alpha=0.5,
                    label=self.state_names[state_id],
                    color=self.state_colors[state_id],
                    density=True
                )

            ax.set_title(f'{title} por Estado', fontsize=11, fontweight='bold')
            ax.set_xlabel('Valor (Z-score)')
            ax.set_ylabel('Densidad')
            ax.legend()
            ax.grid(True, alpha=0.3)

        # Ocultar subplot extra
        axes[-1].axis('off')

        plt.tight_layout()
        plt.savefig(self.output_dir / 'hmm_observable_distributions_corrected.png', dpi=300, bbox_inches='tight')
        plt.close()

        self.logger.info(f"   ✅ Guardado: {self.output_dir / 'hmm_observable_distributions_corrected.png'}")

        self.logger.info(f"\n📊 Todas las visualizaciones guardadas en: {self.output_dir}")

    def save_corrected_data(self):
        """Guarda dataset con estados corregidos"""
        self.logger.info("")
        self.logger.info("=" * 80)
        self.logger.info("💾 GUARDANDO DATOS CORREGIDOS")
        self.logger.info("=" * 80)

        # Guardar dataset con estados corregidos
        output_path = Path('data/processed/hmm_dataset_with_states_corrected.csv')
        self.df.to_csv(output_path, index=False, encoding='utf-8')

        self.logger.info(f"\n✅ Dataset corregido guardado: {output_path}")

        # Guardar mapeo de estados
        mapping_info = {
            'state_mapping': self.state_mapping,
            'state_names': self.state_names,
            'state_colors': self.state_colors
        }

        mapping_path = self.output_dir / 'state_mapping.pkl'
        with open(mapping_path, 'wb') as f:
            pickle.dump(mapping_info, f)

        self.logger.info(f"✅ Mapeo de estados guardado: {mapping_path}")

        return output_path

    def run_full_relabeling(self):
        """Ejecuta re-etiquetado completo"""
        # Cargar datos
        self.load_data()

        # Analizar estados originales
        self.analyze_original_states()

        # Re-etiquetar
        self.relabel_states()

        # Validar
        self.validate_relabeling()

        # Visualizaciones corregidas
        self.create_corrected_visualizations()

        # Guardar
        self.save_corrected_data()

        self.logger.info("")
        self.logger.info("=" * 80)
        self.logger.info("✅ RE-ETIQUETADO COMPLETADO")
        self.logger.info("=" * 80)

        return self.df


def main():
    """Ejecutar re-etiquetado"""
    relabeler = StateRelabeler()
    df_corrected = relabeler.run_full_relabeling()

    print("\n" + "=" * 80)
    print("🎉 ESTADOS RE-ETIQUETADOS CORRECTAMENTE")
    print("=" * 80)
    print(f"\nNueva distribución:")
    print(df_corrected['hmm_state_name'].value_counts())
    print("\nPróximo paso: Implementar agente RL usando estos estados corregidos")


if __name__ == "__main__":
    main()
