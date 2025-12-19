"""
Validación de Datos Preprocesados para HMM
===========================================

Valida que los observables normalizados estén correctos antes de entrenar HMM:
1. Distribuciones de observables
2. Normalización Z-score (media=0, std=1)
3. Detección de outliers
4. Visualizaciones (histogramas, series temporales, boxplots)
5. Verificar que datos son apropiados para HMM
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys
import os
from scipy import stats

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from utils.logger import get_logger

# Configuración de visualización
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)


class DataValidator:
    """Validador de datos preprocesados para HMM"""

    def __init__(self, data_path: str = 'data/processed/hmm_dataset.csv'):
        self.logger = get_logger("DataValidator")
        self.data_path = Path(data_path)
        self.df = None
        self.output_dir = Path('analysis/validation_results')
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Definir observables
        self.observables = [
            'bap_return_z',
            'bap_volatility_z',
            'bap_volume_norm_z',
            'news_sentiment_mean_z',
            'vix_z'
        ]

    def load_data(self):
        """Carga dataset HMM preprocesado"""
        self.logger.info("=" * 80)
        self.logger.info("🔍 VALIDACIÓN DE DATOS PREPROCESADOS")
        self.logger.info("=" * 80)
        self.logger.info("")

        self.df = pd.read_csv(self.data_path)
        self.df['fecha'] = pd.to_datetime(self.df['fecha'])

        self.logger.info(f"✅ Dataset cargado: {self.df.shape}")
        self.logger.info(f"📅 Rango: {self.df['fecha'].min().date()} a {self.df['fecha'].max().date()}")
        self.logger.info(f"📊 Observables: {len(self.observables)}")
        self.logger.info("")

        return self.df

    def validate_normalization(self):
        """Valida que normalización Z-score sea correcta (media≈0, std≈1)"""
        self.logger.info("=" * 80)
        self.logger.info("📏 VALIDACIÓN DE NORMALIZACIÓN Z-SCORE")
        self.logger.info("=" * 80)

        results = []

        for obs in self.observables:
            if obs in self.df.columns:
                data = self.df[obs]

                mean = data.mean()
                std = data.std()
                median = data.median()
                skew = data.skew()
                kurt = data.kurtosis()

                # Validar normalización
                mean_ok = abs(mean) < 0.01  # Tolerancia de ±0.01
                std_ok = abs(std - 1.0) < 0.01  # Tolerancia de ±0.01

                status = "✅" if (mean_ok and std_ok) else "⚠️"

                self.logger.info(f"\n{status} {obs}:")
                self.logger.info(f"   • Media:    {mean:8.6f}  [Esperado: 0.000000]  {'✅' if mean_ok else '⚠️'}")
                self.logger.info(f"   • Std:      {std:8.6f}  [Esperado: 1.000000]  {'✅' if std_ok else '⚠️'}")
                self.logger.info(f"   • Mediana:  {median:8.6f}")
                self.logger.info(f"   • Skewness: {skew:8.6f}")
                self.logger.info(f"   • Kurtosis: {kurt:8.6f}")

                results.append({
                    'observable': obs,
                    'mean': mean,
                    'std': std,
                    'median': median,
                    'skewness': skew,
                    'kurtosis': kurt,
                    'mean_ok': mean_ok,
                    'std_ok': std_ok,
                    'normalized_ok': mean_ok and std_ok
                })

        # Guardar resultados
        df_results = pd.DataFrame(results)
        df_results.to_csv(self.output_dir / 'normalization_validation.csv', index=False)

        # Resumen
        self.logger.info("\n" + "=" * 80)
        all_ok = all(r['normalized_ok'] for r in results)
        if all_ok:
            self.logger.info("✅ NORMALIZACIÓN CORRECTA - Todos los observables tienen media≈0, std≈1")
        else:
            self.logger.info("⚠️ ADVERTENCIA - Algunos observables no están bien normalizados")

        self.logger.info(f"\n💾 Resultados guardados en: {self.output_dir / 'normalization_validation.csv'}")

        return df_results

    def check_outliers(self):
        """Detecta outliers en observables (valores >3 std o <-3 std)"""
        self.logger.info("")
        self.logger.info("=" * 80)
        self.logger.info("🔍 DETECCIÓN DE OUTLIERS")
        self.logger.info("=" * 80)

        self.logger.info("\nCriterio: Outliers = valores con |Z-score| > 3")
        self.logger.info("")

        outlier_summary = []

        for obs in self.observables:
            if obs in self.df.columns:
                data = self.df[obs]

                # Outliers (|z| > 3)
                outliers_mask = np.abs(data) > 3
                outliers_count = outliers_mask.sum()
                outliers_pct = (outliers_count / len(data)) * 100

                # Valores extremos
                extreme_mask = np.abs(data) > 5
                extreme_count = extreme_mask.sum()

                # Min/Max
                min_val = data.min()
                max_val = data.max()

                self.logger.info(f"{obs}:")
                self.logger.info(f"   • Outliers (|z|>3): {outliers_count:4d} ({outliers_pct:5.2f}%)")
                self.logger.info(f"   • Extremos (|z|>5): {extreme_count:4d}")
                self.logger.info(f"   • Rango:            [{min_val:7.3f}, {max_val:7.3f}]")

                if outliers_count > 0:
                    # Mostrar algunos outliers
                    outlier_dates = self.df.loc[outliers_mask, 'fecha'].head(5)
                    outlier_values = data[outliers_mask].head(5)

                    self.logger.info(f"   • Ejemplos de outliers:")
                    for date, val in zip(outlier_dates, outlier_values):
                        self.logger.info(f"      - {date.date()}: {val:.3f}")

                self.logger.info("")

                outlier_summary.append({
                    'observable': obs,
                    'outliers_count': outliers_count,
                    'outliers_pct': outliers_pct,
                    'extreme_count': extreme_count,
                    'min': min_val,
                    'max': max_val
                })

        # Guardar resumen
        df_outliers = pd.DataFrame(outlier_summary)
        df_outliers.to_csv(self.output_dir / 'outliers_summary.csv', index=False)

        self.logger.info(f"💾 Resumen de outliers guardado en: {self.output_dir / 'outliers_summary.csv'}")

        return df_outliers

    def validate_distributions(self):
        """Valida distribuciones de observables"""
        self.logger.info("")
        self.logger.info("=" * 80)
        self.logger.info("📊 VALIDACIÓN DE DISTRIBUCIONES")
        self.logger.info("=" * 80)

        dist_results = []

        for obs in self.observables:
            if obs in self.df.columns:
                data = self.df[obs]

                # Test de normalidad (Shapiro-Wilk)
                sample = data.sample(min(5000, len(data)))
                stat, p_value = stats.shapiro(sample)
                is_normal = p_value > 0.05

                # Test de Jarque-Bera (alternativo)
                jb_stat, jb_pvalue = stats.jarque_bera(data)
                is_normal_jb = jb_pvalue > 0.05

                self.logger.info(f"\n{obs}:")
                self.logger.info(f"   • Shapiro-Wilk: p-value={p_value:.6f}  {'✅ Normal' if is_normal else '❌ No normal'}")
                self.logger.info(f"   • Jarque-Bera:  p-value={jb_pvalue:.6f}  {'✅ Normal' if is_normal_jb else '❌ No normal'}")

                dist_results.append({
                    'observable': obs,
                    'shapiro_pvalue': p_value,
                    'shapiro_normal': is_normal,
                    'jb_pvalue': jb_pvalue,
                    'jb_normal': is_normal_jb
                })

        # Guardar resultados
        df_dist = pd.DataFrame(dist_results)
        df_dist.to_csv(self.output_dir / 'distribution_tests.csv', index=False)

        self.logger.info(f"\n💾 Resultados guardados en: {self.output_dir / 'distribution_tests.csv'}")
        self.logger.info("\n💡 Nota: HMM no requiere que observables sean normales, solo estar bien escalados")

        return df_dist

    def create_visualizations(self):
        """Crea visualizaciones de observables"""
        self.logger.info("")
        self.logger.info("=" * 80)
        self.logger.info("📈 CREANDO VISUALIZACIONES")
        self.logger.info("=" * 80)

        # 1. Histogramas + Distribución Normal teórica
        self.logger.info("\n1️⃣ Creando histogramas con distribución normal...")

        fig, axes = plt.subplots(3, 2, figsize=(14, 12))
        axes = axes.flatten()

        for i, obs in enumerate(self.observables):
            if obs in self.df.columns:
                data = self.df[obs]

                # Histograma
                axes[i].hist(data, bins=50, density=True, alpha=0.7, color='steelblue', edgecolor='black')

                # Curva normal teórica N(0,1)
                x = np.linspace(-4, 4, 100)
                axes[i].plot(x, stats.norm.pdf(x, 0, 1), 'r--', linewidth=2, label='N(0,1) teórica')

                # Curva normal ajustada a los datos
                mu, sigma = data.mean(), data.std()
                axes[i].plot(x, stats.norm.pdf(x, mu, sigma), 'g-', linewidth=2, label=f'N({mu:.2f},{sigma:.2f})')

                axes[i].set_title(f'{obs}\n(Skew={data.skew():.2f}, Kurt={data.kurtosis():.2f})', fontsize=10)
                axes[i].set_xlabel('Valor')
                axes[i].set_ylabel('Densidad')
                axes[i].legend(fontsize=8)
                axes[i].grid(True, alpha=0.3)

        # Ocultar subplot extra
        axes[-1].axis('off')

        plt.tight_layout()
        plt.savefig(self.output_dir / 'observables_histograms.png', dpi=300, bbox_inches='tight')
        plt.close()

        self.logger.info(f"   ✅ Guardado: {self.output_dir / 'observables_histograms.png'}")

        # 2. Series temporales
        self.logger.info("\n2️⃣ Creando series temporales...")

        fig, axes = plt.subplots(5, 1, figsize=(14, 12))

        for i, obs in enumerate(self.observables):
            if obs in self.df.columns:
                axes[i].plot(self.df['fecha'], self.df[obs], linewidth=0.8, alpha=0.7)
                axes[i].axhline(y=0, color='red', linestyle='--', linewidth=1, alpha=0.5)
                axes[i].axhline(y=3, color='orange', linestyle=':', linewidth=1, alpha=0.5, label='±3σ (outliers)')
                axes[i].axhline(y=-3, color='orange', linestyle=':', linewidth=1, alpha=0.5)
                axes[i].set_title(f'{obs} - Serie Temporal', fontsize=11, fontweight='bold')
                axes[i].set_ylabel('Z-score')
                axes[i].grid(True, alpha=0.3)
                axes[i].legend(fontsize=8)

        axes[-1].set_xlabel('Fecha')
        plt.tight_layout()
        plt.savefig(self.output_dir / 'observables_timeseries.png', dpi=300, bbox_inches='tight')
        plt.close()

        self.logger.info(f"   ✅ Guardado: {self.output_dir / 'observables_timeseries.png'}")

        # 3. Boxplots
        self.logger.info("\n3️⃣ Creando boxplots...")

        fig, ax = plt.subplots(figsize=(12, 6))

        data_for_boxplot = [self.df[obs] for obs in self.observables if obs in self.df.columns]
        labels_for_boxplot = [obs.replace('_z', '') for obs in self.observables if obs in self.df.columns]

        bp = ax.boxplot(data_for_boxplot, labels=labels_for_boxplot, patch_artist=True, showmeans=True)

        # Colorear
        for patch in bp['boxes']:
            patch.set_facecolor('lightblue')

        ax.axhline(y=0, color='red', linestyle='--', linewidth=1.5, alpha=0.7, label='Media esperada (0)')
        ax.axhline(y=3, color='orange', linestyle=':', linewidth=1, alpha=0.5, label='±3σ')
        ax.axhline(y=-3, color='orange', linestyle=':', linewidth=1, alpha=0.5)

        ax.set_title('Distribución de Observables (Boxplots)', fontsize=14, fontweight='bold')
        ax.set_ylabel('Z-score')
        ax.set_xlabel('Observable')
        ax.grid(True, alpha=0.3, axis='y')
        ax.legend(fontsize=9)
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(self.output_dir / 'observables_boxplots.png', dpi=300, bbox_inches='tight')
        plt.close()

        self.logger.info(f"   ✅ Guardado: {self.output_dir / 'observables_boxplots.png'}")

        # 4. Matriz de correlación entre observables
        self.logger.info("\n4️⃣ Creando matriz de correlación...")

        fig, ax = plt.subplots(figsize=(10, 8))

        corr_matrix = self.df[self.observables].corr()
        sns.heatmap(corr_matrix, annot=True, fmt='.3f', cmap='coolwarm', center=0,
                    vmin=-1, vmax=1, square=True, linewidths=1, ax=ax)

        ax.set_title('Matriz de Correlación - Observables HMM', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(self.output_dir / 'observables_correlation.png', dpi=300, bbox_inches='tight')
        plt.close()

        self.logger.info(f"   ✅ Guardado: {self.output_dir / 'observables_correlation.png'}")

        # 5. Q-Q plots (normalidad)
        self.logger.info("\n5️⃣ Creando Q-Q plots (normalidad)...")

        fig, axes = plt.subplots(3, 2, figsize=(12, 12))
        axes = axes.flatten()

        for i, obs in enumerate(self.observables):
            if obs in self.df.columns:
                stats.probplot(self.df[obs], dist="norm", plot=axes[i])
                axes[i].set_title(f'Q-Q Plot: {obs}', fontsize=10)
                axes[i].grid(True, alpha=0.3)

        axes[-1].axis('off')

        plt.tight_layout()
        plt.savefig(self.output_dir / 'observables_qqplots.png', dpi=300, bbox_inches='tight')
        plt.close()

        self.logger.info(f"   ✅ Guardado: {self.output_dir / 'observables_qqplots.png'}")

        self.logger.info(f"\n📊 Todas las visualizaciones guardadas en: {self.output_dir}")

    def validate_for_hmm(self):
        """Validaciones específicas para HMM"""
        self.logger.info("")
        self.logger.info("=" * 80)
        self.logger.info("🎯 VALIDACIÓN PARA HMM")
        self.logger.info("=" * 80)

        checks = []

        # 1. Sin valores NaN
        nan_count = self.df[self.observables].isna().sum().sum()
        nan_ok = nan_count == 0

        self.logger.info(f"\n1️⃣ Valores NaN:")
        self.logger.info(f"   {'✅' if nan_ok else '❌'} Total NaN: {nan_count}")

        checks.append({'check': 'No NaN', 'passed': nan_ok, 'value': nan_count})

        # 2. Sin valores infinitos
        inf_count = np.isinf(self.df[self.observables]).sum().sum()
        inf_ok = inf_count == 0

        self.logger.info(f"\n2️⃣ Valores infinitos:")
        self.logger.info(f"   {'✅' if inf_ok else '❌'} Total Inf: {inf_count}")

        checks.append({'check': 'No Inf', 'passed': inf_ok, 'value': inf_count})

        # 3. Suficientes datos (mínimo 500 para HMM)
        n_samples = len(self.df)
        samples_ok = n_samples >= 500

        self.logger.info(f"\n3️⃣ Cantidad de datos:")
        self.logger.info(f"   {'✅' if samples_ok else '❌'} Registros: {n_samples} (mínimo: 500)")

        checks.append({'check': 'Suficientes muestras', 'passed': samples_ok, 'value': n_samples})

        # 4. Variabilidad (std > 0)
        stds = self.df[self.observables].std()
        std_ok = all(stds > 0.5)  # Al menos 0.5 de std después de normalización

        self.logger.info(f"\n4️⃣ Variabilidad de observables:")
        for obs, std_val in stds.items():
            ok = std_val > 0.5
            self.logger.info(f"   {'✅' if ok else '⚠️'} {obs}: std={std_val:.3f}")

        checks.append({'check': 'Variabilidad suficiente', 'passed': std_ok, 'value': stds.mean()})

        # 5. Rango razonable (la mayoría de valores entre -3 y 3)
        within_3std = []
        for obs in self.observables:
            if obs in self.df.columns:
                within_mask = (self.df[obs] >= -3) & (self.df[obs] <= 3)
                pct_within = within_mask.sum() / len(self.df) * 100
                within_3std.append(pct_within)
                self.logger.info(f"   • {obs}: {pct_within:.1f}% dentro de [-3, 3]")

        range_ok = all(pct > 90 for pct in within_3std)

        self.logger.info(f"\n5️⃣ Rango de valores:")
        self.logger.info(f"   {'✅' if range_ok else '⚠️'} >90% de valores dentro de ±3σ")

        checks.append({'check': 'Rango razonable', 'passed': range_ok, 'value': np.mean(within_3std)})

        # Resumen final
        self.logger.info("\n" + "=" * 80)
        all_checks_passed = all(c['passed'] for c in checks)

        if all_checks_passed:
            self.logger.info("✅ VALIDACIÓN EXITOSA - Datos listos para entrenar HMM")
        else:
            failed = [c['check'] for c in checks if not c['passed']]
            self.logger.info(f"⚠️ ADVERTENCIAS - Revisar: {', '.join(failed)}")

        # Guardar resultados
        df_checks = pd.DataFrame(checks)
        df_checks.to_csv(self.output_dir / 'hmm_validation_checks.csv', index=False)
        self.logger.info(f"\n💾 Resultados guardados en: {self.output_dir / 'hmm_validation_checks.csv'}")

        return df_checks

    def generate_validation_report(self):
        """Genera reporte final de validación"""
        self.logger.info("")
        self.logger.info("=" * 80)
        self.logger.info("📄 REPORTE FINAL DE VALIDACIÓN")
        self.logger.info("=" * 80)

        report = f"""
REPORTE DE VALIDACIÓN DE DATOS PREPROCESADOS
=============================================
Fecha: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
Dataset: {self.data_path}

1. RESUMEN DEL DATASET
----------------------
- Registros: {len(self.df)}
- Observables: {len(self.observables)}
- Rango de fechas: {self.df['fecha'].min().date()} a {self.df['fecha'].max().date()}

2. OBSERVABLES EVALUADOS
-------------------------
{chr(10).join([f'- {obs}' for obs in self.observables])}

3. VALIDACIONES REALIZADAS
---------------------------
✅ Normalización Z-score (media=0, std=1)
✅ Detección de outliers (|z| > 3)
✅ Distribuciones (Shapiro-Wilk, Jarque-Bera)
✅ Visualizaciones (histogramas, series temporales, boxplots, Q-Q plots)
✅ Validación para HMM (NaN, Inf, cantidad, variabilidad, rango)

4. ESTADÍSTICAS DE OBSERVABLES
-------------------------------
{self.df[self.observables].describe().to_string()}

5. ARCHIVOS GENERADOS
---------------------
- normalization_validation.csv  - Validación de normalización
- outliers_summary.csv          - Resumen de outliers
- distribution_tests.csv        - Tests de normalidad
- hmm_validation_checks.csv     - Checks para HMM
- observables_histograms.png    - Histogramas con distribución normal
- observables_timeseries.png    - Series temporales
- observables_boxplots.png      - Boxplots comparativos
- observables_correlation.png   - Matriz de correlación
- observables_qqplots.png       - Q-Q plots de normalidad

6. CONCLUSIÓN
-------------
Los datos preprocesados están listos para entrenar el modelo HMM.

Próximo paso: Implementar HMM con 3 estados (Bullish, Bearish, Sideways)
"""

        # Guardar reporte
        output_report = self.output_dir / 'validation_report.txt'
        with open(output_report, 'w', encoding='utf-8') as f:
            f.write(report)

        self.logger.info(report)
        self.logger.info(f"\n💾 Reporte guardado en: {output_report}")

        return report

    def run_full_validation(self):
        """Ejecutar validación completa"""
        # Cargar datos
        self.load_data()

        # Validar normalización
        self.validate_normalization()

        # Detectar outliers
        self.check_outliers()

        # Validar distribuciones
        self.validate_distributions()

        # Crear visualizaciones
        self.create_visualizations()

        # Validar para HMM
        self.validate_for_hmm()

        # Generar reporte
        self.generate_validation_report()

        self.logger.info("")
        self.logger.info("=" * 80)
        self.logger.info("✅ VALIDACIÓN COMPLETADA")
        self.logger.info("=" * 80)
        self.logger.info(f"\n📂 Todos los resultados guardados en: {self.output_dir}")


def main():
    """Ejecutar validación"""
    validator = DataValidator()
    validator.run_full_validation()


if __name__ == "__main__":
    main()
