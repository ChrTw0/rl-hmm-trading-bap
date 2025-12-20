"""
State Predictors para Framework Unificado RL+HMM
==================================================

Implementa 10 modelos diferentes para predecir estados de mercado (Bearish/Sideways/Bullish).
Todos los predictores comparten el mismo RL Agent (Q-Learning) para decisiones de trading.

Modelos implementados:
1. HMM Gaussian (baseline actual)
2. Random Forest
3. XGBoost
4. K-Means Clustering
5. Gaussian Mixture Model
6. SVM (RBF kernel)
7. Logistic Regression
8. Decision Tree
9. HMM Multinomial
10. LSTM Classifier

Cada predictor debe implementar:
- fit(X, y): Entrenar modelo
- predict(X): Predecir estados (0=Bearish, 1=Sideways, 2=Bullish)
"""

import numpy as np
import pandas as pd
from abc import ABC, abstractmethod
from typing import Tuple, Optional
import pickle
from pathlib import Path
import sys
import os

# Scikit-learn models
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

# HMM
from hmmlearn import hmm

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from src.utils.logger import get_logger


class BaseStatePredictor(ABC):
    """Clase base para todos los predictores de estado"""

    def __init__(self, name: str):
        self.name = name
        self.logger = get_logger(f"StatePredictor_{name}")
        self.model = None
        self.scaler = StandardScaler()

    @abstractmethod
    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        """Entrena el modelo"""
        pass

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predice estados (0, 1, 2)"""
        pass

    def save(self, path: str):
        """Guarda modelo"""
        with open(path, 'wb') as f:
            pickle.dump({'model': self.model, 'scaler': self.scaler}, f)
        self.logger.info(f"✅ Modelo guardado: {path}")

    def load(self, path: str):
        """Carga modelo"""
        with open(path, 'rb') as f:
            data = pickle.load(f)
            self.model = data['model']
            self.scaler = data['scaler']
        self.logger.info(f"✅ Modelo cargado: {path}")


# ==============================================================================
# MODELO 1: HMM GAUSSIAN (BASELINE ACTUAL)
# ==============================================================================

class HMMGaussianPredictor(BaseStatePredictor):
    """HMM con emisiones Gaussianas (modelo actual)"""

    def __init__(self, n_states: int = 3, n_iter: int = 100):
        super().__init__("HMM_Gaussian")
        self.n_states = n_states
        self.n_iter = n_iter

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        """Entrena HMM"""
        self.logger.info(f"Entrenando HMM Gaussian ({self.n_states} estados, {self.n_iter} iter)...")

        # Normalizar
        X_scaled = self.scaler.fit_transform(X)

        # Entrenar HMM
        self.model = hmm.GaussianHMM(
            n_components=self.n_states,
            covariance_type='full',
            n_iter=self.n_iter,
            random_state=42
        )

        self.model.fit(X_scaled)

        self.logger.info(f"✅ HMM entrenado (log-likelihood: {self.model.score(X_scaled):.2f})")

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predice estados con Viterbi"""
        X_scaled = self.scaler.transform(X)
        states = self.model.predict(X_scaled)

        # Re-etiquetar estados según volatilidad promedio
        # (esto se hace para interpretar 0=Bearish, 1=Sideways, 2=Bullish)
        return self._relabel_states(X, states)

    def _relabel_states(self, X: np.ndarray, states: np.ndarray) -> np.ndarray:
        """Re-etiqueta estados por volatilidad (col 1)"""
        volatility_by_state = {}
        for state in range(self.n_states):
            mask = states == state
            volatility_by_state[state] = X[mask, 1].mean()  # col 1 = volatility

        # Ordenar: menor vol=Bullish(2), media=Sideways(1), alta=Bearish(0)
        sorted_states = sorted(volatility_by_state.items(), key=lambda x: x[1])
        mapping = {sorted_states[i][0]: (2 - i) for i in range(self.n_states)}

        return np.array([mapping[s] for s in states])


# ==============================================================================
# MODELO 2: RANDOM FOREST
# ==============================================================================

class RandomForestPredictor(BaseStatePredictor):
    """Random Forest Classifier"""

    def __init__(self, n_estimators: int = 100):
        super().__init__("RandomForest")
        self.n_estimators = n_estimators

    def fit(self, X: np.ndarray, y: np.ndarray):
        """Entrena Random Forest"""
        self.logger.info(f"Entrenando Random Forest ({self.n_estimators} árboles)...")

        X_scaled = self.scaler.fit_transform(X)

        self.model = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        )

        self.model.fit(X_scaled, y)

        train_acc = self.model.score(X_scaled, y)
        self.logger.info(f"✅ Random Forest entrenado (Train Acc: {train_acc:.4f})")

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predice estados"""
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)


# ==============================================================================
# MODELO 3: XGBOOST (usando GradientBoostingClassifier)
# ==============================================================================

class XGBoostPredictor(BaseStatePredictor):
    """Gradient Boosting Classifier (XGBoost-like)"""

    def __init__(self, n_estimators: int = 100):
        super().__init__("XGBoost")
        self.n_estimators = n_estimators

    def fit(self, X: np.ndarray, y: np.ndarray):
        """Entrena XGBoost"""
        self.logger.info(f"Entrenando XGBoost ({self.n_estimators} estimators)...")

        X_scaled = self.scaler.fit_transform(X)

        self.model = GradientBoostingClassifier(
            n_estimators=self.n_estimators,
            max_depth=5,
            learning_rate=0.1,
            random_state=42
        )

        self.model.fit(X_scaled, y)

        train_acc = self.model.score(X_scaled, y)
        self.logger.info(f"✅ XGBoost entrenado (Train Acc: {train_acc:.4f})")

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predice estados"""
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)


# ==============================================================================
# MODELO 4: K-MEANS CLUSTERING
# ==============================================================================

class KMeansPredictor(BaseStatePredictor):
    """K-Means Clustering (no supervisado)"""

    def __init__(self, n_clusters: int = 3):
        super().__init__("KMeans")
        self.n_clusters = n_clusters

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        """Entrena K-Means"""
        self.logger.info(f"Entrenando K-Means ({self.n_clusters} clusters)...")

        X_scaled = self.scaler.fit_transform(X)

        self.model = KMeans(
            n_clusters=self.n_clusters,
            random_state=42,
            n_init=10
        )

        self.model.fit(X_scaled)

        self.logger.info(f"✅ K-Means entrenado (Inertia: {self.model.inertia_:.2f})")

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predice clusters y los re-etiqueta como estados"""
        X_scaled = self.scaler.transform(X)
        clusters = self.model.predict(X_scaled)

        # Re-etiquetar por volatilidad
        return self._relabel_clusters(X, clusters)

    def _relabel_clusters(self, X: np.ndarray, clusters: np.ndarray) -> np.ndarray:
        """Re-etiqueta clusters por volatilidad"""
        volatility_by_cluster = {}
        for cluster in range(self.n_clusters):
            mask = clusters == cluster
            volatility_by_cluster[cluster] = X[mask, 1].mean()

        sorted_clusters = sorted(volatility_by_cluster.items(), key=lambda x: x[1])
        mapping = {sorted_clusters[i][0]: (2 - i) for i in range(self.n_clusters)}

        return np.array([mapping[c] for c in clusters])


# ==============================================================================
# MODELO 5: GAUSSIAN MIXTURE MODEL
# ==============================================================================

class GMMPredictor(BaseStatePredictor):
    """Gaussian Mixture Model (probabilístico)"""

    def __init__(self, n_components: int = 3):
        super().__init__("GMM")
        self.n_components = n_components

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        """Entrena GMM"""
        self.logger.info(f"Entrenando GMM ({self.n_components} componentes)...")

        X_scaled = self.scaler.fit_transform(X)

        self.model = GaussianMixture(
            n_components=self.n_components,
            covariance_type='full',
            random_state=42
        )

        self.model.fit(X_scaled)

        self.logger.info(f"✅ GMM entrenado (BIC: {self.model.bic(X_scaled):.2f})")

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predice componentes"""
        X_scaled = self.scaler.transform(X)
        components = self.model.predict(X_scaled)

        # Re-etiquetar por volatilidad
        return self._relabel_components(X, components)

    def _relabel_components(self, X: np.ndarray, components: np.ndarray) -> np.ndarray:
        """Re-etiqueta componentes por volatilidad"""
        volatility_by_comp = {}
        for comp in range(self.n_components):
            mask = components == comp
            volatility_by_comp[comp] = X[mask, 1].mean()

        sorted_comps = sorted(volatility_by_comp.items(), key=lambda x: x[1])
        mapping = {sorted_comps[i][0]: (2 - i) for i in range(self.n_components)}

        return np.array([mapping[c] for c in components])


# ==============================================================================
# MODELO 6: SUPPORT VECTOR MACHINE
# ==============================================================================

class SVMPredictor(BaseStatePredictor):
    """SVM con kernel RBF"""

    def __init__(self):
        super().__init__("SVM")

    def fit(self, X: np.ndarray, y: np.ndarray):
        """Entrena SVM"""
        self.logger.info("Entrenando SVM (kernel RBF)...")

        X_scaled = self.scaler.fit_transform(X)

        self.model = SVC(
            kernel='rbf',
            C=1.0,
            gamma='scale',
            random_state=42
        )

        self.model.fit(X_scaled, y)

        train_acc = self.model.score(X_scaled, y)
        self.logger.info(f"✅ SVM entrenado (Train Acc: {train_acc:.4f})")

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predice estados"""
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)


# ==============================================================================
# MODELO 7: LOGISTIC REGRESSION
# ==============================================================================

class LogisticRegressionPredictor(BaseStatePredictor):
    """Logistic Regression (baseline supervisado)"""

    def __init__(self):
        super().__init__("LogisticRegression")

    def fit(self, X: np.ndarray, y: np.ndarray):
        """Entrena Logistic Regression"""
        self.logger.info("Entrenando Logistic Regression...")

        X_scaled = self.scaler.fit_transform(X)

        self.model = LogisticRegression(
            solver='lbfgs',
            max_iter=1000,
            random_state=42
        )

        self.model.fit(X_scaled, y)

        train_acc = self.model.score(X_scaled, y)
        self.logger.info(f"✅ Logistic Regression entrenado (Train Acc: {train_acc:.4f})")

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predice estados"""
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)


# ==============================================================================
# MODELO 8: DECISION TREE
# ==============================================================================

class DecisionTreePredictor(BaseStatePredictor):
    """Decision Tree Classifier"""

    def __init__(self, max_depth: int = 10):
        super().__init__("DecisionTree")
        self.max_depth = max_depth

    def fit(self, X: np.ndarray, y: np.ndarray):
        """Entrena Decision Tree"""
        self.logger.info(f"Entrenando Decision Tree (max_depth={self.max_depth})...")

        X_scaled = self.scaler.fit_transform(X)

        self.model = DecisionTreeClassifier(
            max_depth=self.max_depth,
            random_state=42
        )

        self.model.fit(X_scaled, y)

        train_acc = self.model.score(X_scaled, y)
        self.logger.info(f"✅ Decision Tree entrenado (Train Acc: {train_acc:.4f})")

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predice estados"""
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)


# ==============================================================================
# MODELO 9: HMM MULTINOMIAL
# ==============================================================================

class HMMMultinomialPredictor(BaseStatePredictor):
    """HMM con emisiones Multinomiales (variante del HMM Gaussian)"""

    def __init__(self, n_states: int = 3, n_iter: int = 100):
        super().__init__("HMM_Multinomial")
        self.n_states = n_states
        self.n_iter = n_iter

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        """Entrena HMM Multinomial"""
        self.logger.info(f"Entrenando HMM Multinomial ({self.n_states} estados)...")

        # Discretizar features para multinomial (0-9)
        X_discrete = self._discretize_features(X)

        self.model = hmm.MultinomialHMM(
            n_components=self.n_states,
            n_iter=self.n_iter,
            random_state=42
        )

        # Reshape para HMM: (n_samples, 1) para univariate
        # Usaremos solo la primera feature discretizada
        X_hmm = X_discrete[:, 0].reshape(-1, 1)

        self.model.fit(X_hmm, lengths=[len(X_hmm)])

        self.logger.info(f"✅ HMM Multinomial entrenado")

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predice estados"""
        X_discrete = self._discretize_features(X)
        X_hmm = X_discrete[:, 0].reshape(-1, 1)

        states = self.model.predict(X_hmm)

        return self._relabel_states(X, states)

    def _discretize_features(self, X: np.ndarray) -> np.ndarray:
        """Discretiza features continuas a 0-9"""
        X_scaled = self.scaler.fit_transform(X) if not hasattr(self.scaler, 'mean_') else self.scaler.transform(X)
        X_discrete = np.digitize(X_scaled, bins=np.linspace(-3, 3, 10))
        return X_discrete

    def _relabel_states(self, X: np.ndarray, states: np.ndarray) -> np.ndarray:
        """Re-etiqueta estados por volatilidad"""
        volatility_by_state = {}
        for state in range(self.n_states):
            mask = states == state
            if mask.sum() > 0:
                volatility_by_state[state] = X[mask, 1].mean()
            else:
                volatility_by_state[state] = 0

        sorted_states = sorted(volatility_by_state.items(), key=lambda x: x[1])
        mapping = {sorted_states[i][0]: (2 - i) for i in range(self.n_states)}

        return np.array([mapping[s] for s in states])


# ==============================================================================
# MODELO 10: LSTM CLASSIFIER (Simple version)
# ==============================================================================

class LSTMPredictor(BaseStatePredictor):
    """
    LSTM Classifier (versión simplificada sin TensorFlow/PyTorch)

    NOTA: Para implementación completa, se requiere TensorFlow o PyTorch.
    Por ahora, usamos una aproximación con MLP simple de sklearn.
    """

    def __init__(self):
        super().__init__("LSTM_Simple")

    def fit(self, X: np.ndarray, y: np.ndarray):
        """Entrena MLP (simulando LSTM)"""
        self.logger.info("Entrenando LSTM (MLP simplificado)...")

        from sklearn.neural_network import MLPClassifier

        X_scaled = self.scaler.fit_transform(X)

        self.model = MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation='relu',
            solver='adam',
            max_iter=500,
            random_state=42,
            early_stopping=True
        )

        self.model.fit(X_scaled, y)

        train_acc = self.model.score(X_scaled, y)
        self.logger.info(f"✅ LSTM (MLP) entrenado (Train Acc: {train_acc:.4f})")

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predice estados"""
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)


# ==============================================================================
# MODELO 11: HMM GAUSSIAN OPTIMIZADO (PRE-ENTRENADO)
# ==============================================================================

class HMMOptimizedPredictor(BaseStatePredictor):
    """
    HMM Gaussian PRE-ENTRENADO (modelo optimizado de results/hmm/)

    Este es el modelo HMM que fue entrenado en el pipeline completo
    y cuyos estados fueron re-etiquetados. Es el modelo "oficial" del proyecto.
    """

    def __init__(self, pretrained_path: str = 'results/hmm/hmm_model.pkl'):
        super().__init__("HMM_Optimized")
        self.pretrained_path = Path(pretrained_path)
        self.state_mapping = None

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        """Carga HMM pre-entrenado del pipeline"""

        if not self.pretrained_path.exists():
            raise FileNotFoundError(
                f"❌ Modelo HMM optimizado no encontrado en {self.pretrained_path}\n"
                f"   Por favor ejecuta primero: python run_hmm_training.py"
            )

        self.logger.info(f"📂 Cargando HMM OPTIMIZADO pre-entrenado: {self.pretrained_path}")

        with open(self.pretrained_path, 'rb') as f:
            self.model = pickle.load(f)

        # Cargar state mapping si existe
        mapping_path = self.pretrained_path.parent / 'state_mapping.pkl'
        if mapping_path.exists():
            with open(mapping_path, 'rb') as f:
                self.state_mapping = pickle.load(f)
            self.logger.info(f"📂 State mapping cargado: {self.state_mapping}")

        # Ajustar scaler con los datos actuales
        self.scaler.fit(X)

        self.logger.info(f"✅ HMM OPTIMIZADO cargado exitosamente (modelo oficial del proyecto)")

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predice estados usando modelo pre-entrenado"""
        X_scaled = self.scaler.transform(X)
        states = self.model.predict(X_scaled)

        # Aplicar state mapping si existe
        if self.state_mapping:
            states = np.array([self.state_mapping.get(s, s) for s in states])

        return states


# ==============================================================================
# FACTORY FUNCTION
# ==============================================================================

def get_all_predictors(include_optimized: bool = False):
    """
    Retorna lista de predictores

    Args:
        include_optimized: Si True, incluye HMM_Optimized (modelo pre-entrenado)
                          como modelo #11
    """
    predictors = [
        HMMGaussianPredictor(n_states=3, n_iter=100),
        RandomForestPredictor(n_estimators=100),
        XGBoostPredictor(n_estimators=100),
        KMeansPredictor(n_clusters=3),
        GMMPredictor(n_components=3),
        SVMPredictor(),
        LogisticRegressionPredictor(),
        DecisionTreePredictor(max_depth=10),
        HMMMultinomialPredictor(n_states=3, n_iter=100),
        LSTMPredictor()
    ]

    if include_optimized:
        predictors.append(HMMOptimizedPredictor())

    return predictors
