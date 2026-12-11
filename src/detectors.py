"""
Detector Implementations
-------------------------
Three unsupervised anomaly detectors benchmarked under identical conditions:

1. Isolation Forest (IF)
   - Tree ensemble that isolates anomalies via random splits
   - O(n log n) training, fast inference
   - Prior work: Liu et al. (2008); Idowu (2025)

2. One-Class SVM (OC-SVM)
   - Kernel-based boundary around normal data in feature space
   - RBF kernel; nu parameter controls contamination estimate
   - Prior work: Schölkopf et al. (2001)

3. Autoencoder (AE)
   - Neural reconstruction error as anomaly signal
   - Trained to minimise reconstruction loss on normal data
   - Anomalies produce higher reconstruction error at inference
   - Prior work: Sakurada & Yairi (2014)

All three expose the same interface:
    fit(X_train)  →  self
    raw_score(X)  →  np.ndarray  (higher = more anomalous, model units)
    score(X)      →  np.ndarray  (raw score rescaled with training statistics)
    threshold_for_fpr(X_val_normal, target_fpr)  →  float
    predict(X, threshold)  →  np.ndarray  (1 = anomaly, 0 = normal)
    evaluate(X, y, threshold)  →  dict

Score calibration
-----------------
score() rescales raw scores with the minimum and maximum raw score seen on
the TRAINING data, stored at fit() time. A sample's score therefore depends
only on that sample, never on the other samples scored in the same call.
Training samples fall between 0 and 1; values above 1 are more anomalous than
anything seen in training. Thresholds should be chosen on held-out normal data
with threshold_for_fpr(), not on the test set.
"""

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    classification_report, precision_recall_curve
)
import warnings
warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Shared base
# ---------------------------------------------------------------------------

class BaseDetector:
    name: str = "BaseDetector"

    def __init__(self):
        self.scaler = StandardScaler()
        self.is_fitted = False

    def _scale_fit(self, X: np.ndarray) -> np.ndarray:
        return self.scaler.fit_transform(X)

    def _scale(self, X: np.ndarray) -> np.ndarray:
        return self.scaler.transform(X)

    def raw_score(self, X: np.ndarray) -> np.ndarray:
        """Unscaled anomaly score in model units (higher = more anomalous)."""
        raise NotImplementedError

    def _calibrate(self, X_train: np.ndarray) -> None:
        """Store training score range so score() is batch independent."""
        raw = self.raw_score(X_train)
        self._ref_min = float(raw.min())
        self._ref_max = float(raw.max())

    def score(self, X: np.ndarray) -> np.ndarray:
        assert self.is_fitted, "Call fit() first."
        raw = self.raw_score(X)
        return (raw - self._ref_min) / (self._ref_max - self._ref_min + 1e-10)

    def threshold_for_fpr(self, X_val_normal: np.ndarray,
                          target_fpr: float = 0.05) -> float:
        """Threshold that flags about target_fpr of held-out normal data."""
        return float(np.quantile(self.score(X_val_normal), 1 - target_fpr))

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        scores = self.score(X)
        return (scores >= threshold).astype(int)

    def evaluate(self, X: np.ndarray, y: np.ndarray,
                 threshold: float = 0.5) -> dict:
        y = np.asarray(y).astype(int)   # float labels would break report keys
        scores = self.score(X)
        preds  = (scores >= threshold).astype(int)
        report = classification_report(y, preds, output_dict=True,
                                       zero_division=0)
        try:
            auc   = roc_auc_score(y, scores)
            ap    = average_precision_score(y, scores)
        except Exception:
            auc = ap = 0.0

        return {
            "detector": self.name,
            "threshold": threshold,
            "auc_roc": round(auc, 4),
            "avg_precision": round(ap, 4),
            "f1_anomaly": round(report.get("1", {}).get("f1-score", 0), 4),
            "precision_anomaly": round(report.get("1", {}).get("precision", 0), 4),
            "recall_anomaly": round(report.get("1", {}).get("recall", 0), 4),
            "f1_normal": round(report.get("0", {}).get("f1-score", 0), 4),
            "accuracy": round(report.get("accuracy", 0), 4),
        }


# ---------------------------------------------------------------------------
# 1. Isolation Forest
# ---------------------------------------------------------------------------

class IsolationForestDetector(BaseDetector):
    """
    Isolation Forest anomaly detector.

    Raw score is the negated score_samples output: shorter average path
    length gives a higher raw score, meaning more anomalous.
    """
    name = "Isolation Forest"

    def __init__(self, n_estimators: int = 200, contamination: float = 0.05,
                 random_state: int = 42):
        super().__init__()
        self.model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=random_state,
            n_jobs=-1
        )

    def fit(self, X: np.ndarray) -> "IsolationForestDetector":
        X_s = self._scale_fit(X)
        self.model.fit(X_s)
        self.is_fitted = True
        self._calibrate(X)
        return self

    def raw_score(self, X: np.ndarray) -> np.ndarray:
        X_s = self._scale(X)
        return -self.model.score_samples(X_s)   # higher = more anomalous


# ---------------------------------------------------------------------------
# 2. One-Class SVM
# ---------------------------------------------------------------------------

class OneClassSVMDetector(BaseDetector):
    """
    One-Class SVM anomaly detector (RBF kernel).

    decision_function returns signed distance from the hyperplane;
    negative = anomaly. The raw score is its negation, so higher = more anomalous.
    """
    name = "One-Class SVM"

    def __init__(self, nu: float = 0.05, kernel: str = "rbf",
                 gamma: str = "scale"):
        super().__init__()
        self.model = OneClassSVM(nu=nu, kernel=kernel, gamma=gamma)

    def fit(self, X: np.ndarray) -> "OneClassSVMDetector":
        X_s = self._scale_fit(X)
        self.model.fit(X_s)
        self.is_fitted = True
        self._calibrate(X)
        return self

    def raw_score(self, X: np.ndarray) -> np.ndarray:
        X_s = self._scale(X)
        return -self.model.decision_function(X_s)  # higher = more anomalous


# ---------------------------------------------------------------------------
# 3. Autoencoder
# ---------------------------------------------------------------------------

class AutoencoderDetector(BaseDetector):
    """
    Shallow Autoencoder anomaly detector (pure NumPy implementation).

    Architecture: input → 16 → 8 → 4 → 8 → 16 → output
    Trained to minimise MSE reconstruction loss on normal data.
    Anomalies produce higher reconstruction error at inference.

    Uses sigmoid activations and mini-batch SGD with momentum.
    No PyTorch/TensorFlow dependency — reproducible in any environment.
    """
    name = "Autoencoder"

    def __init__(self, hidden_dims: list = None, epochs: int = 80,
                 lr: float = 0.005, batch_size: int = 64,
                 random_state: int = 42):
        super().__init__()
        self.hidden_dims = hidden_dims or [16, 8, 4]
        self.epochs      = epochs
        self.lr          = lr
        self.batch_size  = batch_size
        self.rng         = np.random.default_rng(random_state)
        self.weights     = []
        self.biases      = []
        self.train_losses = []

    # --- Activation ---
    def _sigmoid(self, x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))

    def _sigmoid_deriv(self, s):
        return s * (1 - s)

    def _relu(self, x):
        return np.maximum(0, x)

    def _relu_deriv(self, x):
        return (x > 0).astype(float)

    # --- Weight initialisation (Xavier) ---
    def _init_weights(self, n_input: int):
        dims = [n_input] + self.hidden_dims + self.hidden_dims[-2::-1] + [n_input]
        self.weights = []
        self.biases  = []
        for i in range(len(dims) - 1):
            fan_in, fan_out = dims[i], dims[i+1]
            std = np.sqrt(2.0 / (fan_in + fan_out))
            self.weights.append(self.rng.normal(0, std, (fan_in, fan_out)))
            self.biases.append(np.zeros((1, fan_out)))

    # --- Forward pass ---
    def _forward(self, X):
        activations = [X]
        h = X
        for i, (W, b) in enumerate(zip(self.weights, self.biases)):
            z = h @ W + b
            # Last layer: linear; all others: sigmoid
            h = z if i == len(self.weights) - 1 else self._sigmoid(z)
            activations.append(h)
        return activations

    # --- Backprop ---
    def _backward(self, activations, X_orig):
        output = activations[-1]
        delta  = (output - X_orig) / X_orig.shape[0]   # MSE gradient

        dW_list = []
        db_list = []

        for i in range(len(self.weights) - 1, -1, -1):
            dW = activations[i].T @ delta
            db = delta.sum(axis=0, keepdims=True)
            dW_list.insert(0, dW)
            db_list.insert(0, db)

            if i > 0:
                delta = (delta @ self.weights[i].T) * self._sigmoid_deriv(activations[i])

        return dW_list, db_list

    def fit(self, X: np.ndarray) -> "AutoencoderDetector":
        X_s = self._scale_fit(X)
        n, d = X_s.shape
        self._init_weights(d)

        # Momentum buffers
        vW = [np.zeros_like(w) for w in self.weights]
        vb = [np.zeros_like(b) for b in self.biases]
        momentum = 0.9

        for epoch in range(self.epochs):
            idx = self.rng.permutation(n)
            X_s = X_s[idx]
            epoch_loss = 0.0

            for start in range(0, n, self.batch_size):
                batch = X_s[start:start + self.batch_size]
                activations = self._forward(batch)
                loss = np.mean((activations[-1] - batch) ** 2)
                epoch_loss += loss

                dW, db = self._backward(activations, batch)
                for i in range(len(self.weights)):
                    vW[i] = momentum * vW[i] - self.lr * dW[i]
                    vb[i] = momentum * vb[i] - self.lr * db[i]
                    self.weights[i] += vW[i]
                    self.biases[i]  += vb[i]

            self.train_losses.append(epoch_loss)

        self.is_fitted = True
        self._calibrate(X)
        return self

    def reconstruct(self, X: np.ndarray) -> np.ndarray:
        X_s = self._scale(X)
        activations = self._forward(X_s)
        return activations[-1]

    def raw_score(self, X: np.ndarray) -> np.ndarray:
        """Mean squared reconstruction error per sample."""
        X_s = self._scale(X)
        reconstructed = self.reconstruct(X)
        return np.mean((X_s - reconstructed) ** 2, axis=1)


# ---------------------------------------------------------------------------
# Detector registry
# ---------------------------------------------------------------------------

def build_detectors() -> list[BaseDetector]:
    return [
        IsolationForestDetector(n_estimators=200, contamination=0.05),
        OneClassSVMDetector(nu=0.05, kernel="rbf"),
        AutoencoderDetector(hidden_dims=[16, 8, 4], epochs=80, lr=0.005),
    ]
