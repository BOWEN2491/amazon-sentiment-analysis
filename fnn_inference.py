"""NumPy-only inference for the Group Phi feedforward network (no PyTorch needed in the app)."""

import numpy as np

LABELS = ("Negative", "Neutral", "Positive")


class FNNClassifier:
    """predict/predict_proba wrapper so the app treats the network like the sklearn models.

    ``weights`` holds the trained layers as NumPy arrays: ``net.0``, ``net.3`` and ``net.6``
    each with ``.weight`` (out, in) and ``.bias``. Dropout is inactive at inference.
    """

    def __init__(self, weights, labels=LABELS):
        self.classes_ = np.array(labels)
        self.layers = [(np.asarray(weights[f"net.{i}.weight"], dtype=np.float32),
                        np.asarray(weights[f"net.{i}.bias"], dtype=np.float32)) for i in (0, 3, 6)]

    def predict_proba(self, X):
        h = X.toarray().astype(np.float32) if hasattr(X, "toarray") else np.asarray(X, dtype=np.float32)
        for n, (w, b) in enumerate(self.layers):
            h = h @ w.T + b
            if n < len(self.layers) - 1:
                h = np.maximum(h, 0.0)
        h = h - h.max(axis=1, keepdims=True)
        e = np.exp(h)
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
