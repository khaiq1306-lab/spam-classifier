
import numpy as np

from src.models.base import BaseClassifier


class MultinomialNB(BaseClassifier):
    """Multinomial Naive Bayes classifier with Laplace smoothing."""

    def __init__(self, alpha=1.0):
        if alpha <= 0:
            raise ValueError("alpha must be greater than 0")

        self.alpha = alpha
        self.classes_ = None
        self.class_log_prior_ = None
        self.feature_log_prob_ = None
        self.n_features_ = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)

        if X.ndim != 2:
            raise ValueError("X must be a 2D feature matrix")

        if y.ndim != 1 or len(y) != X.shape[0]:
            raise ValueError("y must contain one label per row of X")

        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X must not be empty")

        if np.any(X < 0):
            raise ValueError("Multinomial Naive Bayes requires non-negative features")

        self.classes_ = np.unique(y)
        self.n_features_ = X.shape[1]

        class_counts = []
        feature_log_probs = []

        for cls in self.classes_:
            X_cls = X[y == cls]
            class_counts.append(X_cls.shape[0])

            feature_counts = X_cls.sum(axis=0) + self.alpha
            feature_log_probs.append(
                np.log(feature_counts / feature_counts.sum())
            )

        class_counts = np.asarray(class_counts, dtype=np.float64)
        self.class_log_prior_ = np.log(
            class_counts / class_counts.sum()
        )
        self.feature_log_prob_ = np.vstack(feature_log_probs)

        return self

    def predict_log_proba(self, X):
        if self.classes_ is None:
            raise ValueError("Model has not been trained. Call fit() first.")

        X = np.asarray(X, dtype=np.float64)

        if X.ndim != 2 or X.shape[1] != self.n_features_:
            raise ValueError("X has an incompatible feature shape")

        if np.any(X < 0):
            raise ValueError("X must contain non-negative features")

        scores = X @ self.feature_log_prob_.T
        scores += self.class_log_prior_

        max_scores = np.max(scores, axis=1, keepdims=True)
        log_normalizers = max_scores + np.log(
            np.exp(scores - max_scores).sum(axis=1, keepdims=True)
        )
        return scores - log_normalizers
    def predict_proba(self, X):
        """Xác suất spam (lớp 1), shape (n,)."""
        log_proba = self.predict_log_proba(X)
        return np.exp(log_proba[:, list(self.classes_).index(1)])
    
    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)
    
    def save(self, path):
        """Save the trained model to a .npz file."""
        if self.classes_ is None:
            raise ValueError("Model has not been trained. Call fit() first.")

        np.savez(
            path,
            alpha=np.float64(self.alpha),
            classes=self.classes_,
            class_log_prior=self.class_log_prior_,
            feature_log_prob=self.feature_log_prob_,
            n_features=np.int64(self.n_features_),
        )
    @classmethod
    def load(cls, path):
        """Load a model previously written by save()."""
        required = (
            "alpha",
            "classes",
            "class_log_prior",
            "feature_log_prob",
            "n_features",
        )

        with np.load(path, allow_pickle=False) as data:
            missing = [key for key in required if key not in data.files]
            if missing:
                raise ValueError(f"Model file is missing fields: {missing}")

            model = cls(alpha=float(data["alpha"]))
            model.classes_ = data["classes"]
            model.class_log_prior_ = data["class_log_prior"]
            model.feature_log_prob_ = data["feature_log_prob"]
            model.n_features_ = int(data["n_features"])

        return model