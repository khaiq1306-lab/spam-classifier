"""Linear SVM (hinge loss, SGD)."""

import numpy as np


class LinearSVM:
    def __init__(self, C=1.0, lr=0.01, epochs=200, seed=42):
        self.C = C
        self.lr = lr
        self.epochs = epochs
        self.seed = seed

        self.w = None
        self.b = 0.0

    def sigmoid(self, z):
        z = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z))

    def decision_function(self, X):
        X = np.asarray(X, dtype=float)

        if self.w is None:
            raise ValueError("Model chua duoc huan luyen. Hay goi fit() truoc.")

        return X @ self.w + self.b

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int).reshape(-1)

        # Chuyen nhan 0/1 thanh -1/+1
        y_svm = np.where(y == 1, 1.0, -1.0)

        n_samples, n_features = X.shape

        self.w = np.zeros(n_features, dtype=float)
        self.b = 0.0

        rng = np.random.default_rng(self.seed)
        batch_size = 64

        for _ in range(self.epochs):
            # Tron thu tu du lieu moi epoch
            indices = rng.permutation(n_samples)
            X_shuffled = X[indices]
            y_shuffled = y_svm[indices]

            for start in range(0, n_samples, batch_size):
                end = min(start + batch_size, n_samples)

                X_batch = X_shuffled[start:end]
                y_batch = y_shuffled[start:end]

                # Tinh margin
                margins = y_batch * (X_batch @ self.w + self.b)

                # Chi cap nhat cac mau vi pham margin
                violating = margins < 1

                grad_w = self.w.copy()
                grad_b = 0.0

                if np.any(violating):
                    X_v = X_batch[violating]
                    y_v = y_batch[violating]

                    grad_w -= self.C * np.mean(
                        y_v[:, None] * X_v, axis=0
                    )
                    grad_b -= self.C * np.mean(y_v)

                self.w -= self.lr * grad_w
                self.b -= self.lr * grad_b

        return self

    def predict_proba(self, X):
        scores = self.decision_function(X)
        return self.sigmoid(scores)

    def predict(self, X, threshold=0.5):
        probabilities = self.predict_proba(X)
        return (probabilities >= threshold).astype(int)

    def save(self, path):
        if self.w is None:
            raise ValueError("Model chua duoc huan luyen.")

        np.savez(
            path,
            w=self.w,
            b=self.b,
            C=self.C,
            lr=self.lr,
            epochs=self.epochs,
            seed=self.seed
        )

    @classmethod
    def load(cls, path):
        data = np.load(path)

        model = cls(
            C=float(data["C"]),
            lr=float(data["lr"]),
            epochs=int(data["epochs"]),
            seed=int(data["seed"])
        )

        model.w = data["w"]
        model.b = float(data["b"])

        data.close()
        return model
