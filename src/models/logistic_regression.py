"""Logistic Regression (gradient descent)."""

import numpy as np


class LogisticRegression:
    def __init__(self, lr=0.1, epochs=200, l2=0.0, seed=42):
        self.lr = lr
        self.epochs = epochs
        self.l2 = l2
        self.seed = seed

        self.w = None
        self.b = 0.0
        self.loss_history = []

    def sigmoid(self, z):
        z = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z))

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)

        n_samples, n_features = X.shape

        rng = np.random.default_rng(self.seed)
        self.w = rng.normal(0, 0.01, n_features)
        self.b = 0.0
        self.loss_history = []

        for _ in range(self.epochs):
            # Tinh xac suat du doan
            z = X @ self.w + self.b
            y_pred = self.sigmoid(z)

            # Tinh gradient
            error = y_pred - y
            dw = (X.T @ error) / n_samples
            db = np.mean(error)

            # Them L2 regularization cho trong so
            dw += self.l2 * self.w

            # Cap nhat trong so va bias
            self.w -= self.lr * dw
            self.b -= self.lr * db

            # Tinh binary cross-entropy loss
            z = X @ self.w + self.b
            y_pred = np.clip(self.sigmoid(z), 1e-15, 1 - 1e-15)

            loss = -np.mean(
                y * np.log(y_pred)
                + (1 - y) * np.log(1 - y_pred)
            )
            loss += (self.l2 / 2) * np.sum(self.w ** 2)

            self.loss_history.append(float(loss))

        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)

        if self.w is None:
            raise ValueError("Model chua duoc huan luyen. Hay goi fit() truoc.")

        return self.sigmoid(X @ self.w + self.b)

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
            lr=self.lr,
            epochs=self.epochs,
            l2=self.l2,
            seed=self.seed
        )

    @classmethod
    def load(cls, path):
        data = np.load(path)

        model = cls(
            lr=float(data["lr"]),
            epochs=int(data["epochs"]),
            l2=float(data["l2"]),
            seed=int(data["seed"])
        )

        model.w = data["w"]
        model.b = float(data["b"])

        data.close()
        return model
