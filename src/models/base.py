
from abc import ABC, abstractmethod


class BaseClassifier(ABC):
    """Base class for spam email classifiers."""

    @abstractmethod
    def fit(self, X, y):
        """Train the model using feature matrix X and labels y."""
        pass

    @abstractmethod
    def predict(self, X):
        """Predict class labels for input feature matrix X."""
        pass
