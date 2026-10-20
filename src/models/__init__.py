"""Các mô hình phân loại spam, tự cài đặt chỉ dùng NumPy.

Ví dụ:
    from src.models import LogisticRegression, MultinomialNB, LinearSVM

    model = MultinomialNB(alpha=1.0).fit(X_train, y_train)
    y_pred = model.predict(X_test)
"""

from .base import BaseClassifier
from .logistic_regression import LogisticRegression
from .naive_bayes import MultinomialNB
from .svm import LinearSVM

__all__ = [
    "BaseClassifier",
    "MultinomialNB",
    "LogisticRegression",
    "LinearSVM",
]
