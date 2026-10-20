"""Đánh giá mô hình: ma trận nhầm lẫn, accuracy, precision, recall, F1.

Ví dụ:
    from src.evaluation import classification_report

    report = classification_report(y_test, y_pred)
"""

from .metrics import (
    accuracy,
    classification_report,
    confusion_matrix,
    f1_score,
    precision,
    recall,
)

__all__ = [
    "confusion_matrix",
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "classification_report",
]
