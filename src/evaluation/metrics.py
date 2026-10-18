"""Confusion matrix, accuracy, precision, recall, F1."""

from typing import Sequence, Union

import numpy as np

ArrayLike = Union[Sequence[int], np.ndarray]


def _to_array(y: ArrayLike, name: str) -> np.ndarray:
    """Đổi list/ndarray sang mảng 1 chiều và kiểm tra nhãn chỉ gồm 0/1."""
    arr = np.asarray(y).ravel()
    if arr.size and not np.isin(arr, (0, 1)).all():
        raise ValueError(f"{name} chỉ được chứa nhãn 0 hoặc 1")
    return arr


def _check_pair(y_true: ArrayLike, y_pred: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    t = _to_array(y_true, "y_true")
    p = _to_array(y_pred, "y_pred")
    if t.shape != p.shape:
        raise ValueError(f"y_true và y_pred phải cùng độ dài ({t.size} != {p.size})")
    return t, p


def _safe_div(num: float, den: float) -> float:
    """Chia an toàn: mẫu số bằng 0 thì trả 0.0."""
    return float(num / den) if den else 0.0


def confusion_matrix(y_true: ArrayLike, y_pred: ArrayLike) -> np.ndarray:
    """Ma trận nhầm lẫn 2x2 dạng [[TN, FP], [FN, TP]] (spam = 1)."""
    t, p = _check_pair(y_true, y_pred)
    tn = int(np.sum((t == 0) & (p == 0)))
    fp = int(np.sum((t == 0) & (p == 1)))
    fn = int(np.sum((t == 1) & (p == 0)))
    tp = int(np.sum((t == 1) & (p == 1)))
    return np.array([[tn, fp], [fn, tp]], dtype=int)


def accuracy(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Độ chính xác = (TN + TP) / tổng số mẫu."""
    (tn, fp), (fn, tp) = confusion_matrix(y_true, y_pred)
    return _safe_div(tn + tp, tn + fp + fn + tp)


def precision(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Precision của lớp spam = TP / (TP + FP)."""
    (_, fp), (_, tp) = confusion_matrix(y_true, y_pred)
    return _safe_div(tp, tp + fp)


def recall(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Recall của lớp spam = TP / (TP + FN)."""
    (_, _), (fn, tp) = confusion_matrix(y_true, y_pred)
    return _safe_div(tp, tp + fn)


def f1_score(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """F1 = 2 * P * R / (P + R), trung bình điều hòa của precision và recall."""
    p = precision(y_true, y_pred)
    r = recall(y_true, y_pred)
    return _safe_div(2 * p * r, p + r)


def classification_report(y_true: ArrayLike, y_pred: ArrayLike) -> dict:
    """Trả về dict gồm accuracy, precision, recall, f1_score và confusion_matrix (list)."""
    return {
        "accuracy": accuracy(y_true, y_pred),
        "precision": precision(y_true, y_pred),
        "recall": recall(y_true, y_pred),
        "f1_score": f1_score(y_true, y_pred),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }