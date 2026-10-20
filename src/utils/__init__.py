"""Tiện ích: đọc dữ liệu CSV và chia train/test.

Ví dụ:
    from src.utils import load_csv, train_test_split

    texts, labels = load_csv("data/emails.csv")
    X_tr, X_te, y_tr, y_te = train_test_split(texts, labels, test_size=0.2)
"""

from .data_loader import load_csv
from .split import train_test_split

__all__ = ["load_csv", "train_test_split"]
