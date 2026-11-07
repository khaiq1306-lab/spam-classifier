"""Tiện ích: đọc dữ liệu CSV, chia train/test, ghi log pipeline.

Ví dụ:
    from src.utils import load_csv, train_test_split, get_logger

    texts, labels = load_csv("data/emails.csv")
    X_tr, X_te, y_tr, y_te = train_test_split(texts, labels, test_size=0.2)
    logger = get_logger("prepare_data")
"""

from .data_loader import load_csv
from .logger import get_logger
from .split import train_test_split

__all__ = ["load_csv", "get_logger", "train_test_split"]
