"""Chia train/test (shuffle, seed, stratify)."""
"""Chia train/test (shuffle, seed, stratify)."""

import numpy as np


def _n_test(n: int, test_size: float) -> int:
    """Số mẫu test cho một nhóm n mẫu; chừa lại ít nhất 1 mẫu cho mỗi tập nếu có thể."""
    k = int(round(n * test_size))
    if n >= 2:
        k = min(max(k, 1), n - 1)
    return k


def train_test_split(texts, labels, test_size=0.2, seed=42, stratify=True):
    """Chia dữ liệu thành train/test.

    Trả về (X_train, X_test, y_train, y_test), tất cả là list.
    """
    if not 0 < test_size < 1:
        raise ValueError(f"test_size phải nằm trong (0, 1), nhận được {test_size}")
    if len(texts) != len(labels):
        raise ValueError(
            f"texts và labels phải cùng độ dài ({len(texts)} != {len(labels)})"
        )
    if len(texts) < 2:
        raise ValueError("Cần ít nhất 2 mẫu để chia train/test")

    rng = np.random.default_rng(seed)
    n = len(texts)

    if stratify:
        # Gom chỉ số theo lớp, chia riêng từng lớp để giữ tỉ lệ spam/not spam.
        groups: dict = {}
        for i, y in enumerate(labels):
            groups.setdefault(y, []).append(i)

        train_idx, test_idx = [], []
        for cls in sorted(groups):  # sorted để kết quả không phụ thuộc thứ tự xuất hiện
            idx = np.array(groups[cls])
            rng.shuffle(idx)
            k = _n_test(len(idx), test_size)
            test_idx.extend(idx[:k].tolist())
            train_idx.extend(idx[k:].tolist())

        train_idx = np.array(train_idx)
        test_idx = np.array(test_idx)
        # Gộp xong phải shuffle lại, nếu không các lớp sẽ nằm thành từng khối.
        rng.shuffle(train_idx)
        rng.shuffle(test_idx)
    else:
        idx = np.arange(n)
        rng.shuffle(idx)
        k = _n_test(n, test_size)
        test_idx, train_idx = idx[:k], idx[k:]

    X_train = [texts[i] for i in train_idx]
    X_test = [texts[i] for i in test_idx]
    y_train = [labels[i] for i in train_idx]
    y_test = [labels[i] for i in test_idx]
    return X_train, X_test, y_train, y_test