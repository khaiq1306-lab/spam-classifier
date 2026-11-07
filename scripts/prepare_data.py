"""raw -> processed."""

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

# Đặc tả không có scripts/__init__.py, nên thêm gốc project vào sys.path
# để import `src...` chạy được cả với `python -m scripts.prepare_data`
# lẫn `python scripts/prepare_data.py`.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.preprocessing import tokenize  # noqa: E402
from src.utils import get_logger, load_csv, train_test_split  # noqa: E402


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Chuyển CSV thô thành train/test đã tách từ.")
    p.add_argument("--input", default=str(ROOT / "data" / "raw" / "emails.csv"),
                   help="CSV gốc (mặc định: data/raw/emails.csv)")
    p.add_argument("--out", default=str(ROOT / "data" / "processed"),
                   help="thư mục ghi train.npz + train.csv và test.npz + test.csv (mặc định: data/processed)")
    p.add_argument("--test-size", type=float, default=0.2, help="tỉ lệ tập test (mặc định: 0.2)")
    p.add_argument("--seed", type=int, default=42, help="seed để chia tái lập (mặc định: 42)")
    return p.parse_args(argv)


def write_split(path: Path, docs: list[str], labels: list[int]) -> None:
    """Ghi cả hai định dạng: .npz (dùng cho train/evaluate) và .csv (dễ mở xem)."""
    np.savez(path, labels=np.array(labels, dtype=int), docs=np.array(docs, dtype=object))

    # Phiên bản CSV dễ đọc, cùng tên cơ sở, chỉ thay phần mở rộng.
    csv_path = path.with_suffix(".csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["label", "tokens"])
        writer.writerows(zip(labels, docs))


def spam_ratio(labels: list[int]) -> str:
    return f"{sum(labels) / len(labels):.2%}" if labels else "n/a"


def main(argv=None) -> int:
    args = parse_args(argv)
    logger = get_logger("prepare_data")
    t_start = time.perf_counter()

    try:
        texts, labels = load_csv(args.input)
    except (FileNotFoundError, ValueError) as e:
        print(f"Lỗi: {e}", file=sys.stderr)
        return 1
    print(f"Đã đọc {len(texts)} email từ {args.input}")

    docs: list[str] = []
    ys: list[int] = []
    seen: set[str] = set()
    n_empty = n_dup = 0
    for text, label in zip(texts, labels):
        joined = " ".join(tokenize(text))
        if not joined:
            n_empty += 1
            continue
        # Loại trùng theo chuỗi token (thứ mô hình thực sự nhìn thấy) để email chỉ khác
        # hoa/thường hay khoảng trắng cũng không lọt sang cả train lẫn test.
        # Làm TRƯỚC khi chia để tránh rò rỉ dữ liệu; giữ bản xuất hiện đầu tiên.
        if joined in seen:
            n_dup += 1
            continue
        seen.add(joined)
        docs.append(joined)
        ys.append(label)
    print(f"Bỏ {n_empty} email rỗng sau xử lý, {n_dup} email trùng; còn {len(docs)} email")

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            docs, ys, test_size=args.test_size, seed=args.seed, stratify=True
        )
    except ValueError as e:
        print(f"Lỗi: {e}", file=sys.stderr)
        return 1

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_split(out_dir / "train.npz", X_train, y_train)
    write_split(out_dir / "test.npz", X_test, y_test)

    print(f"Train: {len(X_train)} mẫu, spam {spam_ratio(y_train)}")
    print(f"Test : {len(X_test)} mẫu, spam {spam_ratio(y_test)}")
    print(f"Đã ghi {out_dir / 'train.npz'} + {out_dir / 'train.csv'}")
    print(f"Đã ghi {out_dir / 'test.npz'} + {out_dir / 'test.csv'}")
    elapsed = time.perf_counter() - t_start
    logger.info(
        "Xử lý dữ liệu xong trong %.2fs: đọc %d email, bỏ %d rỗng + %d trùng, còn %d; "
        "train %d (spam %s), test %d (spam %s); ghi vào %s",
        elapsed, len(texts), n_empty, n_dup, len(docs),
        len(X_train), spam_ratio(y_train), len(X_test), spam_ratio(y_test), out_dir,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())