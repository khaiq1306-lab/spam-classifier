"""Train mô hình, lưu vào saved_models/.

Chạy không tham số (`python scripts/train.py` hoặc `python -m scripts.train`)
sẽ train cả 3 mô hình với tham số đã chọn sẵn (xem PRESETS):
  nb:  --alpha 1.0
  lr:  --lr 10 --epochs 300
  svm: --C 1.0 --lr 1 --epochs 100
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

# Đặc tả không có scripts/__init__.py, nên thêm gốc project vào sys.path
# để chạy được cả `python -m scripts.train` lẫn `python scripts/train.py`.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.features import TfidfVectorizer  # noqa: E402
from src.models import LinearSVM, LogisticRegression, MultinomialNB  # noqa: E402
from src.utils import get_logger  # noqa: E402

csv.field_size_limit(10**9)

TRAIN_NPZ = ROOT / "data" / "processed" / "train.npz"
MODEL_DIR = ROOT / "saved_models"


# Tham số đã chọn sẵn cho từng mô hình (giống demo.ipynb). Không truyền --model
# thì train cả 3 mô hình với đúng các tham số này.
PRESETS = {
    "nb": {"alpha": 1.0},
    "lr": {"lr": 10.0, "epochs": 300},
    "svm": {"C": 1.0, "lr": 1.0, "epochs": 100},
}
MODEL_NAMES = ("nb", "lr", "svm")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Huấn luyện mô hình phân loại spam. Không truyền --model thì train "
                    "cả 3 mô hình (nb, lr, svm) với tham số đã chọn sẵn (PRESETS).",
        epilog="ví dụ: python -m scripts.train   hoặc   python -m scripts.train --model svm --C 2.0",
    )
    p.add_argument("--model", default="all", choices=[*MODEL_NAMES, "all"],
                   help="mô hình cần train (mặc định: all = cả nb, lr, svm)")
    p.add_argument("--max-features", type=int, default=5000,
                   help="số từ tối đa của TF-IDF (mặc định: 5000)")
    # epochs/lr/alpha/C mặc định là None: lấy từ PRESETS của từng mô hình,
    # nếu truyền trên CLI thì ghi đè lên preset.
    p.add_argument("--epochs", type=int, default=None,
                   help="ghi đè số epoch cho lr/svm (mặc định theo preset: lr 300, svm 100)")
    p.add_argument("--lr", type=float, default=None, help="ghi đè learning rate cho lr/svm")
    p.add_argument("--alpha", type=float, default=None, help="ghi đè alpha (Laplace) cho nb")
    p.add_argument("--C", type=float, default=None, help="ghi đè hệ số C cho svm")
    return p.parse_args(argv)


def load_train(path: Path) -> tuple[list[list[str]], np.ndarray]:
    """Đọc train.npy (mảng labels + docs đã tách từ) -> (docs: list[list[str]], y: np.ndarray)."""
    with np.load(path, allow_pickle=True) as data:
        if "docs" not in data.files or "labels" not in data.files:
            raise ValueError(f"{path} cần chứa mảng 'docs' và 'labels'")
        docs = data["docs"].tolist()
        labels = data["labels"]
    docs = [d.split() if isinstance(d, str) else list(d) for d in docs]
    if not docs:
        raise ValueError(f"{path} không có dữ liệu")
    return docs, np.asarray(labels, dtype=int)


def build_model(name: str, args: argparse.Namespace):
    """Tạo (model, kwargs đã dùng): bắt đầu từ PRESETS[name], rồi ghi đè bằng tham số CLI."""
    kwargs = dict(PRESETS[name])
    if name == "nb":
        if args.alpha is not None:
            kwargs["alpha"] = args.alpha
        return MultinomialNB(**kwargs), kwargs

    if args.epochs is not None:
        kwargs["epochs"] = args.epochs
    if args.lr is not None:
        kwargs["lr"] = args.lr
    if name == "lr":
        return LogisticRegression(**kwargs), kwargs
    if args.C is not None:
        kwargs["C"] = args.C
    return LinearSVM(**kwargs), kwargs


def warn_ignored(args: argparse.Namespace, name: str | None) -> None:
    """Báo các cờ không áp dụng. name=None nghĩa là đang chạy 'all' -> dùng preset, bỏ qua cờ riêng."""
    if name is None:
        ignored = [flag for flag, v in (("--epochs", args.epochs), ("--lr", args.lr),
                                        ("--alpha", args.alpha), ("--C", args.C))
                   if v is not None]
        for flag in ignored:
            print(f"Cảnh báo: bỏ qua {flag} vì đang train 'all' với tham số đã chọn sẵn (PRESETS)",
                  file=sys.stderr)
        return
    ignored = []
    if args.alpha is not None and name != "nb":
        ignored.append("--alpha")
    if args.lr is not None and name == "nb":
        ignored.append("--lr")
    if args.C is not None and name != "svm":
        ignored.append("--C")
    if args.epochs is not None and name == "nb":
        ignored.append("--epochs")
    for flag in ignored:
        print(f"Cảnh báo: bỏ qua {flag} vì --model {name}", file=sys.stderr)


def main(argv=None) -> int:
    args = parse_args(argv)
    names = list(MODEL_NAMES) if args.model == "all" else [args.model]
    warn_ignored(args, None if args.model == "all" else args.model)
    logger = get_logger("train")
    t_start = time.perf_counter()

    try:
        docs, y = load_train(TRAIN_NPZ)
    except FileNotFoundError:
        print(f"Lỗi: không thấy {TRAIN_NPZ}. Hãy chạy scripts/prepare_data.py trước.",
              file=sys.stderr)
        return 1
    except ValueError as e:
        print(f"Lỗi: {e}", file=sys.stderr)
        return 1
    print(f"Đã đọc {len(docs)} mẫu train, spam {y.mean():.2%}")

    t0 = time.perf_counter()
    vectorizer = TfidfVectorizer(max_features=args.max_features)
    X = vectorizer.fit_transform(docs)
    print(f"TF-IDF: {X.shape[0]} mẫu x {X.shape[1]} đặc trưng "
          f"({time.perf_counter() - t0:.2f}s)")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    vectorizer.save(str(MODEL_DIR / "tfidf.json"))
    print(f"Đã lưu {MODEL_DIR / 'tfidf.json'}")

    for name in names:
        model, kwargs = build_model(name, args)
        t0 = time.perf_counter()
        model.fit(X, y)
        elapsed = time.perf_counter() - t0

        if name in ("lr", "svm"):
            history = getattr(model, "loss_history", None)
            if history is not None and len(history) > 0:
                print(f"Loss cuối ({name}): {history[-1]:.6f}")
        model.save(str(MODEL_DIR / f"{name}.npz"))
        print(f"Thời gian train ({name}): {elapsed:.2f}s -> Đã lưu {MODEL_DIR / (name + '.npz')}")
        logger.info("Train xong mô hình %s trong %.2fs với tham số %s; lưu %s",
                    name, elapsed, kwargs, MODEL_DIR / (name + ".npz"))

    logger.info("Train xong toàn bộ trong %.2fs: %d mô hình (%s); TF-IDF %d đặc trưng; "
                "lưu tfidf.json + các file .npz vào %s",
                time.perf_counter() - t_start, len(names), ", ".join(names), X.shape[1], MODEL_DIR)
    return 0


if __name__ == "__main__":
    sys.exit(main())
