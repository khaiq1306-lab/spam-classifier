"""Train mô hình, lưu vào saved_models/."""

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

from src.features.tfidf import TfidfVectorizer  # noqa: E402
from src.models.logistic_regression import LogisticRegression  # noqa: E402
from src.models.naive_bayes import MultinomialNB  # noqa: E402
from src.models.svm import LinearSVM  # noqa: E402

csv.field_size_limit(10**9)

TRAIN_CSV = ROOT / "data" / "processed" / "train.csv"
MODEL_DIR = ROOT / "saved_models"


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Huấn luyện mô hình phân loại spam.")
    p.add_argument("--model", required=True, choices=["nb", "lr", "svm"],
                   help="nb = Naive Bayes, lr = Logistic Regression, svm = Linear SVM")
    p.add_argument("--max-features", type=int, default=5000,
                   help="số từ tối đa của TF-IDF (mặc định: 5000)")
    p.add_argument("--epochs", type=int, default=200,
                   help="số epoch, chỉ cho lr/svm (mặc định: 200)")
    # lr/alpha/C không đặt mặc định ở đây: để mỗi mô hình dùng mặc định riêng của nó
    # (lr của LogisticRegression là 0.1, của LinearSVM là 0.01).
    p.add_argument("--lr", type=float, default=None, help="learning rate, chỉ cho lr/svm")
    p.add_argument("--alpha", type=float, default=None, help="làm trơn Laplace, chỉ cho nb")
    p.add_argument("--C", type=float, default=None, help="hệ số C, chỉ cho svm")
    return p.parse_args(argv)


def load_train(path: Path) -> tuple[list[list[str]], np.ndarray]:
    """Đọc train.csv (cột label,tokens) -> (docs: list[list[str]], y: np.ndarray)."""
    docs: list[list[str]] = []
    labels: list[int] = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not {"label", "tokens"} <= set(reader.fieldnames):
            raise ValueError(
                f"{path} cần có cột 'label' và 'tokens', tìm thấy: {reader.fieldnames}"
            )
        for row in reader:
            label = int(row["label"])
            if label not in (0, 1):
                raise ValueError(f"Nhãn không hợp lệ {label} ở dòng {reader.line_num}")
            docs.append((row["tokens"] or "").split())
            labels.append(label)
    if not docs:
        raise ValueError(f"{path} không có dữ liệu")
    return docs, np.array(labels, dtype=int)


def build_model(args: argparse.Namespace):
    """Tạo mô hình, chỉ truyền tham số thuộc về mô hình đó."""
    if args.model == "nb":
        kwargs = {}
        if args.alpha is not None:
            kwargs["alpha"] = args.alpha
        return MultinomialNB(**kwargs)

    kwargs = {"epochs": args.epochs}
    if args.lr is not None:
        kwargs["lr"] = args.lr
    if args.model == "lr":
        return LogisticRegression(**kwargs)
    if args.C is not None:
        kwargs["C"] = args.C
    return LinearSVM(**kwargs)


def warn_ignored(args: argparse.Namespace) -> None:
    ignored = []
    if args.alpha is not None and args.model != "nb":
        ignored.append("--alpha")
    if args.lr is not None and args.model == "nb":
        ignored.append("--lr")
    if args.C is not None and args.model != "svm":
        ignored.append("--C")
    for flag in ignored:
        print(f"Cảnh báo: bỏ qua {flag} vì --model {args.model}", file=sys.stderr)


def main(argv=None) -> int:
    args = parse_args(argv)
    warn_ignored(args)

    try:
        docs, y = load_train(TRAIN_CSV)
    except FileNotFoundError:
        print(f"Lỗi: không thấy {TRAIN_CSV}. Hãy chạy scripts/prepare_data.py trước.",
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

    model = build_model(args)
    t0 = time.perf_counter()
    model.fit(X, y)
    elapsed = time.perf_counter() - t0

    if args.model in ("lr", "svm"):
        history = getattr(model, "loss_history", None)
        if history is not None and len(history) > 0:
            print(f"Loss cuối: {history[-1]:.6f}")
    print(f"Thời gian train ({args.model}): {elapsed:.2f}s")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    vectorizer.save(str(MODEL_DIR / "tfidf.json"))
    model.save(str(MODEL_DIR / f"{args.model}.npz"))
    print(f"Đã lưu {MODEL_DIR / 'tfidf.json'} và {MODEL_DIR / (args.model + '.npz')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
