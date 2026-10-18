"""Phân loại email mới."""

import argparse
import sys
from pathlib import Path

import numpy as np

# Đặc tả không có scripts/__init__.py, nên thêm gốc project vào sys.path
# để chạy được cả `python -m scripts.predict` lẫn `python scripts/predict.py`.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.features.tfidf import TfidfVectorizer  # noqa: E402
from src.models.logistic_regression import LogisticRegression  # noqa: E402
from src.models.naive_bayes import MultinomialNB  # noqa: E402
from src.models.svm import LinearSVM  # noqa: E402
from src.preprocessing.tokenizer import tokenize  # noqa: E402

MODEL_DIR = ROOT / "saved_models"
MODELS = {"nb": MultinomialNB, "lr": LogisticRegression, "svm": LinearSVM}
THRESHOLD = 0.5


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phân loại một email là SPAM hay NOT SPAM.")
    p.add_argument("--model", default="lr", choices=list(MODELS),
                   help="mô hình dùng để dự đoán (mặc định: lr)")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--text", help="nội dung email")
    src.add_argument("--file", help="đường dẫn file .txt, đọc cả file như một email")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    tfidf_path = MODEL_DIR / "tfidf.json"
    model_path = MODEL_DIR / f"{args.model}.npz"
    missing = [str(p) for p in (tfidf_path, model_path) if not p.exists()]
    if missing:
        print("Lỗi: chưa có mô hình đã lưu, không thấy: " + ", ".join(missing),
              file=sys.stderr)
        print(f"Hãy huấn luyện trước bằng: python -m scripts.train --model {args.model}",
              file=sys.stderr)
        return 1

    if args.file is not None:
        try:
            with open(args.file, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
        except OSError as e:
            print(f"Lỗi: không đọc được file: {e}", file=sys.stderr)
            return 1
    else:
        text = args.text

    tokens = tokenize(text)
    vectorizer = TfidfVectorizer.load(str(tfidf_path))
    model = MODELS[args.model].load(str(model_path))
    X = vectorizer.transform([tokens])

    if not np.any(X):
        print("Cảnh báo: email không có từ nào nằm trong từ vựng đã học "
              "(rỗng hoặc toàn từ lạ), kết quả không đáng tin.", file=sys.stderr)

    try:
        proba = float(model.predict_proba(X)[0])
    except ValueError:
        # tfidf.json bị ghi đè bởi lần train khác (vd --max-features khác) -> số cột lệch.
        print(f"Lỗi: mô hình '{args.model}' không khớp với tfidf.json hiện tại "
              f"({X.shape[1]} đặc trưng). Hãy train lại: "
              f"python -m scripts.train --model {args.model}", file=sys.stderr)
        return 1

    label = "SPAM" if proba >= THRESHOLD else "NOT SPAM"
    print(f"{label} (xác suất spam: {proba:.4f}, mô hình: {args.model})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
