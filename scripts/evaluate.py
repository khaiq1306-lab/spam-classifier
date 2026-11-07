"""Đánh giá trên tập test, so sánh mô hình."""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

# Đặc tả không có scripts/__init__.py, nên thêm gốc project vào sys.path
# để chạy được cả `python -m scripts.evaluate` lẫn `python scripts/evaluate.py`.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.evaluation import classification_report  # noqa: E402
from src.features import TfidfVectorizer  # noqa: E402
from src.models import LinearSVM, LogisticRegression, MultinomialNB  # noqa: E402
from src.utils import get_logger  # noqa: E402

csv.field_size_limit(10**9)

TEST_NPZ = ROOT / "data" / "processed" / "test.npz"
MODEL_DIR = ROOT / "saved_models"
REPORT_DIR = ROOT / "reports"

MODELS = {"nb": MultinomialNB, "lr": LogisticRegression, "svm": LinearSVM}
METRICS = ("accuracy", "precision", "recall", "f1_score")


class ModelUnavailable(Exception):
    """Mô hình chưa train hoặc không dùng được với tfidf hiện tại."""


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Đánh giá mô hình phân loại spam trên tập test.")
    p.add_argument("--model", default="all", choices=[*MODELS, "all"],
                   help="mô hình cần đánh giá (mặc định: all)")
    return p.parse_args(argv)


def load_test(path: Path) -> tuple[list[list[str]], np.ndarray]:
    """Đọc test.npy (mảng labels + docs đã tách từ) -> (docs: list[list[str]], y: np.ndarray)."""
    with np.load(path, allow_pickle=True) as data:
        if "docs" not in data.files or "labels" not in data.files:
            raise ValueError(f"{path} cần chứa mảng 'docs' và 'labels'")
        docs = data["docs"].tolist()
        labels = data["labels"]
    docs = [d.split() if isinstance(d, str) else list(d) for d in docs]
    if not docs:
        raise ValueError(f"{path} không có dữ liệu")
    return docs, np.asarray(labels, dtype=int)


def evaluate_model(name: str, X: np.ndarray, y: np.ndarray) -> dict:
    """Nạp mô hình, dự đoán trên X và trả về classification_report."""
    path = MODEL_DIR / f"{name}.npz"
    if not path.exists():
        raise ModelUnavailable(f"chưa train (không thấy {path})")
    model = MODELS[name].load(str(path))
    try:
        y_pred = model.predict(X)
    except ValueError as e:
        # tfidf.json bị ghi đè bởi lần train khác (vd --max-features khác) -> số cột lệch.
        raise ModelUnavailable(
            f"không khớp với tfidf.json hiện tại ({X.shape[1]} đặc trưng); "
            f"hãy train lại mô hình này"
        ) from e
    return classification_report(y, y_pred)


def print_report(name: str, report: dict) -> None:
    (tn, fp), (fn, tp) = report["confusion_matrix"]
    print(f"=== {name} ===")
    print(f"Accuracy : {report['accuracy']:.4f}")
    print(f"Precision: {report['precision']:.4f}")
    print(f"Recall   : {report['recall']:.4f}")
    print(f"F1       : {report['f1_score']:.4f}")
    print("Confusion matrix [[TN, FP], [FN, TP]]:")
    w = max(len(str(v)) for v in (tn, fp, fn, tp)) + 2
    print(f"{'':>10}{'pred 0':>{w + 4}}{'pred 1':>{w + 4}}")
    print(f"{'true 0':>10}{tn:>{w + 4}}{fp:>{w + 4}}")
    print(f"{'true 1':>10}{fn:>{w + 4}}{tp:>{w + 4}}")
    print()


def print_comparison(reports: dict[str, dict]) -> None:
    best_f1 = max(r["f1_score"] for r in reports.values())
    print("=== So sánh mô hình ===")
    print(f"{'Model':<8}{'Accuracy':>10}{'Precision':>11}{'Recall':>9}{'F1':>9}")
    print("-" * 47)
    for name, r in reports.items():
        mark = "  *" if r["f1_score"] == best_f1 else ""
        print(f"{name:<8}{r['accuracy']:>10.4f}{r['precision']:>11.4f}"
              f"{r['recall']:>9.4f}{r['f1_score']:>9.4f}{mark}")
    print("* = F1 cao nhất")


def main(argv=None) -> int:
    args = parse_args(argv)
    names = list(MODELS) if args.model == "all" else [args.model]
    logger = get_logger("evaluate")
    t_start = time.perf_counter()

    try:
        docs, y = load_test(TEST_NPZ)
    except FileNotFoundError:
        print(f"Lỗi: không thấy {TEST_NPZ}. Hãy chạy scripts/prepare_data.py trước.",
              file=sys.stderr)
        return 1
    except ValueError as e:
        print(f"Lỗi: {e}", file=sys.stderr)
        return 1

    tfidf_path = MODEL_DIR / "tfidf.json"
    if not tfidf_path.exists():
        print(f"Lỗi: không thấy {tfidf_path}. Hãy chạy scripts/train.py trước.",
              file=sys.stderr)
        return 1
    X = TfidfVectorizer.load(str(tfidf_path)).transform(docs)
    print(f"Test: {len(docs)} mẫu, spam {y.mean():.2%}, {X.shape[1]} đặc trưng\n")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    reports: dict[str, dict] = {}
    for name in names:
        try:
            report = evaluate_model(name, X, y)
        except ModelUnavailable as e:
            if args.model == "all":
                print(f"Cảnh báo: bỏ qua mô hình '{name}': {e}\n", file=sys.stderr)
                continue
            print(f"Lỗi: mô hình '{name}': {e}", file=sys.stderr)
            return 1
        reports[name] = report
        print_report(name, report)
        with open(REPORT_DIR / f"{name}_metrics.json", "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        logger.info(
            "Đánh giá xong mô hình %s: accuracy %.4f, precision %.4f, recall %.4f, F1 %.4f",
            name, report["accuracy"], report["precision"], report["recall"], report["f1_score"],
        )

    if not reports:
        print("Lỗi: chưa có mô hình nào để đánh giá. Hãy chạy scripts/train.py trước.",
              file=sys.stderr)
        return 1
    if args.model == "all":
        print_comparison(reports)
    best = max(reports, key=lambda n: reports[n]["f1_score"])
    logger.info(
        "Đánh giá tổng xong trong %.2fs: %d mô hình, tốt nhất theo F1 là %s (%.4f)",
        time.perf_counter() - t_start, len(reports), best, reports[best]["f1_score"],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
