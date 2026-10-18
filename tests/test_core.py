"""Test nhanh metrics, tfidf, 3 mô hình."""

import os
import random
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

# Đặc tả không có tests/__init__.py; thêm gốc project vào sys.path để chạy được cả
# `python -m tests.test_core` lẫn `python tests/test_core.py`.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.evaluation.metrics import (  # noqa: E402
    accuracy,
    classification_report,
    confusion_matrix,
    f1_score,
    precision,
    recall,
)
from src.features.tfidf import TfidfVectorizer  # noqa: E402
from src.models.logistic_regression import LogisticRegression  # noqa: E402
from src.models.naive_bayes import MultinomialNB  # noqa: E402
from src.models.svm import LinearSVM  # noqa: E402
from src.preprocessing.cleaner import clean_text  # noqa: E402
from src.preprocessing.tokenizer import STOPWORDS, tokenize  # noqa: E402
from src.utils.split import train_test_split  # noqa: E402


def approx(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(a - b) < tol


def raises(exc: type, fn, *args, **kwargs) -> bool:
    try:
        fn(*args, **kwargs)
    except exc:
        return True
    return False


# --------------------------------------------------------------------------- metrics
def test_metrics():
    # Tính tay: TN=3, FP=1, FN=2, TP=4
    y_true = [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    y_pred = [0, 0, 0, 1, 0, 0, 1, 1, 1, 1]
    assert confusion_matrix(y_true, y_pred).tolist() == [[3, 1], [2, 4]]
    assert approx(accuracy(y_true, y_pred), 7 / 10)
    assert approx(precision(y_true, y_pred), 4 / 5)
    assert approx(recall(y_true, y_pred), 4 / 6)
    assert approx(f1_score(y_true, y_pred), 8 / 11)  # 2*0.8*(2/3) / (0.8 + 2/3)

    # list và ndarray cho cùng kết quả
    assert confusion_matrix(np.array(y_true), np.array(y_pred)).tolist() == [[3, 1], [2, 4]]

    report = classification_report(y_true, y_pred)
    for key in ("accuracy", "precision", "recall", "f1_score", "confusion_matrix"):
        assert key in report, f"thiếu khóa {key} trong classification_report"
    assert isinstance(report["confusion_matrix"], list)
    assert report["confusion_matrix"] == [[3, 1], [2, 4]]
    assert approx(report["f1_score"], 8 / 11)

    # Chia cho 0 -> 0.0, không báo lỗi
    assert precision([1, 0], [0, 0]) == 0.0  # không dự đoán spam nào
    assert recall([0, 0], [1, 0]) == 0.0  # không có spam thật
    assert f1_score([0, 0], [0, 0]) == 0.0  # precision = recall = 0
    assert f1_score([1, 1, 0], [1, 1, 0]) == 1.0  # hoàn hảo


# ----------------------------------------------------------------------------- split
def test_split():
    texts = [f"mail{i}" for i in range(100)]
    labels = [1] * 20 + [0] * 80

    a = train_test_split(texts, labels, test_size=0.2, seed=42)
    b = train_test_split(texts, labels, test_size=0.2, seed=42)
    assert a == b, "cùng seed phải cho cùng kết quả"
    assert train_test_split(texts, labels, seed=1) != train_test_split(texts, labels, seed=2)

    X_train, X_test, y_train, y_test = a
    assert all(isinstance(v, list) for v in a)
    assert (len(X_train), len(X_test), len(y_train), len(y_test)) == (80, 20, 80, 20)
    assert set(X_train).isdisjoint(X_test) and len(set(X_train) | set(X_test)) == 100

    # Text vẫn đi cùng đúng nhãn
    lookup = dict(zip(texts, labels))
    assert all(lookup[x] == y for x, y in zip(X_train, y_train))
    assert all(lookup[x] == y for x, y in zip(X_test, y_test))

    # Giữ tỉ lệ lớp (20% spam) ở cả hai tập, với nhiều seed
    for seed in range(5):
        _, _, ytr, yte = train_test_split(texts, labels, seed=seed)
        assert sum(ytr) == 16 and sum(yte) == 4, f"mất tỉ lệ lớp ở seed={seed}"

    for bad in (0, 1, -0.5, 1.5):
        assert raises(ValueError, train_test_split, texts, labels, test_size=bad)


# ------------------------------------------------------------------ cleaner/tokenizer
def test_cleaner_tokenizer():
    raw = "<p>FREE <b>Prize</b>!!! Visit http://spam.example.com/win?id=1 now, please.</p>"
    cleaned = clean_text(raw)
    assert isinstance(cleaned, str)
    assert "<" not in cleaned and ">" not in cleaned, "chưa bỏ HTML"
    assert "http" not in cleaned and "example" not in cleaned, "chưa bỏ URL"
    assert not any(c in cleaned for c in "!,.?/:"), "chưa bỏ dấu câu"
    assert cleaned == cleaned.lower(), "chưa lowercase"
    assert "free" in cleaned and "prize" in cleaned

    # Stop words
    assert "the" in STOPWORDS
    tokens = tokenize("the free prize is waiting for the winner")
    assert "free" in tokens and "prize" in tokens
    assert not any(t in STOPWORDS for t in tokens), "còn stop words trong kết quả"
    assert "the" in tokenize("the free prize", remove_stopwords=False)

    # Chuỗi cleaner + tokenizer
    tokens = tokenize(clean_text(raw))
    assert "free" in tokens and "prize" in tokens
    assert all(t == t.lower() for t in tokens)
    assert not any("<" in t or "http" in t or "!" in t for t in tokens)


# ------------------------------------------------------------------------------ tfidf
def test_tfidf():
    docs = [
        ["free", "prize", "word1"],
        ["free", "cash", "word2"],
        ["meeting", "report", "word1"],
        ["meeting", "word2", "report"],
        ["free", "win", "prize"],  # "win" chỉ xuất hiện 1 lần (< min_df)
        ["report", "meeting", "cash"],
    ]
    vec = TfidfVectorizer()
    X = vec.fit_transform(docs)
    assert isinstance(X, np.ndarray) and X.ndim == 2 and X.shape[0] == len(docs)
    assert np.allclose(np.linalg.norm(X, axis=1), 1.0), "mỗi hàng phải L2-chuẩn hóa"
    assert np.allclose(vec.transform(docs), X), "transform sau fit phải bằng fit_transform"

    # max_features giới hạn số cột
    X3 = TfidfVectorizer(max_features=3).fit_transform(docs)
    assert 0 < X3.shape[1] <= 3

    # Doc mới có cùng số cột với lúc fit
    assert vec.transform([["free", "cash"]]).shape == (1, X.shape[1])

    # save/load cho transform giống hệt
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "tfidf.json")
        vec.save(path)
        loaded = TfidfVectorizer.load(path)
    assert np.allclose(loaded.transform(docs), X, rtol=0, atol=1e-9)
    new_docs = [["free", "prize", "unknownword"], ["meeting"]]
    assert np.allclose(loaded.transform(new_docs), vec.transform(new_docs), rtol=0, atol=1e-9)


# ----------------------------------------------------------------------------- models
SPAM_WORDS = ["free", "win", "prize", "cash", "offer", "click"]
NEUTRAL_WORDS = [f"word{i}" for i in range(40)]


def make_dataset(n: int = 200, seed: int = 0) -> tuple[list[list[str]], list[int]]:
    """n email tổng hợp; spam luôn chứa 3 từ khóa spam, ham thì không."""
    rng = random.Random(seed)
    docs, labels = [], []
    for i in range(n):
        label = i % 2
        if label:
            toks = rng.choices(SPAM_WORDS, k=3) + rng.choices(NEUTRAL_WORDS, k=5)
        else:
            toks = rng.choices(NEUTRAL_WORDS, k=8)
        rng.shuffle(toks)
        docs.append(toks)
        labels.append(label)
    return docs, labels


def test_models():
    docs, labels = make_dataset(200)
    d_train, d_test, y_train, y_test = train_test_split(docs, labels, test_size=0.25, seed=0)
    y_train, y_test = np.array(y_train), np.array(y_test)

    vec = TfidfVectorizer()
    X_train = vec.fit_transform(d_train)
    X_test = vec.transform(d_test)
    x_spam = vec.transform([["free", "win", "cash", "word1", "word2"]])
    x_ham = vec.transform([["word1", "word2", "word3", "word4", "word5"]])

    models = {
        "nb": (MultinomialNB, MultinomialNB()),
        "lr": (LogisticRegression, LogisticRegression()),
        "svm": (LinearSVM, LinearSVM()),
    }
    for name, (cls, model) in models.items():
        assert model.fit(X_train, y_train) is model, f"{name}: fit phải trả về self"

        proba = model.predict_proba(X_test)
        assert proba.shape == (len(y_test),), f"{name}: predict_proba phải có shape (n,)"
        assert np.all((proba >= 0) & (proba <= 1)), f"{name}: xác suất ngoài [0, 1]"

        pred = model.predict(X_test)
        assert pred.shape == y_test.shape and np.issubdtype(pred.dtype, np.integer)
        assert set(np.unique(pred)) <= {0, 1}

        acc = float(np.mean(pred == y_test))
        assert acc > 0.9, f"{name}: accuracy {acc:.3f} <= 0.9"
        assert model.predict_proba(x_spam)[0] > model.predict_proba(x_ham)[0], (
            f"{name}: email có từ khóa spam phải có xác suất spam cao hơn"
        )

        # save/load cho predict giống hệt
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, f"{name}.npz")
            model.save(path)
            loaded = cls.load(path)
        assert np.allclose(loaded.predict_proba(X_test), proba, rtol=0, atol=1e-9), (
            f"{name}: predict_proba sau load khác trước khi save"
        )
        assert np.array_equal(loaded.predict(X_test), pred), f"{name}: predict sau load khác"

    # Riêng từng mô hình
    lr = models["lr"][1]
    assert len(lr.loss_history) > 0 and lr.loss_history[-1] < lr.loss_history[0], (
        "loss của Logistic Regression phải giảm"
    )
    svm = models["svm"][1]
    expected = 1.0 / (1.0 + np.exp(-svm.decision_function(X_test)))
    assert np.allclose(svm.predict_proba(X_test), expected), (
        "SVM: predict_proba phải bằng sigmoid(decision_function)"
    )


# ------------------------------------------------------------------------------ main
TESTS = [test_metrics, test_split, test_cleaner_tokenizer, test_tfidf, test_models]


def main() -> int:
    failed = []
    for test in TESTS:
        try:
            test()
        except Exception:  # AssertionError hoặc lỗi bất ngờ (import, shape, ...)
            failed.append(test.__name__)
            print(f"FAIL {test.__name__}")
            traceback.print_exc()
        else:
            print(f"ok   {test.__name__}")
    if failed:
        print(f"\nFAILED ({len(failed)}/{len(TESTS)}): {', '.join(failed)}")
        return 1
    print("\nOK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
