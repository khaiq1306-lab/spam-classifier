# DESIGN.md — Spam Email Classifier (Bản đặc tả thiết kế)

## 1. Mục tiêu & ràng buộc
Phân loại email thành hai nhãn: **spam (1)** / **not spam (0)**.

- Ngôn ngữ: Python 3.10+.
- Thư viện bên ngoài: chỉ `numpy` + thư viện chuẩn (`csv`, `re`, `json`, `os`, `pickle`, v.v.). 
- Mô hình tự viết từ cơ bản: Naive Bayes, Logistic Regression, Linear SVM, TF-IDF.

## 2. Cấu trúc thư mục
```
spam-classifier/
├── DESIGN.md             # file đặc tả này
├── PROJECT_STRUCTURE.md  # bản mô tả cấu trúc cũ
├── README.md             # cài đặt, cách chạy, kết quả
├── requirements.txt      # chỉ numpy
│
├── data/
│   ├── raw/              # CSV gốc: label,text
│   └── processed/        # train.npz + train.csv, test.npz + test.csv (numpy + csv dễ xem)
│
├── src/
│   ├── __init__.py
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── data_loader.py      # đọc CSV, chuẩn hóa nhãn về 0/1
│   │   └── split.py            # chia train/test (shuffle, seed, stratify)
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   ├── cleaner.py          # bỏ HTML, URL, dấu câu, lowercase
│   │   └── tokenizer.py        # tách từ + STOPWORDS + bỏ stop words
│   ├── features/
│   │   ├── __init__.py
│   │   └── tfidf.py            # TF-IDF tự viết (fit/transform/save/load)
│   ├── models/
│   │   ├── __init__.py
│   │   ├── base.py             # lớp cha BaseClassifier
│   │   ├── naive_bayes.py      # Multinomial Naive Bayes
│   │   ├── logistic_regression.py  # gradient descent
│   │   └── svm.py              # linear SVM (hinge loss, SGD)
│   └── evaluation/
│       ├── __init__.py
│       └── metrics.py          # confusion matrix, accuracy, precision, recall, F1
│
├── scripts/
│   ├── prepare_data.py         # raw -> processed
│   ├── train.py                # train mô hình, lưu vào saved_models/
│   ├── evaluate.py             # đánh giá trên tập test, so sánh mô hình
│   └── predict.py              # phân loại email mới
│
├── saved_models/               # tfidf.json, nb.npz, lr.npz, svm.npz
├── tests/
│   └── test_core.py            # test nhanh metrics, tfidf, 3 mô hình
└── reports/                    # {model}_metrics.json, bảng so sánh
```

## 3. Chi tiết thiết kế từng module

### 3.1 `utils/data_loader.py`
**Nhiệm vụ:** đệm dữ liệu thô và chuẩn hóa nhãn.

Hàm chính:
- `load_csv(path: str) -> list[dict]`: đọc file CSV có cột `label, text`, trả về danh sách bản ghi.
- `normalize_label(label) -> int`: chuyển nhãn thô (`spam`/`ham`/`1`/`0`, v.v.) về `1` (spam) hoặc `0` (not spam). Ném `ValueError` nếu nhãn không nhận dạng được.

### 3.2 `utils/split.py`
**Nhiệm vụ:** chia dữ liệu thành train / test.

Hàm chính:
- `train_test_split(records, test_size=0.2, seed=42, stratify=True) -> tuple[list, list]`: trộn dữ liệu, chia theo tỉ lệ, giữ tỷ lệ nhãn nếu `stratify=True`.

### 3.3 `preprocessing/cleaner.py`
**Nhiệm vụ:** làm sạch văn bản thô trước khi tách từ.

Hàm chính:
- `clean_text(text: str) -> str`: loại bỏ thẻ HTML, URL, dấu cách thừa, chuyển về chữ thường, giữ lại chữ cái và số.

### 3.4 `preprocessing/tokenizer.py`
**Nhiệm vụ:** tách câu thành danh sách từ và loại bỏ stop words.

Biến:
- `STOPWORDS: set[str]`: danh sách stop words tiếng Anh phổ biến.

Hàm chính:
- `tokenize(text: str) -> list[str]`: tách từ, loại bỏ stop words và token quá ngắn.

### 3.5 `features/tfidf.py`
**Nhiệm vụ:** biến đổi văn bản thành vector TF-IDF, tự viết không phụ thuộc thư viện ngoài `numpy`.

Lớp chính:
- `TfidfVectorizer`:
  - `fit(corpus: list[list[str]])`: học bảng từ vựng và IDF từ tập huấn luyện.
  - `transform(docs: list[list[str]]) -> np.ndarray`: ma trận TF-IDF dạng dense.
  - `save(path: str)` / `load(path: str)`: lưu/tải bảng từ vựng + IDF ra file JSON.

### 3.6 `models/base.py`
**Nhiệm vụ:** định nghĩa giao diện chung cho mọi mô hình.

Lớp chính:
- `BaseClassifier`:
  - `fit(X, y)`: huấn luyện.
  - `predict(X) -> np.ndarray`: dự đoán nhãn (0/1).
  - `predict_proba(X) -> np.ndarray`: dự đoán xác suất (nếu hỗ trợ).
  - `save(path)` / `load(path)`: lưu/tải tham số mô hình.

### 3.7 `models/naive_bayes.py`
**Nhiệm vụ:** Multinomial Naive Bayes cho văn bản.

- Lưu số lần xuất hiện từ theo từng lớp và log prior của từng lớp.
- Dự đoán bằng argmax của log-posterior.
- Sử dụng Laplace smoothing để tránh xác suất 0.

### 3.8 `models/logistic_regression.py`
**Nhiệm vụ:** Logistic Regression nhị phân bằng gradient descent.

- Tham số: trọng số `w`, bias `b`, learning rate, số epoch.
- Hàm mất mát: binary cross-entropy.
- Dự đoán xác suất qua hàm sigmoid, nhãn theo ngưỡng 0.5.

### 3.9 `models/svm.py`
**Nhiệm vụ:** Linear SVM nhị phân bằng hinge loss + SGD.

- Tham số: trọng số `w`, bias `b`, learning rate, hệ số chuẩn hóa C, số epoch.
- Hàm mất mát: hinge loss + L2 regularization.
- Dự đoán nhãn qua dấu của `w·x + b`.

### 3.10 `evaluation/metrics.py`
**Nhiệm vụ:** tính toán các chỉ số đánh giá phân loại nhị phân.

Hàm chính:
- `confusion_matrix(y_true, y_pred) -> dict`: TN, FP, FN, TP.
- `accuracy(y_true, y_pred) -> float`
- `precision(y_true, y_pred) -> float`
- `recall(y_true, y_pred) -> float`
- `f1_score(y_true, y_pred) -> float`
- `classification_report(y_true, y_pred) -> str`: bảng văn bản tóm tắt.

## 4. Luồng chạy (pipeline)

1. `scripts/prepare_data.py`: đọc `data/raw/*.csv` → làm sạch → tách từ → chuyển thành mảng numpy → lưu `data/processed/train.npz` + `train.csv` và `data/processed/test.npz` + `test.csv`.
2. `scripts/train.py`: đọc tập train → fit TF-IDF → huấn luyện 3 mô hình (NB, LR, SVM) → lưu `saved_models/tfidf.json` và `saved_models/{nb,lr,svm}.npz`.
3. `scripts/evaluate.py`: tải mô hình + TF-IDF → đánh giá trên tập test → ghi `reports/{model}_metrics.json` và bảng so sánh.
4. `scripts/predict.py`: nhập email mới → tiền xử lý tương tự → dùng TF-IDF đã lưu + mô hình đã chọn → in nhãn dự đoán.

## 5. Định dạng lưu trữ

- `saved_models/tfidf.json`: `{vocabulary: {word: index}, idf: [float]}`.
- `saved_models/nb.npz`: `{class_log_prior: [...], feature_log_prob: [...]}`.
- `saved_models/lr.npz` / `saved_models/svm.npz`: `{weights: [...], bias: float}`.
- `reports/{model}_metrics.json`: `{accuracy, precision, recall, f1, confusion_matrix}`.

## 6. Ràng buộc testing
- `tests/test_core.py` kiểm tra nhanh: chính xác của `metrics.py`, tính đúng TF-IDF trên corpus nhỏ, và mỗi mô hình có thể fit/dự đoán trên dữ liệu tổng quát.
- Mọi hàm công khai phải có docstring và type hint.

## 7. Nhiệm vụ phân công
- **Tôi (model side):** `src/features/`, `src/models/`, `src/evaluation/`, `scripts/train.py`, `scripts/evaluate.py`, `scripts/predict.py`, `reports/`, `saved_models/`, `tests/test_core.py`.
- **Đồng nghiệp (data pipeline):** `src/utils/data_loader.py`, `src/utils/split.py`, `scripts/prepare_data.py`.
