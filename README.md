# Spam Email Classifier

Phân loại email spam / not spam bằng các thuật toán tự cài đặt (Naive Bayes, Logistic Regression, Linear SVM) trên đặc trưng TF-IDF. Chỉ dùng `numpy` và thư viện chuẩn của Python; không dùng sklearn, pandas, scipy, nltk.

## Cài đặt

Yêu cầu Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt  # chỉ có numpy
```

## Chuẩn bị dữ liệu

Dùng file `emails.csv` (khoảng 5.7k dòng) có header `text,spam`: cột `text` là nội dung email, cột `spam` là nhãn 0/1 (spam = 1). Đặt file vào `data/raw/emails.csv`.

Bộ đọc dữ liệu nhận cột theo tên (không phân biệt hoa thường): nhãn là `spam`/`label`/`class`, văn bản là `text`/`message`/`email`/`body`. Nhãn chấp nhận `1`/`0`/`spam`/`ham`/`not spam`.

## Cách chạy

Chạy tất cả lệnh từ thư mục gốc dự án.

**1. Tiền xử lý và chia train/test** (loại email rỗng và email trùng trước khi chia, stratify theo nhãn):

```bash
python -m scripts.prepare_data
# tùy chọn: --input data/raw/emails.csv --out data/processed --test-size 0.2 --seed 42
```

**2. Huấn luyện** (lưu `saved_models/tfidf.json` và `saved_models/{model}.npz`):

```bash
python -m scripts.train --model nb --alpha 1.0
python -m scripts.train --model lr --lr 10 --epochs 300
python -m scripts.train --model svm --C 1.0 --lr 1 --epochs 100
```

TF-IDF được chuẩn hóa L2 nên giá trị rất nhỏ: với `--lr` mặc định (0.1 cho LR, 0.01 cho SVM) hai mô hình này học quá chậm và có thể đoán toàn "not spam", vì vậy cần `--lr` lớn hơn như trên. `--max-features` (mặc định 5000) áp dụng cho TF-IDF. Ba mô hình dùng chung `tfidf.json`, nên phải train với cùng `--max-features`; train lại một mô hình với giá trị khác sẽ làm các mô hình còn lại không khớp và cần train lại.

**3. Đánh giá** (ghi `reports/{model}_metrics.json`):

```bash
python -m scripts.evaluate               # cả 3 mô hình, kèm bảng so sánh
python -m scripts.evaluate --model nb    # hoặc lr, svm
```

**4. Dự đoán email mới** (`--model` mặc định `lr`; chọn đúng một trong `--text` hoặc `--file`):

```bash
python -m scripts.predict --model lr --text "Congratulations! You won a free prize, click now"
python -m scripts.predict --model svm --file email.txt
```

**5. Test nhanh** (không cần dataset thật):

```bash
python -m tests.test_core
```

## Cấu trúc thư mục

```
spam-classifier/
├── data/{raw,processed}/       # emails.csv gốc; train.csv, test.csv (label,tokens)
├── src/
│   ├── utils/                  # data_loader.py, split.py
│   ├── preprocessing/          # cleaner.py, tokenizer.py
│   ├── features/tfidf.py       # TF-IDF tự viết
│   ├── models/                 # base.py, naive_bayes.py, logistic_regression.py, svm.py
│   └── evaluation/metrics.py   # confusion matrix, accuracy, precision, recall, F1
├── scripts/                    # prepare_data.py, train.py, evaluate.py, predict.py
├── saved_models/               # tfidf.json, nb.npz, lr.npz, svm.npz
├── tests/test_core.py
└── reports/                    # {model}_metrics.json
```

## Kết quả

| Mô hình                  | Accuracy | Precision | Recall | F1         |
|--------------------------|----------|-----------|--------|------------|
| Naive Bayes (nb)         | 0.9818   | 0.9922    | 0.9341 | 0.9623     |
| Logistic Regression (lr) | 0.9791   | 0.9771    | 0.9377 | 0.9570     |
| Linear SVM (svm)         | 0.9918   | 0.9889    | 0.9780 | **0.9834** |

> Kết quả của `python -m scripts.evaluate` trên tập test (1099 mẫu, 24.84% spam) với các lệnh train ở trên. Precision, Recall, F1 tính cho lớp spam (nhãn 1).

## Thuật toán tự cài đặt

- **Tiền xử lý:** `cleaner` bỏ HTML, URL, dấu câu và chuyển thường; `tokenizer` tách từ và bỏ stop words.
- **TF-IDF:** giữ tối đa `max_features` từ (mặc định 5000) xuất hiện ít nhất `min_df` = 2 email, mỗi dòng được chuẩn hóa L2.
- **Naive Bayes (nb):** Multinomial NB với làm trơn Laplace `alpha`; tính log prior và log likelihood, đổi sang xác suất spam bằng softmax ổn định số.
- **Logistic Regression (lr):** hàm sigmoid, loss cross-entropy, tối ưu bằng gradient descent (`--lr`, `--epochs`, hỗ trợ L2).
- **Linear SVM (svm):** hinge loss với hệ số `C`, tối ưu bằng mini-batch SGD; xác suất spam lấy từ `sigmoid(decision_function)` nên chỉ mang tính tham khảo, chưa được hiệu chuẩn.
- **Đánh giá:** confusion matrix `[[TN, FP], [FN, TP]]`, accuracy, precision, recall, F1 tự tính bằng numpy.