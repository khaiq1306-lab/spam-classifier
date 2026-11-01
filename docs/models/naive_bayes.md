# Multinomial Naive Bayes (Naive Bayes đa thức)

> Mã nguồn: `src/models/naive_bayes.py` | Mô hình đã lưu: `saved_models/nb.npz` | Đánh giá: `reports/nb_metrics.json`

## 1. Mục tiêu
Phân loại email thành **spam (1)** và **không spam (0)** dựa trên định lý Bayes, với giả định các đặc trưng (từ) độc lập nhau khi biết lớp. Dùng làm trơn Laplace để xử lý từ chưa từng xuất hiện trong một lớp.

## 2. Input / Output

| | Kiểu | Shape | Ý nghĩa |
|---|---|---|---|
| Input `fit(X, y)` | `np.ndarray`, `np.ndarray` | `(n, d)`, `(n,)` | `X`: ma trận vector TF-IDF (phi âm) của `n` email, `d` đặc trưng; `y`: nhãn 0/1 |
| Output `predict_proba(X)` | `np.ndarray` | `(n,)` | Xác suất email là spam (lớp 1) |
| Output `predict(X)` | `np.ndarray` (int) | `(n,)` | Nhãn 0/1, gán 1 nếu xác suất >= ngưỡng (mặc định 0.5) |

Tham số mặc định: `alpha=1.0` (hệ số làm trơn Laplace).

## 3. Tiêu chí đánh giá (evaluation metric / criteria)
- **Accuracy**: (TN + TP) / tổng số mẫu
- **Precision** (lớp spam): TP / (TP + FP)
- **Recall** (lớp spam): TP / (TP + FN)
- **F1**: trung bình điều hòa của precision và recall
- **Ma trận nhầm lẫn** 2x2: `[[TN, FP], [FN, TP]]` (spam = lớp 1)
- Ngưỡng phân loại mặc định: 0.5

Kết quả trên tập test (`reports/nb_metrics.json`):

| Accuracy | Precision | Recall | F1 |
|---|---|---|---|
| 0.9818 | 0.9922 | 0.9341 | 0.9623 |

Ma trận nhầm lẫn: `[[824, 2], [18, 255]]` → 824 email không spam dự đoán đúng, 2 nhầm thành spam, 18 email spam bị bỏ sót, 255 email spam phát hiện đúng.

## 4. Cách hoạt động (How it work)
1. Tính `class_log_prior_ = log(P(lớp))` cho mỗi lớp từ tần suất nhãn trong `y`.
2. Với mỗi lớp, tính `feature_log_prob_ = log(P(từ | lớp))` bằng làm trơn Laplace: `(count(từ trong lớp) + alpha) / (tổng count trong lớp + alpha * số từ)`, lưu dưới dạng log likelihood.
3. Dự đoán: tính log posterior `score = X @ feature_log_prob_.T + class_log_prior_`, chuẩn hóa số ổn định (trừ max trước khi exp), lấy xác suất lớp 1 qua `exp`.
4. `predict` chuyển xác suất thành nhãn 0/1 theo ngưỡng 0.5.

## 5. Dữ liệu sử dụng (Data used)
- Nguồn: `data/raw/emails.csv` (cột `text`, `spam`, khoảng 5.700 email).
- Tiền xử lý qua `scripts/prepare_data`: loại email rỗng và trùng lặp, chia train/test 80/20 stratify theo nhãn, vector hóa TF-IDF (`--max-features` mặc định 5000, chuẩn hóa L2), lưu `data/processed/train.csv` và `data/processed/test.csv`.
- Mô hình NB dùng vector TF-IDF từ `data/processed/train.csv` khi `fit` (yêu cầu giá trị phi âm, thỏa mãn do TF-IDF), đánh giá trên `data/processed/test.csv`. Mô hình lưu sang `saved_models/nb.npz` (alpha, classes, log prior, log likelihood).
