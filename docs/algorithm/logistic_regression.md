# Logistic Regression (Hồi quy logistic nhị phân)

> Mã nguồn: `src/models/logistic_regression.py` | Mô hình đã lưu: `saved_models/lr.npz` | Đánh giá: `reports/lr_metrics.json`

## 1. Mục tiêu
Phân loại email thành hai lớp: **spam (1)** và **không spam (0)**, bằng cách ước lượng xác suất email là spam từ các đặc trưng vector TF-IDF. Nhãn cuối cùng được gán bằng cách so sánh xác suất với ngưỡng (mặc định 0.5).

## 2. Input / Output

| | Kiểu | Shape | Ý nghĩa |
|---|---|---|---|
| Input `fit(X, y)` | `np.ndarray`, `np.ndarray` | `(n, d)`, `(n,)` | `X`: ma trận vector TF-IDF của `n` email, `d` đặc trưng; `y`: nhãn 0/1 |
| Output `predict_proba(X)` | `np.ndarray` | `(n,)` | Xác suất email là spam (lớp 1) |
| Output `predict(X)` | `np.ndarray` (int) | `(n,)` | Nhãn 0/1, gán 1 nếu xác suất >= ngưỡng (mặc định 0.5) |

Tham số mặc định: `lr=0.1` (tốc độ học), `epochs=200`, `l2=0.0` (hệ số quy chuẩn L2), `seed=42`.

## 3. Tiêu chí đánh giá (evaluation metric / criteria)
- **Accuracy**: (TN + TP) / tổng số mẫu
- **Precision** (lớp spam): TP / (TP + FP)
- **Recall** (lớp spam): TP / (TP + FN)
- **F1**: trung bình điều hòa của precision và recall
- **Ma trận nhầm lẫn** 2x2: `[[TN, FP], [FN, TP]]` (spam = lớp 1)
- Ngưỡng phân loại mặc định: 0.5; hàm mất mát trong quá trình train: binary cross-entropy (+ L2 nếu có)

Kết quả trên tập test (`reports/lr_metrics.json`):

| Accuracy | Precision | Recall | F1 |
|---|---|---|---|
| 0.9791 | 0.9771 | 0.9377 | 0.9570 |

Ma trận nhầm lẫn: `[[820, 6], [17, 256]]` → 820 email không spam dự đoán đúng, 6 nhầm thành spam, 17 email spam bị bỏ sót, 256 email spam phát hiện đúng.

## 4. Cách hoạt động (How it work)
1. Khởi tạo trọng số `w` ngẫu nhiên nhỏ (theo `seed`), bias `b = 0`, danh sách `loss_history`.
2. Mỗi epoch: tính `z = X @ w + b`, gán qua hàm sigmoid `σ(z) = 1 / (1 + exp(-z))` (clip `z` vào [-500, 500] để tránh tràn số) → xác suất dự đoán.
3. Tính gradient của binary cross-entropy: `dw = (X.T @ (y_pred - y)) / n`, `db = mean(y_pred - y)`, cộng thêm phần quy chuẩn L2 `l2 * w` vào `dw`.
4. Cập nhật `w -= lr * dw`, `b -= lr * db`; ghi loss mỗi epoch vào `loss_history`.
5. Dự đoán: `predict_proba` trả về `σ(X @ w + b)`; `predict` chuyển xác suất thành nhãn 0/1 theo ngưỡng.

## 5. Dữ liệu sử dụng (Data used)
- Nguồn: `data/raw/emails.csv` (cột `text`, `spam`, khoảng 5.700 email).
- Tiền xử lý qua `scripts/prepare_data`: loại email rỗng và trùng lặp, chia train/test 80/20 stratify theo nhãn, vector hóa TF-IDF (`--max-features` mặc định 5000, chuẩn hóa L2), lưu `data/processed/train.csv` và `data/processed/test.csv`.
- Mô hình LR dùng vector TF-IDF từ `data/processed/train.csv` khi `fit`, và đánh giá trên `data/processed/test.csv`. Mô hình lưu sang `saved_models/lr.npz` (trọng số, bias, siêu tham số).
