# Linear SVM (Máy vectơ hỗ trợ tuyến tính)

> Mã nguồn: `src/models/svm.py` | Mô hình đã lưu: `saved_models/svm.npz` | Đánh giá: `reports/svm_metrics.json`

## 1. Mục tiêu
Tìm siêu phẳng phân tách hai lớp **spam (1)** và **không spam (0)** với margin lớn nhất trên đặc trưng vector TF-IDF. Dự đoán nhãn bằng hàm sigmoid của giá trị quyết định so sánh với ngưỡng (mặc định 0.5).

## 2. Input / Output

| | Kiểu | Shape | Ý nghĩa |
|---|---|---|---|
| Input `fit(X, y)` | `np.ndarray`, `np.ndarray` | `(n, d)`, `(n,)` | `X`: ma trận vector TF-IDF của `n` email, `d` đặc trưng; `y`: nhãn 0/1 |
| Output `predict_proba(X)` | `np.ndarray` | `(n,)` | Xác suất email là spam (lớp 1), qua sigmoid của giá trị quyết định |
| Output `predict(X)` | `np.ndarray` (int) | `(n,)` | Nhãn 0/1, gán 1 nếu xác suất >= ngưỡng (mặc định 0.5) |

Tham số mặc định: `C=1.0` (mức phạt vi phạm margin), `lr=0.01` (tốc độ học), `epochs=200`, `seed=42` (trộn dữ liệu và khởi tạo).

## 3. Tiêu chí đánh giá (evaluation metric / criteria)
- **Accuracy**: (TN + TP) / tổng số mẫu
- **Precision** (lớp spam): TP / (TP + FP)
- **Recall** (lớp spam): TP / (TP + FN)
- **F1**: trung bình điều hòa của precision và recall
- **Ma trận nhầm lẫn** 2x2: `[[TN, FP], [FN, TP]]` (spam = lớp 1)
- Ngưỡng phân loại mặc định: 0.5; hàm mất mát trong quá trình train: hinge loss + phạt `||w||^2`

Kết quả trên tập test (`reports/svm_metrics.json`):

| Accuracy | Precision | Recall | F1 |
|---|---|---|---|
| 0.9918 | 0.9889 | 0.9780 | 0.9834 |

Ma trận nhầm lẫn: `[[823, 3], [6, 267]]` → 823 email không spam dự đoán đúng, 3 nhầm thành spam, 6 email spam bị bỏ sót, 267 email spam phát hiện đúng.

## 4. Cách hoạt động (How it work)
1. Chuyển nhãn 0/1 sang `-1/+1` (`y_svm`); khởi tạo `w = 0`, `b = 0`; hệ số quy chuẩn `lam = 1 / (C * n_samples)`.
2. Mỗi epoch: trộn thứ tự mẫu, chia mini-batch (64 mẫu). Với mỗi batch tính margin `m = y * (X @ w + b)`.
3. Chỉ cập nhật trọng số trên các mẫu vi phạm margin (`m < 1`): gradient `grad_w = lam * w - sum(y_v * X_v) / batch_size`, `grad_b = -sum(y_v) / batch_size`; các mẫu thỏa margin không làm-gradient phần lỗi.
4. Cập nhật `w -= lr * grad_w`, `b -= lr * grad_b`.
5. Dự đoán: `decision_function` trả về `X @ w + b`; `predict_proba` gán qua sigmoid để có xác suất spam; `predict` chuyển thành nhãn 0/1 theo ngưỡng 0.5.

## 5. Dữ liệu sử dụng (Data used)
- Nguồn: `data/raw/emails.csv` (cột `text`, `spam`, khoảng 5.700 email).
- Tiền xử lý qua `scripts/prepare_data`: loại email rỗng và trùng lặp, chia train/test 80/20 stratify theo nhãn, vector hóa TF-IDF (`--max-features` mặc định 5000, chuẩn hóa L2), lưu `data/processed/train.csv` và `data/processed/test.csv`.
- Mô hình SVM dùng vector TF-IDF từ `data/processed/train.csv` khi `fit`, đánh giá trên `data/processed/test.csv`. Mô hình lưu sang `saved_models/svm.npz` (trọng số, bias, siêu tham số). Ba mô hình chia sẻ cùng `saved_models/tfidf.json`, nên phải train với cùng `--max-features`.
