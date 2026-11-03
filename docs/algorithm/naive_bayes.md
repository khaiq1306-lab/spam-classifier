# Multinomial Naive Bayes (Naive Bayes đa thức)

> Mã nguồn: `src/models/naive_bayes.py` | Mô hình đã lưu: `saved_models/nb.npz` | Đánh giá: `reports/nb_metrics.json`

## 1. Mục tiêu
Đoán một email là **spam (1)** hay **không spam (0)** bằng cách xem các từ trong email hay xuất hiện ở thư spam hay thư thường hơn. Mô hình "ngây thơ" (naive) vì coi các từ không liên quan gì đến nhau. Có thêm bước cộng 1 (làm trơn Laplace) để một từ chưa từng gặp không làm kết quả bị hỏng.

## 2. Input / Output

| | Kiểu | Shape | Ý nghĩa |
|---|---|---|---|
| Input `fit(X, y)` | `np.ndarray`, `np.ndarray` | `(n, d)`, `(n,)` | `X`: các email đã đổi thành số bằng TF-IDF (không có số âm), `y`: nhãn 0 hoặc 1 |
| Output `predict_proba(X)` | `np.ndarray` | `(n,)` | Khả năng email là spam (từ 0 đến 1) |
| Output `predict(X)` | `np.ndarray` (int) | `(n,)` | Nhãn 0 hoặc 1 |

Tham số mặc định: `alpha=1.0` (số cộng thêm khi làm trơn Laplace).

## 3. Tiêu chí đánh giá (evaluation metric / criteria)
- **Accuracy**: tỉ lệ đoán đúng trên tất cả email
- **Precision**: trong số email bị đoán là spam, bao nhiêu cái đúng là spam
- **Recall**: trong số email spam thật, bắt được bao nhiêu cái
- **F1**: điểm gộp của precision và recall
- **Ma trận nhầm lẫn** `[[TN, FP], [FN, TP]]`: đếm số đoán đúng và đoán sai của từng loại
- Ngưỡng phân loại là 0.5

Kết quả trên tập test:

| Accuracy | Precision | Recall | F1 |
|---|---|---|---|
| 0.9818 | 0.9922 | 0.9341 | 0.9623 |

Ma trận nhầm lẫn: `[[824, 2], [18, 255]]`. Tức là 824 email thường đoán đúng, 2 email thường bị đoán nhầm thành spam, 18 email spam bị bỏ sót, 255 email spam bắt đúng.

## 4. Cách hoạt động (How it work)
1. Đếm xem trong dữ liệu học có bao nhiêu phần là spam, bao nhiêu phần là thư thường (xác suất ban đầu của mỗi loại).
2. Với mỗi loại, tính từ nào hay xuất hiện trong loại đó. Mỗi từ được cộng thêm `alpha` để không có từ nào có xác suất bằng 0. Kết quả lưu dưới dạng log cho đỡ số quá nhỏ.
3. Khi đoán email mới, cộng điểm của các từ trong email với xác suất ban đầu của mỗi loại, loại nào điểm cao hơn thì khả năng cao hơn. Sau đó đổi điểm thành xác suất spam.
4. Nếu xác suất spam từ 0.5 trở lên thì nhãn là 1 (spam), còn lại là 0.

## 5. Dữ liệu sử dụng (Data used)
- Nguồn: `data/raw/emails.csv` (cột `text` và `spam`, khoảng 5.700 email).
- Trước khi học, dữ liệu được xử lý: bỏ email rỗng và email trùng, chia 80% để học và 20% để thi (giữ tỉ lệ spam như nhau), rồi đổi chữ thành số bằng TF-IDF (5000 từ).
- Mô hình học trên tập train (TF-IDF không có số âm nên dùng được) và được chấm trên tập test. Học xong thì lưu vào `saved_models/nb.npz`.