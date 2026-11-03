# Linear SVM (Máy vectơ hỗ trợ tuyến tính)

> Mã nguồn: `src/models/svm.py` | Mô hình đã lưu: `saved_models/svm.npz` | Đánh giá: `reports/svm_metrics.json`

## 1. Mục tiêu
Tìm một đường ranh giới chia email **spam (1)** và **không spam (0)** sao cho khoảng cách từ đường đó đến hai bên là rộng nhất (gọi là margin). Email nằm bên nào của đường thì được xếp vào loại đó. Muốn có xác suất thì đổi điểm bằng sigmoid rồi so với 0.5.

## 2. Input / Output

| | Kiểu | Shape | Ý nghĩa |
|---|---|---|---|
| Input `fit(X, y)` | `np.ndarray`, `np.ndarray` | `(n, d)`, `(n,)` | `X`: các email đã đổi thành số bằng TF-IDF, `y`: nhãn 0 hoặc 1 |
| Output `predict_proba(X)` | `np.ndarray` | `(n,)` | Khả năng email là spam (từ 0 đến 1), lấy từ sigmoid của điểm quyết định |
| Output `predict(X)` | `np.ndarray` (int) | `(n,)` | Nhãn 0 hoặc 1 |

Tham số mặc định: `C=1.0` (mức phạt khi email vi phạm margin), `lr=0.01` (bước học mỗi lần), `epochs=200` (số vòng học), `seed=42`.

## 3. Tiêu chí đánh giá (evaluation metric / criteria)
- **Accuracy**: tỉ lệ đoán đúng trên tất cả email
- **Precision**: trong số email bị đoán là spam, bao nhiêu cái đúng là spam
- **Recall**: trong số email spam thật, bắt được bao nhiêu cái
- **F1**: điểm gộp của precision và recall
- **Ma trận nhầm lẫn** `[[TN, FP], [FN, TP]]`: đếm số đoán đúng và đoán sai của từng loại
- Ngưỡng phân loại là 0.5, hàm lỗi khi huấn luyện là hinge loss cộng thêm phạt `||w||^2`

Kết quả trên tập test:

| Accuracy | Precision | Recall | F1 |
|---|---|---|---|
| 0.9918 | 0.9889 | 0.9780 | 0.9834 |

Ma trận nhầm lẫn: `[[823, 3], [6, 267]]`. Tức là 823 email thường đoán đúng, 3 email thường bị đoán nhầm thành spam, 6 email spam bị bỏ sót, 267 email spam bắt đúng.

## 4. Cách hoạt động (How it work)
1. Đổi nhãn 0/1 thành -1/+1 cho dễ tính. Bắt đầu với `w = 0`, `b = 0`.
2. Mỗi vòng học: xáo trộn email rồi chia thành nhóm nhỏ 64 email. Với mỗi email tính margin, tức là email đó nằm đúng phía và cách đường ranh giới bao xa.
3. Chỉ những email nằm sai phía hoặc quá gần đường (margin nhỏ hơn 1) mới bị tính lỗi. Email đã nằm đúng phía và đủ xa thì bỏ qua.
4. Dùng các email bị lỗi để chỉnh `w` và `b` một chút (bước chỉnh phụ thuộc `lr`), đồng thời giữ `w` không quá lớn để đường ranh giới không bị méo.
5. Khi đoán email mới, tính điểm `X @ w + b`. Điểm dương thì là spam, điểm âm thì là không spam. Muốn có xác suất thì đưa điểm qua sigmoid.

## 5. Dữ liệu sử dụng (Data used)
- Nguồn: `data/raw/emails.csv` (cột `text` và `spam`, khoảng 5.700 email).
- Trước khi học, dữ liệu được xử lý: bỏ email rỗng và email trùng, chia 80% để học và 20% để thi (giữ tỉ lệ spam như nhau), rồi đổi chữ thành số bằng TF-IDF (5000 từ).
- Mô hình học trên tập train và được chấm trên tập test. Học xong thì lưu vào `saved_models/svm.npz`. Cả 3 mô hình dùng chung `saved_models/tfidf.json` nên phải học với cùng số lượng từ (`--max-features`).