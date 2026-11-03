# Logistic Regression (Hồi quy logistic nhị phân)

> Mã nguồn: `src/models/logistic_regression.py` | Mô hình đã lưu: `saved_models/lr.npz` | Đánh giá: `reports/lr_metrics.json`

## 1. Mục tiêu
Đoán một email là **spam (1)** hay **không spam (0)**. Mô hình tính ra một con số từ 0 đến 1 cho biết email "có khả năng là spam bao nhiêu". Nếu con số từ 0.5 trở lên thì xếp vào spam.

## 2. Input / Output

| | Kiểu | Shape | Ý nghĩa |
|---|---|---|---|
| Input `fit(X, y)` | `np.ndarray`, `np.ndarray` | `(n, d)`, `(n,)` | `X`: các email đã đổi thành số bằng TF-IDF, `y`: nhãn 0 hoặc 1 |
| Output `predict_proba(X)` | `np.ndarray` | `(n,)` | Khả năng email là spam (từ 0 đến 1) |
| Output `predict(X)` | `np.ndarray` (int) | `(n,)` | Nhãn 0 hoặc 1 |

Tham số mặc định: `lr=0.1` (bước học mỗi lần), `epochs=200` (số vòng học), `l2=0.0` (phạt trọng số lớn, mặc định tắt), `seed=42`.

## 3. Tiêu chí đánh giá (evaluation metric / criteria)
- **Accuracy**: tỉ lệ đoán đúng trên tất cả email
- **Precision**: trong số email bị đoán là spam, bao nhiêu cái đúng là spam
- **Recall**: trong số email spam thật, bắt được bao nhiêu cái
- **F1**: điểm gộp của precision và recall
- **Ma trận nhầm lẫn** `[[TN, FP], [FN, TP]]`: đếm số đoán đúng và đoán sai của từng loại
- Ngưỡng phân loại là 0.5, hàm lỗi khi huấn luyện là binary cross-entropy

Kết quả trên tập test:

| Accuracy | Precision | Recall | F1 |
|---|---|---|---|
| 0.9791 | 0.9771 | 0.9377 | 0.9570 |

Ma trận nhầm lẫn: `[[820, 6], [17, 256]]`. Tức là 820 email thường đoán đúng, 6 email thường bị đoán nhầm thành spam, 17 email spam bị bỏ sót, 256 email spam bắt đúng.

## 4. Cách hoạt động (How it work)
1. Bắt đầu với mỗi từ có một trọng số `w` rất nhỏ và bias `b = 0`.
2. Với mỗi email, cộng trọng số của các từ lại thành điểm `z`, rồi đưa qua hàm sigmoid để đổi điểm thành số từ 0 đến 1.
3. So số vừa đoán với nhãn thật để xem sai bao nhiêu, từ đó tính xem nên chỉnh `w` và `b` theo hướng nào (gradient).
4. Chỉnh `w` và `b` một chút theo hướng đó, mỗi lần chỉnh to hay nhỏ tùy `lr`. Lặp lại nhiều vòng cho tới hết `epochs` thì lỗi giảm dần.
5. Khi dự đoán email mới, làm lại bước 2 rồi so với ngưỡng 0.5 để ra nhãn.

## 5. Dữ liệu sử dụng (Data used)
- Nguồn: `data/raw/emails.csv` (cột `text` và `spam`, khoảng 5.700 email).
- Trước khi học, dữ liệu được xử lý: bỏ email rỗng và email trùng, chia 80% để học và 20% để thi (giữ tỉ lệ spam như nhau), rồi đổi chữ thành số bằng TF-IDF (5000 từ).
- Mô hình học trên tập train và được chấm trên tập test. Học xong thì lưu vào `saved_models/lr.npz`.