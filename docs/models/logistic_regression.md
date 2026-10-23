# Logistic Regression

> Người phụ trách: Người 5 | File code: `src/models/logistic_regression.py`

## 1. Ý tưởng

Mô hình xác suất spam bằng hàm sigmoid của tổ hợp tuyến tính các đặc trưng. Với mỗi email (vector TF-IDF `x`), mô hình tính điểm `z = w·x + b`, rồi đưa qua sigmoid để ra xác suất email là spam trong khoảng (0, 1). Nếu xác suất ≥ ngưỡng (mặc định 0.5) thì email được gán nhãn spam (1), ngược lại là ham (0).

## 2. Cách hoạt động

Mô hình học bộ trọng số `w` (một trọng số cho mỗi đặc trưng) và độ lệch `b` bằng gradient descent trên hàm mất mát binary cross-entropy. Mỗi epoch, mô hình dự đoán xác suất cho toàn bộ dữ liệu train (full-batch), tính gradient của loss theo `w` và `b`, rồi cập nhật tham số theo hướng giảm loss.

Công thức chính:

- Điểm tuyến tính: `z = Xw + b`
- Sigmoid: `ŷ = σ(z) = 1 / (1 + e^(-z))`
- Loss (binary cross-entropy + L2): `L = -(1/n) Σ [ y·log(ŷ) + (1-y)·log(1-ŷ) ] + (λ/2)·||w||²`
- Gradient: `dw = (1/n)·Xᵀ(ŷ - y) + λ·w`, `db = mean(ŷ - y)`
- Cập nhật: `w ← w - lr·dw`, `b ← b - lr·db`

Trong đó `n` là số mẫu và `λ` là tham số `l2`.

## 3. Input / Output

|                           | Kiểu                       | Shape            | Ý nghĩa                             |
| ------------------------- | -------------------------- | ---------------- | ----------------------------------- |
| Input `fit(X, y)`         | `np.ndarray`, `np.ndarray` | `(n, d)`, `(n,)` | vector TF-IDF và nhãn 0/1           |
| Output `predict_proba(X)` | `np.ndarray`               | `(n,)`           | xác suất email là spam              |
| Output `predict(X)`       | `np.ndarray` int           | `(n,)`           | nhãn 0/1 theo ngưỡng (mặc định 0.5) |

## 4. Tham số

| Tham số  | Mặc định | Ý nghĩa                                                                                                                 |
| -------- | -------- | ----------------------------------------------------------------------------------------------------------------------- |
| `lr`     | 0.1      | Tốc độ học (learning rate): độ lớn mỗi bước cập nhật. Quá lớn thì loss dao động hoặc không hội tụ, quá nhỏ thì học chậm |
| `epochs` | 200      | Số lần lặp gradient descent trên toàn bộ dữ liệu train                                                                  |
| `l2`     | 0.0      | Hệ số phạt L2 (λ) để giảm overfitting. Bằng 0 nghĩa là không dùng regularization. Chỉ phạt `w`, không phạt `b`          |
| `seed`   | 42       | Seed cho bộ sinh số ngẫu nhiên khi khởi tạo trọng số, để kết quả tái lập được                                           |

**Lưu ý về giá trị mặc định:** với vector TF-IDF (giá trị mỗi đặc trưng rất nhỏ), `lr = 0.1` và `epochs = 200` làm gradient của `w` quá bé nên trọng số gần như không thay đổi. Khi thử với giá trị mặc định, mô hình chỉ học được `b` và dự đoán toàn bộ email là ham (accuracy 75.16%, precision = recall = F1 = 0). Vì vậy khi huấn luyện chính thức cần tăng `lr` và `epochs`. Kết quả ở mục 8 dùng `lr = <LR>`, `epochs = <EPOCHS>`, `l2 = 0.0`, `seed = 42`:

```bash
python scripts/train.py --model lr --lr <LR> --epochs <EPOCHS>
```

## 5. Huấn luyện

Các bước trong `fit(X, y)`:

1. Chuyển `X`, `y` sang `float`, đưa `y` về dạng vector `(n,)`.
2. Khởi tạo `w` ngẫu nhiên từ phân phối chuẩn `N(0, 0.01)` (theo `seed`), `b = 0`, và xóa `loss_history`.
3. Lặp `epochs` lần:
   - Tính xác suất dự đoán `ŷ = σ(Xw + b)`.
   - Tính gradient `dw`, `db` từ sai số `ŷ - y`.
   - Cộng thêm `l2 * w` vào `dw` (L2 regularization).
   - Cập nhật `w` và `b` theo `lr`.
   - Tính loss (binary cross-entropy cộng thêm phạt L2) và thêm vào `loss_history`.
4. Trả về chính model (`return self`).

Điều kiện dừng: mô hình chạy đủ số `epochs` cố định, không có early stopping.

Theo dõi loss: giá trị loss mỗi epoch được lưu trong `model.loss_history`. Có thể vẽ danh sách này để kiểm tra mô hình hội tụ (loss giảm dần rồi phẳng lại). Để tránh `log(0)`, xác suất được `clip` vào khoảng `[1e-15, 1 - 1e-15]` khi tính loss, và đầu vào của sigmoid được `clip` vào `[-500, 500]` để tránh tràn số.

Thực tế khi huấn luyện trên dataset này: dữ liệu train gồm 4396 mẫu (spam 24.86%), ma trận TF-IDF kích thước 4396 × 5000. Loss cuối đạt khoảng 0.034, thời gian huấn luyện khoảng 16.5 giây. Mô hình được lưu vào `saved_models/lr.npz`, bộ TF-IDF lưu ở `saved_models/tfidf.json`.

## 6. Dự đoán

- `predict_proba(X)`: tính `σ(Xw + b)` để được xác suất spam cho từng email. Nếu chưa gọi `fit()` thì báo lỗi `ValueError`.
- `predict(X, threshold=0.5)`: gọi `predict_proba` rồi so sánh với ngưỡng. Xác suất ≥ threshold thì nhãn 1 (spam), ngược lại nhãn 0 (ham). Hạ ngưỡng thì bắt được nhiều spam hơn (recall tăng) nhưng dễ báo nhầm email thường (precision giảm), nâng ngưỡng thì ngược lại.
- Có thể lưu/nạp model bằng `save(path)` và `load(path)` (định dạng `.npz`).

## 7. Ưu / nhược điểm

| Ưu điểm                                                             | Nhược điểm                                                                                   |
| ------------------------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| Đơn giản, dễ cài đặt và dễ giải thích                               | Chỉ tạo ranh giới quyết định tuyến tính, không bắt được quan hệ phi tuyến giữa các đặc trưng |
| Cho ra xác suất, có thể chỉnh ngưỡng tùy bài toán                   | Nhạy với `lr` và số `epochs`: với TF-IDF, giá trị mặc định học quá chậm nên phải chỉnh lại   |
| Huấn luyện nhanh, hoạt động tốt với dữ liệu TF-IDF thưa nhiều chiều | Dùng full-batch gradient descent nên chậm nếu dữ liệu rất lớn                                |
| Có L2 regularization để giảm overfitting                            | Không có early stopping, chạy đủ `epochs` kể cả khi đã hội tụ                                |
| Trọng số `w` cho biết từ nào đẩy email về phía spam hay ham         | Hiệu quả phụ thuộc vào chất lượng đặc trưng TF-IDF                                           |

## 8. Kết quả trên dataset này

Chạy bằng `scripts/evaluate.py` trên tập test (1099 mẫu, spam 24.84%, 5000 đặc trưng TF-IDF), mô hình huấn luyện với `lr = <LR>`, `epochs = <EPOCHS>`, `l2 = 0.0`.

| Accuracy | Precision | Recall | F1     |
| -------- | --------- | ------ | ------ |
| 0.9854   | 0.9886    | 0.9524 | 0.9701 |

Confusion matrix:

|                  | Dự đoán ham (0) | Dự đoán spam (1) |
| ---------------- | --------------- | ---------------- |
| Thực tế ham (0)  | 823 (TN)        | 3 (FP)           |
| Thực tế spam (1) | 13 (FN)         | 260 (TP)         |

Nhận xét: Logistic Regression đạt accuracy 98.54% và F1 97.01% trên tập test. Precision rất cao (98.86%), chỉ 3 trong 826 email ham bị báo nhầm là spam, nghĩa là ít nguy cơ mất email quan trọng. Recall thấp hơn (95.24%), còn bỏ sót 13/273 email spam. Nếu ưu tiên bắt nhiều spam hơn, có thể hạ `threshold` xuống dưới 0.5, đổi lại precision sẽ giảm. Ngoài ra, với `lr = 0.1` mặc định, mô hình học quá chậm trên vector TF-IDF và dự đoán toàn bộ là ham (accuracy 75.16% chỉ bằng tỉ lệ ham trong tập test, F1 = 0), nên cần tăng `lr` và `epochs` để mô hình hội tụ.
