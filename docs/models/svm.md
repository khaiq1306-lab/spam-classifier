# Linear SVM

> Người phụ trách: Người 5 | File code: `src/models/svm.py`

## 1. Ý tưởng

Tìm một siêu phẳng `w·x + b = 0` phân tách hai lớp (spam / ham) sao cho **margin** (khoảng cách từ siêu phẳng đến các điểm gần nhất của mỗi lớp) là lớn nhất. Margin lớn giúp mô hình tổng quát hóa tốt hơn trên email mới. Vì dữ liệu thực tế thường không phân tách tuyến tính hoàn hảo, SVM cho phép một số điểm vi phạm margin nhưng bị phạt, mức phạt điều khiển bởi tham số `C`.

Email được gán nhãn spam nếu điểm `w·x + b` dương, ngược lại là ham.

## 2. Cách hoạt động

Nhãn 0/1 được đổi thành -1/+1 (ham = -1, spam = +1). Mô hình tối thiểu hóa hàm mục tiêu gồm **hinge loss** cộng với phạt $\lVert w \rVert^2$ bằng **mini-batch SGD** (batch size 64). Chỉ những mẫu vi phạm margin (`y·(w·x + b) < 1`) mới đóng góp vào gradient của hinge loss. Các mẫu đã nằm ngoài margin chỉ chịu ảnh hưởng của số hạng phạt `w`.

Công thức chính:

- Nhãn: `y ∈ {-1, +1}`
- Điểm quyết định: `f(x) = w·x + b`
- Hinge loss: `max(0, 1 - y·f(x))`
- Hàm mục tiêu: `L = (λ/2)·||w||² + (1/n) Σ max(0, 1 - y·f(x))`, với `λ = 1 / (C·n)`
- Gradient trên mini-batch `B` (kích thước `m`), `V` là tập mẫu vi phạm margin (`y·f(x) < 1`):
  - `grad_w = λ·w - (1/m) Σ_{i∈V} yᵢ·xᵢ`
  - `grad_b = -(1/m) Σ_{i∈V} yᵢ`
- Cập nhật: `w ← w - lr·grad_w`, `b ← b - lr·grad_b`

Trong đó `n` là số mẫu train. `C` càng lớn thì `λ` càng nhỏ, phạt vi phạm margin càng nặng so với phạt độ lớn của `w`.

## 3. Input / Output

|                           | Kiểu                       | Shape            | Ý nghĩa                             |
| ------------------------- | -------------------------- | ---------------- | ----------------------------------- |
| Input `fit(X, y)`         | `np.ndarray`, `np.ndarray` | `(n, d)`, `(n,)` | vector TF-IDF và nhãn 0/1           |
| Output `predict_proba(X)` | `np.ndarray`               | `(n,)`           | xác suất email là spam              |
| Output `predict(X)`       | `np.ndarray` int           | `(n,)`           | nhãn 0/1 theo ngưỡng (mặc định 0.5) |

## 4. Tham số

| Tham số  | Mặc định | Ý nghĩa                                                                                                                                                                             |
| -------- | -------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `C`      | 1.0      | Mức phạt vi phạm margin. `C` lớn: margin "cứng" hơn, ít vi phạm nhưng dễ overfit. `C` nhỏ: margin "mềm" hơn, regularization mạnh hơn. Trong code, `C` quy đổi thành `λ = 1 / (C·n)` |
| `lr`     | 0.01     | Tốc độ học (learning rate): độ lớn mỗi bước cập nhật của SGD                                                                                                                        |
| `epochs` | 200      | Số lần duyệt toàn bộ dữ liệu train (mỗi epoch gồm nhiều bước, mỗi mini-batch 64 mẫu một bước)                                                                                       |
| `seed`   | 42       | Seed để xáo trộn thứ tự dữ liệu mỗi epoch. `w` khởi tạo bằng 0 nên `seed` không ảnh hưởng khởi tạo                                                                                  |

Batch size cố định là 64 trong code, không phải tham số của `__init__`.

**Lưu ý về giá trị mặc định:** giá trị TF-IDF của mỗi đặc trưng rất nhỏ, nên với bộ mặc định (`C = 1.0`, `lr = 0.01`, `epochs = 200`) trọng số `w` tăng chậm và mô hình bị underfitting (accuracy 85.17%, recall 40.29%, F1 57.44%). Kết quả ở mục 8 dùng bộ tham số đã điều chỉnh: `C = 1.0`, `lr = 1`, `epochs = 200`, `seed = 42`.

```bash
python scripts/train.py --model svm --lr 1 --epochs 200
```

## 5. Huấn luyện

Các bước trong `fit(X, y)`:

1. Chuyển `X` sang `float`, `y` sang `int` dạng vector `(n,)`, rồi đổi nhãn 0/1 thành -1/+1.
2. Khởi tạo `w = 0` (vector không), `b = 0`, tính `λ = 1 / (C·n)`.
3. Lặp `epochs` lần:
   - Xáo trộn ngẫu nhiên thứ tự các mẫu (theo `seed`).
   - Chia dữ liệu thành các mini-batch 64 mẫu. Với mỗi mini-batch:
     - Tính margin `y·(X·w + b)` cho từng mẫu.
     - Xác định các mẫu vi phạm margin (`margin < 1`).
     - Tính `grad_w = λ·w`, rồi nếu có mẫu vi phạm thì trừ thêm `(1/m) Σ y·x` của các mẫu đó. Tương tự cho `grad_b`.
     - Cập nhật `w` và `b` theo `lr`.
4. Trả về chính model (`return self`).

Điều kiện dừng: chạy đủ số `epochs` cố định, không có early stopping.

Theo dõi loss: code **không lưu loss** trong quá trình huấn luyện (khác với Logistic Regression có `loss_history`). Để kiểm tra hội tụ, cần tự tính hinge loss ngoài code hoặc dựa vào kết quả đánh giá trên tập test.

Thực tế khi huấn luyện trên dataset này: dữ liệu train gồm 4396 mẫu (spam 24.86%), ma trận TF-IDF kích thước 4396 × 5000, thời gian huấn luyện khoảng 9.9 giây. Mô hình được lưu vào `saved_models/svm.npz`, bộ TF-IDF lưu ở `saved_models/tfidf.json`.

## 6. Dự đoán

- `decision_function(X)`: tính điểm `X·w + b` cho từng email. Nếu chưa gọi `fit()` thì báo lỗi `ValueError`.
- `predict_proba(X)`: đưa điểm quyết định qua hàm sigmoid để được giá trị trong (0, 1). **Đây không phải xác suất được hiệu chỉnh (calibrated)** mà chỉ là cách ánh xạ điểm số sang thang 0 đến 1 để dùng chung giao diện với Logistic Regression. Điểm càng xa siêu phẳng về phía dương thì giá trị càng gần 1.
- `predict(X, threshold=0.5)`: nhãn 1 (spam) nếu `predict_proba ≥ threshold`, ngược lại nhãn 0 (ham). Với ngưỡng 0.5, điều này tương đương `w·x + b ≥ 0`, tức là dự đoán theo dấu của điểm quyết định như SVM chuẩn. Hạ ngưỡng thì bắt được nhiều spam hơn (recall tăng) nhưng dễ báo nhầm email thường (precision giảm).

## 7. Ưu / nhược điểm

| Ưu điểm                                                                                                         | Nhược điểm                                                                                                             |
| --------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| Tối đa hóa margin nên thường tổng quát hóa tốt                                                                  | Chỉ tạo ranh giới quyết định tuyến tính (không dùng kernel)                                                            |
| Hoạt động tốt với dữ liệu TF-IDF thưa, nhiều chiều                                                              | Không cho xác suất thật: `predict_proba` chỉ là sigmoid của điểm số                                                    |
| Chỉ các mẫu vi phạm margin mới cập nhật gradient hinge loss, hiệu quả khi nhiều mẫu đã phân loại đúng chắc chắn | Nhạy với `lr`, `C` và `epochs`: với TF-IDF, tham số mặc định làm mô hình học chậm và bỏ sót nhiều spam, cần điều chỉnh |
| Mini-batch SGD nhanh và tiết kiệm bộ nhớ hơn giải bài toán tối ưu đầy đủ                                        | Không có early stopping và không theo dõi loss, khó biết khi nào đã hội tụ                                             |
| Tham số `C` kiểm soát cân bằng giữa margin và lỗi phân loại                                                     | Kết quả có thể dao động nhẹ giữa các lần chạy do SGD xáo trộn dữ liệu                                                  |

## 8. Kết quả trên dataset này

Chạy bằng `scripts/evaluate.py` trên tập test (1099 mẫu, spam 24.84%, 5000 đặc trưng TF-IDF), với `C = 1.0`, `lr = 1`, `epochs = 200`.

| Accuracy | Precision | Recall | F1     |
| -------- | --------- | ------ | ------ |
| 0.9909   | 0.9888    | 0.9744 | 0.9815 |

Confusion matrix:

|                  | Dự đoán ham (0) | Dự đoán spam (1) |
| ---------------- | --------------- | ---------------- |
| Thực tế ham (0)  | 823 (TN)        | 3 (FP)           |
| Thực tế spam (1) | 7 (FN)          | 266 (TP)         |

So sánh với Logistic Regression trên cùng tập test:

| Mô hình             | Accuracy | Precision | Recall | F1     |
| ------------------- | -------- | --------- | ------ | ------ |
| Logistic Regression | 0.9854   | 0.9886    | 0.9524 | 0.9701 |
| Linear SVM          | 0.9909   | 0.9888    | 0.9744 | 0.9815 |

Nhận xét: Linear SVM đạt accuracy 99.09% và F1 98.15%, cao hơn Logistic Regression (98.54% và 97.01%). Precision của hai mô hình gần như bằng nhau, cùng báo nhầm 3/826 email ham. Khác biệt nằm ở Recall: SVM bỏ sót 7/273 spam (Recall 97.44%), Logistic Regression bỏ sót 13/273 (95.24%). Với tham số mặc định (`lr = 0.01`), SVM bị underfitting do `lr` quá nhỏ so với thang giá trị TF-IDF; sau khi tăng `lr` lên 1, mô hình hội tụ tốt. Kết quả dựa trên một lần chia train/test và SGD có tính ngẫu nhiên, nên chênh lệch vài mẫu giữa hai mô hình có thể thay đổi khi chạy lại.
