# Đánh giá mô hình (Evaluation)

> Người phụ trách: Người 6  
> File code: `src/evaluation/metrics.py`, `scripts/evaluate.py`

## 1. Confusion matrix

| | Dự đoán not spam | Dự đoán spam |
|---|---|---|
| **Thực tế not spam** | TN | FP |
| **Thực tế spam** | FN | TP |

- **TP (True Positive):** Email spam được phân loại đúng là spam.
- **FP (False Positive):** Email không phải spam nhưng bị phân loại nhầm là spam.
- **FN (False Negative):** Email spam bị phân loại nhầm là không spam.
- **TN (True Negative):** Email không phải spam được phân loại đúng là không spam.

## 2. Các chỉ số đánh giá

| Chỉ số | Công thức | Ý nghĩa |
|---|---|---|
| Accuracy | `(TP + TN) / (TP + TN + FP + FN)` | Tỷ lệ email được phân loại đúng trên tổng số email. |
| Precision | `TP / (TP + FP)` | Trong số email bị dự đoán là spam, tỷ lệ spam thật sự là bao nhiêu. |
| Recall | `TP / (TP + FN)` | Trong số email spam thật sự, mô hình phát hiện được bao nhiêu. |
| F1-score | `2 × Precision × Recall / (Precision + Recall)` | Trung bình điều hòa của Precision và Recall. |

Nếu mẫu số bằng 0, cần quy định cách xử lý để tránh lỗi chia cho 0.

## 3. Vì sao không chỉ nhìn Accuracy?

Spam chiếm khoảng 24% dữ liệu. Nếu mô hình dự đoán tất cả email đều là not spam, Accuracy vẫn có thể đạt khoảng 76%.

Tuy nhiên, mô hình đó không phát hiện được email spam nào. Vì vậy, cần xem thêm Precision, Recall và F1-score để đánh giá khả năng phân loại spam.

## 4. Cách đọc kết quả

- **Ưu tiên Precision:** Khi cần hạn chế email tốt bị đánh dấu nhầm là spam.
- **Ưu tiên Recall:** Khi cần phát hiện càng nhiều email spam càng tốt, hạn chế spam lọt vào hộp thư.
- **Ưu tiên F1-score:** Khi muốn cân bằng giữa Precision và Recall.
- **Ngưỡng quyết định:** Ngưỡng cao hơn thường khiến mô hình ít dự đoán spam hơn, có thể tăng Precision nhưng giảm Recall. Kết quả thực tế còn phụ thuộc vào mô hình và dữ liệu.

Không nên kết luận mô hình tốt chỉ dựa trên một chỉ số; cần xem xét mục tiêu sử dụng và các chỉ số còn lại.

## 5. Cách chạy đánh giá

Lệnh dự kiến để đánh giá tất cả mô hình:

```bash
python -m scripts.evaluate --model all
```

Nếu chương trình hỗ trợ, kết quả có thể được lưu trong thư mục `reports/`, chẳng hạn `reports/nb_metrics.json`, `reports/lr_metrics.json` và `reports/svm_metrics.json`.

Cần kiểm tra phần triển khai của `scripts/evaluate.py` để xác nhận lệnh, tên file đầu ra và cấu trúc kết quả thực tế.
