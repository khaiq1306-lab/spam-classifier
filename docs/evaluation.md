# Đánh giá mô hình (Evaluation)

> Người phụ trách: Người 6 | File code: `src/evaluation/metrics.py`, `scripts/evaluate.py`

## 1. Confusion matrix
| | Dự đoán not spam | Dự đoán spam |
|---|---|---|
| **Thực tế not spam** | TN | FP |
| **Thực tế spam** | FN | TP |

- TP: spam được bắt đúng. FP: email tốt bị gắn spam nhầm. FN: spam lọt qua. TN: email tốt được giữ.

## 2. Các chỉ số
| Chỉ số | Công thức | Ý nghĩa với bài toán spam |
|---|---|---|
| Accuracy | $\frac{TP+TN}{TP+TN+FP+FN}$ | TODO |
| Precision | $\frac{TP}{TP+FP}$ | TODO: trong email bị gắn spam, bao nhiêu là spam thật |
| Recall | $\frac{TP}{TP+FN}$ | TODO: bắt được bao nhiêu spam thật |
| F1-score | $\frac{2PR}{P+R}$ | TODO: trung bình điều hòa của precision và recall |

## 3. Vì sao không chỉ nhìn accuracy
Spam chiếm khoảng 24% dữ liệu, nên mô hình đoán toàn bộ là not spam vẫn đạt khoảng 76% accuracy. TODO: bổ sung nhận xét.

## 4. Cách đọc kết quả
TODO: khi nào ưu tiên precision, khi nào ưu tiên recall, ảnh hưởng của ngưỡng quyết định.

## 5. Cách chạy
TODO: lệnh `python -m scripts.evaluate --model all` và vị trí file kết quả trong `reports/`.
