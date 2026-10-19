# Linear SVM

> Người phụ trách: Người 5 | File code: `src/models/svm.py`

## 1. Ý tưởng
TODO: tìm siêu phẳng phân tách hai lớp với margin lớn nhất.

## 2. Cách hoạt động
TODO: mini-batch SGD trên hinge loss kèm phạt $\lVert w \rVert^2$.

Công thức chính: TODO

## 3. Input / Output
| | Kiểu | Shape | Ý nghĩa |
|---|---|---|---|
| Input `fit(X, y)` | `np.ndarray`, `np.ndarray` | `(n, d)`, `(n,)` | vector TF-IDF và nhãn 0/1 |
| Output `predict_proba(X)` | `np.ndarray` | `(n,)` | xác suất email là spam |
| Output `predict(X)` | `np.ndarray` int | `(n,)` | nhãn 0/1 theo ngưỡng (mặc định 0.5) |

## 4. Tham số
| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `C` | 1.0 | TODO: mức phạt vi phạm margin |
| `lr` | 0.01 | TODO: tốc độ học |
| `epochs` | 200 | TODO: số lần lặp |
| `seed` | 42 | TODO: shuffle và khởi tạo |

## 5. Huấn luyện
TODO: các bước trong `fit`, điều kiện dừng, cách theo dõi loss (nếu có).

## 6. Dự đoán
TODO: cách tính xác suất và đổi thành nhãn bằng ngưỡng.

## 7. Ưu / nhược điểm
| Ưu điểm | Nhược điểm |
|---|---|
| TODO | TODO |

## 8. Kết quả trên dataset này
Điền sau khi chạy `scripts/evaluate.py`.

| Accuracy | Precision | Recall | F1 |
|---|---|---|---|
| TODO | TODO | TODO | TODO |

Nhận xét: TODO
