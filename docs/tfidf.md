# TF-IDF

> Người phụ trách: Người 3 | File code: `src/features/tfidf.py`

## 1. Ý tưởng
TODO: TF-IDF biến email thành vector số như thế nào, vì sao từ hiếm quan trọng hơn từ phổ biến.

## 2. Công thức
- TF: TODO
- IDF: TODO, ví dụ $idf(t) = \ln\frac{1+N}{1+df(t)} + 1$
- TF-IDF: $tfidf(t, d) = tf(t, d) \times idf(t)$
- Chuẩn hóa L2: TODO

## 3. Cách hoạt động
1. `fit`: TODO (đếm df, lọc `min_df`, giữ `max_features`, tạo vocabulary, tính idf)
2. `transform`: TODO
3. `save` / `load`: TODO

## 4. Input / Output
| | Kiểu | Shape | Ý nghĩa |
|---|---|---|---|
| Input `fit` | `list[list[str]]` | `n_docs` | token của từng email |
| Output `transform` | `np.ndarray` float32 | `(n_docs, n_features)` | mỗi hàng là vector một email |

## 5. Tham số
| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `max_features` | 5000 | TODO |
| `min_df` | 2 | TODO |

## 6. Ví dụ nhỏ
TODO: 2-3 câu ngắn, bảng vocabulary và vector kết quả.

## 7. Ưu / nhược điểm
TODO
