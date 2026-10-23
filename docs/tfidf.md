# TF-IDF

> Người phụ trách: Người 3 | File code: `src/features/tfidf.py`

## 1. Ý tưởng
Mô hình học máy chỉ làm việc với số, nên mỗi email (đã được tách thành danh sách từ) phải được đổi thành một vector số. TF-IDF gán cho mỗi từ trong email một điểm bằng tích của hai thành phần:

- **TF (term frequency):** từ xuất hiện càng nhiều trong email thì càng quan trọng với email đó.
- **IDF (inverse document frequency):** từ xuất hiện trong càng ít email của cả tập dữ liệu thì càng đặc trưng.

Từ phổ biến như "money" hay "the" xuất hiện ở rất nhiều email nên không giúp phân biệt spam với không spam, vì vậy IDF của chúng thấp. Từ hiếm hơn như "prize" hay "winner" chỉ tập trung ở một số email nên mang nhiều thông tin hơn, vì vậy IDF cao và điểm TF-IDF lớn hơn. Kết quả là mỗi email thành một hàng vector có độ dài bằng số từ trong từ điển (vocabulary), mỗi vị trí là điểm TF-IDF của một từ.

## 2. Công thức
Gọi $N$ là số email dùng để `fit`, $df(t)$ là số email chứa từ $t$ (mỗi email chỉ tính một lần).

- TF: $tf(t, d)$ là số lần từ $t$ xuất hiện trong email $d$ (đếm thô, không chia cho độ dài email).
- IDF: $idf(t) = \ln\frac{1+N}{1+df(t)} + 1$. Cộng 1 ở tử và mẫu để tránh chia cho 0, cộng 1 ở cuối để từ xuất hiện ở mọi email vẫn có IDF = 1 (không bị triệt tiêu về 0).
- TF-IDF: $tfidf(t, d) = tf(t, d) \times idf(t)$
- Chuẩn hóa L2: chia mỗi vector cho độ dài của nó, $\mathbf{v}' = \frac{\mathbf{v}}{\|\mathbf{v}\|_2}$ với $\|\mathbf{v}\|_2 = \sqrt{\sum_t v_t^2}$. Sau bước này mỗi email có độ dài vector bằng 1, nên email dài không bị điểm lớn hơn email ngắn chỉ vì có nhiều từ. Email rỗng (vector toàn 0) được giữ nguyên là 0, không chia cho 0.

## 3. Cách hoạt động
1. `fit`:
   - Đếm document frequency của từng từ (mỗi email chỉ tính một lần).
   - Bỏ các từ có $df < $ `min_df`.
   - Sắp xếp các từ còn lại theo df giảm dần, hòa thì theo thứ tự chữ cái để kết quả luôn giống nhau mỗi lần chạy, rồi giữ tối đa `max_features` từ đầu.
   - Tạo vocabulary `{từ: chỉ số cột}` và tính vector `idf` cho từng từ trong vocabulary.
2. `transform`:
   - Với mỗi email, đếm số lần xuất hiện của từng từ (TF), từ ngoài vocabulary bị bỏ qua.
   - Nhân từng cột với IDF của từ đó.
   - Chuẩn hóa L2 từng hàng.
   - Trả về `np.ndarray` kiểu float32, shape `(n_docs, n_features)`. Gọi `transform` khi chưa `fit` hoặc `load` sẽ báo `RuntimeError`.
3. `save` / `load`:
   - `save(path)` ghi vocabulary, vector idf và hai tham số `max_features`, `min_df` ra file JSON.
   - `load(path)` đọc file JSON đó và khôi phục đối tượng, kết quả `transform` giống hệt trước khi lưu. Nhờ vậy lúc dự đoán email mới có thể dùng đúng vocabulary và IDF của lúc huấn luyện.

## 4. Input / Output
| | Kiểu | Shape | Ý nghĩa |
|---|---|---|---|
| Input `fit` | `list[list[str]]` | `n_docs` | token của từng email |
| Output `transform` | `np.ndarray` float32 | `(n_docs, n_features)` | mỗi hàng là vector một email |

## 5. Tham số
| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `max_features` | 5000 | Số từ tối đa trong vocabulary (chọn các từ có df cao nhất). Giới hạn kích thước vector và bộ nhớ. |
| `min_df` | 2 | Bỏ các từ xuất hiện trong ít hơn `min_df` email, loại từ quá hiếm, lỗi chính tả, nhiễu. |

## 6. Ví dụ nhỏ
Có 4 email (đã tách từ), cấu hình `min_df=2`, $N = 4$:

1. `free money win free`
2. `meeting tomorrow money`
3. `free prize win`
4. `meeting money report`

Các từ `tomorrow`, `prize`, `report` chỉ xuất hiện trong 1 email nên bị loại. Vocabulary và IDF thu được (kết quả chạy thực tế bằng `tfidf.py`):

| Chỉ số cột | Từ | df | IDF |
|---|---|---|---|
| 0 | money | 3 | 1.2231 |
| 1 | free | 2 | 1.5108 |
| 2 | meeting | 2 | 1.5108 |
| 3 | win | 2 | 1.5108 |

"money" xuất hiện ở 3/4 email nên IDF thấp hơn các từ còn lại.

Ma trận TF (số lần xuất hiện) rồi nhân IDF:

| Email | TF (money, free, meeting, win) | TF × IDF |
|---|---|---|
| 1 | 1, 2, 0, 1 | 1.2231, 3.0217, 0, 1.5108 |
| 2 | 1, 0, 1, 0 | 1.2231, 0, 1.5108, 0 |
| 3 | 0, 1, 0, 1 | 0, 1.5108, 0, 1.5108 |
| 4 | 1, 0, 1, 0 | 1.2231, 0, 1.5108, 0 |

Sau chuẩn hóa L2, đây là output của `transform` (shape `(4, 4)`, mỗi hàng có độ dài 1):

| Email | money | free | meeting | win |
|---|---|---|---|---|
| 1 | 0.3404 | 0.8410 | 0.0000 | 0.4205 |
| 2 | 0.6292 | 0.0000 | 0.7772 | 0.0000 |
| 3 | 0.0000 | 0.7071 | 0.0000 | 0.7071 |
| 4 | 0.6292 | 0.0000 | 0.7772 | 0.0000 |

Ví dụ với email 1: $\sqrt{1.2231^2 + 3.0217^2 + 1.5108^2} \approx 3.5929$, nên điểm của "free" là $3.0217 / 3.5929 \approx 0.8410$. Từ "free" xuất hiện 2 lần và có IDF cao nên là từ nổi bật nhất của email này.

## 7. Ưu / nhược điểm
**Ưu điểm**
- Đơn giản, dễ cài đặt và dễ giải thích.
- Giảm trọng số của từ phổ biến, làm nổi bật từ đặc trưng (ví dụ các từ hay gặp trong spam).
- Chuẩn hóa L2 giúp các email dài ngắn khác nhau được so sánh công bằng.
- Chạy nhanh, vector có số chiều cố định nên dùng được với Naive Bayes, Logistic Regression, SVM.

**Nhược điểm**
- Không giữ thứ tự từ và ngữ cảnh ("not free" và "free not" cho cùng kết quả), không hiểu nghĩa hay từ đồng nghĩa.
- Từ ngoài vocabulary bị bỏ qua hoàn toàn, nên email chứa toàn từ lạ cho vector 0.
- Vector thưa và nhiều chiều (tới 5000), bản cài đặt hiện tại lưu ma trận dày nên tốn bộ nhớ khi dữ liệu rất lớn.
- Phụ thuộc vào chất lượng tiền xử lý (làm sạch, tách từ, bỏ stop words) ở các bước trước.