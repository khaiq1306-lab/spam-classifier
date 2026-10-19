# Tiền xử lý văn bản (Preprocessing)

> Người phụ trách: Người 2 | File code: `src/preprocessing/cleaner.py`, `src/preprocessing/tokenizer.py`

## 1. Mục đích
TODO: vì sao cần làm sạch và tách từ trước khi tính TF-IDF.

## 2. Input / Output
| Hàm | Input | Output |
|---|---|---|
| `clean_text(text)` | chuỗi email thô | chuỗi đã làm sạch |
| `tokenize(text, remove_stopwords=True)` | chuỗi email thô | `list[str]` các token |

## 3. Các bước làm sạch (`cleaner.py`)
TODO: liệt kê theo đúng thứ tự trong code (bỏ HTML, thay URL, thay email, lowercase, bỏ dấu câu, gộp khoảng trắng).

## 4. Tách từ và stop words (`tokenizer.py`)
- Quy tắc tách từ: TODO
- Danh sách stop words: TODO (số lượng, ví dụ vài từ)
- Điều kiện bỏ token ngắn/dài: TODO

## 5. Ví dụ trước và sau
| Trước | Sau |
|---|---|
| TODO: một email thô | TODO: danh sách token |

## 6. Lưu ý
TODO: các điểm cần chú ý (ví dụ chữ cái có dấu, các token đặc biệt).
