# Dữ liệu (Data)

> Người phụ trách: Người 1 | File code liên quan: `src/utils/data_loader.py`, `src/utils/split.py`, `scripts/prepare_data.py`

## 1. Nguồn dữ liệu
- File: `data/raw/emails.csv`
- Nguồn: Kaggle — [Spam email Dataset (jackksoncsie)](https://www.kaggle.com/datasets/jackksoncsie/spam-email-dataset), file `emails.csv` gồm 5.728 email với 2 cột `text` và `spam`.

## 2. Cấu trúc file
| Cột | Kiểu | Ý nghĩa |
|---|---|---|
| `text` | chuỗi | Nội dung email, bắt đầu bằng `Subject:` |
| `spam` | 0/1 | 1 = spam, 0 = not spam |

## 3. Thống kê
| Chỉ số | Giá trị |
|---|---|
| Tổng số email | 5728 |
| Spam | 1368 (khoảng 24%) |
| Not spam | 4360 (khoảng 76%) |
| Email trùng nội dung | 33 (bị loại trước khi chia) |
| Độ dài text (ký tự) | trung bình 1557 / trung vị 979 / lớn nhất 43952 |

Dữ liệu hơi lệch lớp nên khi đánh giá cần xem precision, recall, F1 chứ không chỉ accuracy.

## 4. Đọc dữ liệu (`data_loader.py`)
- Nhận diện cột theo tên header, không theo vị trí.
- Chuẩn hóa nhãn về 0/1.
- Các trường hợp lỗi được xử lý trong `data_loader.py`:
  - Dòng thiếu trường (ngắn hơn header) hoặc text/nhãn rỗng → bỏ qua, không dừng chương trình.
  - Nhãn không nhận ra (không thuộc `LABEL_MAP`: spam/ham/0/1) → raise `ValueError` kèm số dòng và tên file.
  - Nhãn được chuẩn hóa trước khi tra: viết thường + gộp khoảng trắng thừa (`"Not  Spam"` → 0).
  - Đọc UTF-8 với `errors="ignore"`: ký tự lỗi bị bỏ thay vì crash; bỏ BOM ở đầu tên cột đầu tiên.
  - `newline=""` để csv tự xử lý đúng email nhiều dòng (xuống dòng bên trong trường text).
  - `csv.field_size_limit` tăng lên 10^9 vì email có thể dài ~44k ký tự (mặc định ~131k).

## 5. Chia tập dữ liệu (`split.py`)
- Tỉ lệ: 80% train / 20% test (`test_size=0.2`).
- Có shuffle với `seed = 42` để tái lập kết quả.
- Có `stratify`: giữ tỉ lệ spam ở cả hai tập.
- Kích thước thực tế: train 4396 / test 1099 (tổng 5495 email sau khi loại 33 email trùng và 200 email rỗng sau xử lý)

## 6. Dữ liệu sau xử lý (`prepare_data.py`)
- Đầu ra: `data/processed/train.csv`, `data/processed/test.csv`
- Cột: `label` (0/1), `tokens` (các từ cách nhau bằng khoảng trắng)
- Ví dụ 1 email (spam, nằm trong `train.csv` sau khi chia):
  - Trước (nguyên văn trong `data/raw/emails.csv`):
    `"Subject: naturally irresistible your corporate identity  lt is really hard to recollect a company : the  market is full of suqgestions ..."`
  - Sau (cột `tokens` trong `data/processed/train.csv`):
    `subject naturally irresistible corporate identity lt really hard recollect company market full suqgestions information ...`
  - Có thể thấy: bỏ `Subject:`, chữ thường, bỏ dấu câu; `your`, `we`, `do`, `the` bị loại như stopword nhưng `not` được giữ lại (từ phủ định).
