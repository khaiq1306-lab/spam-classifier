# Dữ liệu (Data)

> Người phụ trách: Người 1 | File code liên quan: `src/utils/data_loader.py`, `src/utils/split.py`, `scripts/prepare_data.py`

## 1. Nguồn dữ liệu
- File: `data/raw/emails.csv`
- TODO: nguồn gốc dataset (link Kaggle/UCI nếu có)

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
| Độ dài text (ký tự) | TODO: trung bình / trung vị / lớn nhất |

Dữ liệu hơi lệch lớp nên khi đánh giá cần xem precision, recall, F1 chứ không chỉ accuracy.

## 4. Đọc dữ liệu (`data_loader.py`)
- Nhận diện cột theo tên header, không theo vị trí.
- Chuẩn hóa nhãn về 0/1.
- TODO: các trường hợp lỗi được xử lý (dòng thiếu nhãn, mã hóa lỗi...)

## 5. Chia tập dữ liệu (`split.py`)
- Tỉ lệ: TODO (mặc định 80% train / 20% test)
- Có shuffle với `seed = 42` để tái lập kết quả.
- Có `stratify`: giữ tỉ lệ spam ở cả hai tập.
- Kích thước thực tế: train TODO / test TODO

## 6. Dữ liệu sau xử lý (`prepare_data.py`)
- Đầu ra: `data/processed/train.csv`, `data/processed/test.csv`
- Cột: `label` (0/1), `tokens` (các từ cách nhau bằng khoảng trắng)
- TODO: ví dụ 1 dòng trước và sau xử lý
