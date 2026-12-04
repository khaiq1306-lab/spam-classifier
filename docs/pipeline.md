# Luồng chạy chương trình (Pipeline)

> Người phụ trách: Người 6  
> File code: `scripts/*.py`

## 1. Sơ đồ

```mermaid
flowchart LR
    A[data/raw/emails.csv] --> B[prepare_data.py]
    B --> C[data/processed/train.csv và test.csv]
    C --> D[train.py: TF-IDF + mô hình]
    D --> E[saved_models/]
    E --> F[evaluate.py]
    E --> G[predict.py]
    F --> H[reports/]
```

## 2. Cài đặt

- Python 3.10 trở lên.
- Mở Terminal tại thư mục gốc của dự án.
- Cài đặt các thư viện được khai báo trong `requirements.txt`:

```bash
python --version
pip install -r requirements.txt
```

## 3. Các bước chạy

| Bước | Lệnh dự kiến | Mục đích |
|---|---|---|
| 1. Chuẩn bị dữ liệu | `python -m scripts.prepare_data` | Tạo dữ liệu huấn luyện và kiểm tra trong `data/processed/`. |
| 2. Huấn luyện | `python -m scripts.train --model nb --alpha 1.0` | Huấn luyện mô hình Naive Bayes. |
| 3. Huấn luyện Logistic Regression | `python -m scripts.train --model lr --lr 10 --epochs 300` | Huấn luyện mô hình Logistic Regression. |
| 4. Huấn luyện SVM | `python -m scripts.train --model svm --C 1.0 --lr 1 --epochs 100` | Huấn luyện mô hình SVM tuyến tính. |
| 5. Đánh giá | `python -m scripts.evaluate --model all` | Đánh giá và so sánh các mô hình. |
| 6. Dự đoán email mới | `python -m scripts.predict --model lr --text "Congratulations! You have won a prize"` | Thử phân loại một email mới. |
| 7. Kiểm thử | `python -m tests.test_core` | Kiểm tra các thành phần cốt lõi. |

**Lưu ý:** Các lệnh trên là lệnh dự kiến theo thiết kế tài liệu. Cần triển khai phần code tương ứng và xác nhận các tham số thực tế trước khi sử dụng.

## 4. Kết quả đầu ra

- `data/processed/`: dữ liệu đã được chuẩn bị, gồm tập train và test.
- `saved_models/`: nơi lưu mô hình đã huấn luyện.
- `reports/`: nơi lưu báo cáo đánh giá, chẳng hạn các file JSON chứa metrics nếu chương trình hỗ trợ.

## 5. Lỗi thường gặp

- **Không tìm thấy file dữ liệu:** Kiểm tra sự tồn tại của `data/raw/emails.csv`.
- **Không tìm thấy module:** Chạy lệnh từ thư mục gốc của dự án.
- **Thiếu thư viện:** Chạy `pip install -r requirements.txt`.
- **Không tìm thấy mô hình đã lưu:** Huấn luyện mô hình trước khi đánh giá hoặc dự đoán.
- **Lệnh không nhận tham số:** Kiểm tra các tham số mà chương trình thực sự hỗ trợ.
- **Không tạo được báo cáo:** Kiểm tra code đánh giá và quyền ghi vào thư mục `reports/`.
