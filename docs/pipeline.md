# Luồng chạy chương trình (Pipeline)

> Người phụ trách: Người 6 | File code: `scripts/*.py`

## 1. Sơ đồ

```mermaid
flowchart LR
    A[data/raw/emails.csv] --> B[prepare_data.py]
    B --> C[data/processed/train.csv, test.csv]
    C --> D[train.py: TF-IDF + mô hình]
    D --> E[saved_models/]
    E --> F[evaluate.py]
    E --> G[predict.py]
    F --> H[reports/]
```

## 2. Cài đặt
TODO: phiên bản Python, `pip install -r requirements.txt`.

## 3. Các bước chạy
| Bước | Lệnh | Kết quả |
|---|---|---|
| 1. Chuẩn bị dữ liệu | TODO | `data/processed/train.csv`, `test.csv` |
| 2. Huấn luyện | TODO (`--model nb`, `lr`, `svm`) | `saved_models/` |
| 3. Đánh giá | TODO | `reports/*_metrics.json` |
| 4. Dự đoán email mới | TODO | in SPAM / NOT SPAM kèm xác suất |

## 4. Kiểm thử
TODO: lệnh chạy `tests/test_core.py`.

## 5. Lỗi thường gặp
TODO
