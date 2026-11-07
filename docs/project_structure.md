# PROJECT_STRUCTURE.md — Spam Email Classifier

## Mục tiêu & ràng buộc
Phân loại email spam / not spam. Thuật toán tự viết (Naive Bayes, Logistic
Regression, Linear SVM, TF-IDF, metrics). Python 3.10+, chỉ numpy + thư viện
chuẩn;  
Nhãn: spam = 1, not spam = 0.

## Cấu trúc thư mục
```
spam-classifier/
├── demo.ipynb                  # notebook chạy toàn bộ pipeline
├── requirements.txt            # chỉ numpy
│
├── data/
│   ├── raw/
│   │   ├── .gitkeep
│   │   └── emails.csv          # CSV gốc: label, text (5.728 email)
│   └── processed/
│       ├── .gitkeep
│       ├── train.csv           # train: label, tokens
│       ├── test.csv            # test: label, tokens
│       ├── train.npz           # train vector TF-IDF (lưu dạng npz)
│       └── test.npz            # test vector TF-IDF (lưu dạng npz)
│
├── docs/                       # tài liệu thiết kế
│   ├── README.md
│   ├── requirements.txt
│   ├── algorithm/
│   │   ├── naive_bayes.md      # thuật toán Naive Bayes
│   │   ├── logistic_regression.md  # thuật toán Logistic Regression
│   │   └── svm.md              # thuật toán Linear SVM
│   ├── project_structure.md    # đặc tả cấu trúc thư mục
│   └── design.md               # thiết kế dự án (file này)
│
├── scripts/
│   ├── prepare_data.py         # raw -> processed (làm sạch, tách từ, chia train/test)
│   ├── train.py                # train mô hình, lưu vào saved_models/
│   ├── evaluate.py             # đánh giá trên tập test, ghi reports/
│   └── predict.py              # phân loại email mới
│
├── src/
│   ├── __init__.py
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── data_loader.py      # đọc CSV, chuẩn hóa nhãn về 0/1
│   │   ├── logger.py           # ghi log vào logs/pipeline.log (thư viện chuẩn logging)
│   │   └── split.py            # chia train/test (shuffle, seed, stratify)
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   ├── cleaner.py          # bỏ HTML, URL, dấu câu, lowercase
│   │   └── tokenizer.py        # tách từ + STOPWORDS + bỏ stop words
│   ├── features/
│   │   ├── __init__.py
│   │   └── tfidf.py            # TF-IDF tự viết (fit/transform/save/load)
│   ├── models/
│   │   ├── __init__.py
│   │   ├── base.py             # lớp cha BaseClassifier
│   │   ├── naive_bayes.py      # Multinomial Naive Bayes
│   │   ├── logistic_regression.py  # gradient descent
│   │   └── svm.py              # linear SVM (hinge loss, SGD)
│   └── evaluation/
│       ├── __init__.py
│       └── metrics.py          # confusion matrix, accuracy, precision, recall, F1
│
├── saved_models/               # mô hình đã huấn luyện
│   ├── .gitkeep
│   ├── tfidf.json              # từ vựng + IDF
│   ├── nb.npz                  # Naive Bayes: log prior + log xác suất từ
│   ├── lr.npz                  # Logistic Regression: trọng số + bias
│   └── svm.npz                 # Linear SVM: trọng số + bias
│
├── tests/
│   └── test_core.py            # test nhanh metrics, tfidf, 3 mô hình
│
├── reports/                    # kết quả đánh giá
│   ├── .gitkeep
│   ├── nb_metrics.json         # chỉ số của Naive Bayes
│   ├── lr_metrics.json         # chỉ số của Logistic Regression
│   └── svm_metrics.json        # chỉ số của Linear SVM
│
└── logs/                       # log pipeline, tự tạo khi chạy script hoặc notebook
    ├── .gitkeep
    └── pipeline.log            # thời gian hoàn thành mỗi bước (xem src/utils/logger.py)
```

**Log:** `logs/pipeline.log` được ghi tự động mỗi khi chạy `scripts/prepare_data.py`, `scripts/train.py`, `scripts/evaluate.py` hoặc chạy toàn bộ `demo.ipynb` — mỗi dòng kèm thời gian hoàn thành và tên bước.