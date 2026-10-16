# PROJECT_STRUCTURE.md — Spam Email Classifier

## Mục tiêu & ràng buộc
Phân loại email spam / not spam. Thuật toán tự viết (Naive Bayes, Logistic
Regression, Linear SVM, TF-IDF, metrics). Python 3.10+, chỉ numpy + thư viện
chuẩn;  
Nhãn: spam = 1, not spam = 0.

## Cấu trúc thư mục
spam-classifier/
├── PROJECT_STRUCTURE.md        # file đặc tả này
├── README.md                   # cài đặt, cách chạy, kết quả
├── requirements.txt            # chỉ numpy
│
├── data/
│   ├── raw/                    # CSV gốc: label,text
│   └── processed/              # train.csv, test.csv (label,tokens)
│
├── src/
│   ├── __init__.py
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── data_loader.py      # đọc CSV, chuẩn hóa nhãn về 0/1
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
├── scripts/
│   ├── prepare_data.py         # raw -> processed
│   ├── train.py                # train mô hình, lưu vào saved_models/
│   ├── evaluate.py             # đánh giá trên tập test, so sánh mô hình
│   └── predict.py              # phân loại email mới
│
├── saved_models/               # tfidf.json, nb.npz, lr.npz, svm.npz
├── tests/
│   └── test_core.py            # test nhanh metrics, tfidf, 3 mô hình
└── reports/                    # {model}_metrics.json, bảng so sánh