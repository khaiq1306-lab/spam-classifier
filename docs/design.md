# DESIGN — Spam Email Classifier 




## 1. Project này làm gì?

**Bài toán:** đưa vào nội dung một email, máy trả về **spam (1)** hoặc **không spam (0)**. Đây là bài **phân loại nhị phân**.

**Ràng buộc của đề:** chỉ dùng `numpy` và thư viện chuẩn của Python. Nghĩa là TF-IDF, 3 mô hình và các chỉ số đánh giá đều phải **tự viết**, không được gọi `sklearn`.

**Ba mô hình được so sánh:** Naive Bayes, Logistic Regression, Linear SVM.



## 2. Bức tranh tổng thể 

```
emails.csv (5.728 email, chữ)
      │
      ▼
[1] Làm sạch + tách từ + loại trùng        (prepare_data.py)
      │
      ▼
[2] Chia train 80% / test 20%              (4.396 / 1.099 mẫu)
      │
      ▼
[3] TF-IDF: biến chữ thành số              (fit trên train, 5.000 từ)
      │
      ▼
[4] Huấn luyện 3 mô hình trên train        (train.py)
      │
      ▼
[5] Đánh giá trên test                     (evaluate.py)
      │
      ▼
[6] Dự đoán email mới                      (predict.py)
```

**Ý tưởng một câu:** máy không đọc được chữ → ta đổi mỗi email thành một dãy số (TF-IDF) → để thuật toán học xem dãy số kiểu nào là spam → rồi kiểm tra trên email nó chưa từng thấy.



## 3. Cấu trúc thư mục 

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
│   │   ├── logger.py           # ghi log vào logs/pipeline.log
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
└── logs/                       # log pipeline, tự tạo khi chạy script
    ├── .gitkeep
    └── pipeline.log            # thời gian hoàn thành mỗi bước (prepare/train/evaluate)
```

**Log (`logs/`):** thư mục này tự tạo khi chạy `scripts/*` hoặc `demo.ipynb`. Mỗi khi xử lý dữ liệu / train / đánh giá xong sẽ ghi một dòng kèm thời gian hoàn thành vào `logs/pipeline.log` (xem `src/utils/logger.py`, chỉ dùng thư viện chuẩn `logging`).




## 4. Từng bước chi tiết

### 4.1 Đọc dữ liệu — `utils/data_loader.py`
- **Làm gì:** đọc file CSV, đổi nhãn về đúng 0/1.
- **Vì sao:** nhãn gốc có thể viết là `spam/ham/1/0`, cần thống nhất. Nhãn lạ thì báo lỗi ngay, tránh học sai âm thầm.
- **Dữ liệu thật:** 5.728 email; 4.360 không spam, 1.368 spam (spam khoảng 24%, tức **lệch lớp**).

### 4.2 Chia train/test — `utils/split.py`
- **Làm gì:** trộn ngẫu nhiên rồi chia 80% để học (train), 20% để thi (test).
- **`seed=42`:** cố định cách trộn để chạy lại ra đúng kết quả cũ.
- **`stratify=True`:** giữ tỉ lệ spam ở cả hai tập (test có 24,84% spam). Nếu không, test có thể ngẫu nhiên ít spam và điểm bị lệch.
- **Quan trọng:** email trùng được **loại trước khi chia** (5.728 → 5.495). Nếu để trùng, cùng một email có thể nằm ở cả train và test, mô hình chỉ cần "nhớ" là được điểm cao. Đây gọi là **rò rỉ dữ liệu (data leakage)**.

### 4.3 Làm sạch — `preprocessing/cleaner.py`
- **Làm gì:** bỏ thẻ HTML, URL, khoảng trắng thừa; đổi chữ thường.
- **Vì sao:** để "FREE", "Free", "free" được coi là cùng một từ, và rác như thẻ HTML không làm nhiễu.
- **Đánh đổi:** chuyển chữ thường làm mất tín hiệu viết IN HOA; bỏ dấu câu làm mất `!!!`.

### 4.4 Tách từ — `preprocessing/tokenizer.py`
- **Làm gì:** cắt email thành danh sách từ, bỏ **stop words** (the, is, and…) và từ quá ngắn.
- **Vì sao:** stop words xuất hiện ở cả spam lẫn không spam nên không giúp phân biệt, chỉ làm vector dài thêm.

### 4.5 TF-IDF — `features/tfidf.py` (phần quan trọng nhất)
- **Làm gì:** biến mỗi email thành một vector số (5.000 chiều, mỗi chiều ứng với một từ).
- **TF (term frequency):** từ xuất hiện càng nhiều trong email → điểm càng cao.
- **IDF (inverse document frequency):** từ xuất hiện trong càng ít email → điểm càng cao (từ "đặc trưng"). Công thức: `idf = ln((1+N)/(1+df)) + 1`.
  - Phần `1+` trong ngoặc để tránh chia cho 0.
  - Phần `+1` ngoài để IDF thấp nhất là 1 chứ không về 0.
  - Dữ liệu thật: IDF từ 1,0 đến 6,99; từ có IDF thấp nhất là `subject`, `please`, `enron`.
- **Điểm = TF × IDF**, rồi **chuẩn hóa L2** (để email dài và ngắn có độ lớn vector bằng nhau).
- **`max_features=5000`, `min_df=2`:** chỉ giữ 5.000 từ phổ biến nhất và bỏ từ chỉ xuất hiện trong dưới 2 email (thường là lỗi gõ, không khái quát được).
- **`fit` / `transform`:**
  - `fit` = học từ vựng và IDF, **chỉ trên tập train**.
  - `transform` = biến chữ thành số theo bảng đã học, dùng cho cả train và test.
  - Nếu fit cả trên test là rò rỉ dữ liệu.
- **Từ lạ (không có trong 5.000 từ):** bị bỏ qua.
- **Hệ quả:** các số trong vector rất nhỏ, nên các mô hình dùng gradient phải đặt learning rate lớn.

### 4.6 Lớp cha — `models/base.py`
- **Làm gì:** quy ước chung cho mọi mô hình: `fit`, `predict`, `predict_proba`, `save`, `load`.
- **Vì sao:** ba mô hình dùng cùng một cách gọi, nên `train.py` và `evaluate.py` dùng chung được, thêm mô hình mới rất dễ.

### 4.7 Naive Bayes — `models/naive_bayes.py`
- **Ý tưởng:** dựa trên xác suất. Hỏi: "email có những từ này thì giống kiểu email spam hay không spam hơn?"
- **Học:** đếm mỗi từ xuất hiện bao nhiêu lần ở spam, bao nhiêu lần ở không spam.
- **Dự đoán:** `log P(lớp) + Σ (độ đậm của từ × log P(từ | lớp))`, lớp nào điểm cao hơn thì thắng.
  - Prior thật: không spam 0,751, spam 0,249.
- **Vì sao dùng log:** nhân hàng trăm xác suất nhỏ sẽ tràn về 0 (underflow); log biến phép nhân thành phép cộng.
- **"Naive":** giả định các từ độc lập với nhau. Sai thực tế nhưng vẫn chạy tốt với văn bản.
- **Laplace smoothing (`alpha=1`):** cộng 1 vào mọi số đếm để từ chưa từng thấy ở một lớp không làm xác suất bằng 0.
- **Lưu ý:** NB lý thuyết dùng số đếm nguyên, project đưa vào TF-IDF (số thực không âm). Vẫn chạy được nhưng là cách "mượn".

### 4.8 Logistic Regression — `models/logistic_regression.py`
- **Ý tưởng:** mỗi từ có một "trọng số". Cộng trọng số của các từ trong email thành điểm `z = w·x + b`, đưa qua **sigmoid** để ra xác suất spam từ 0 đến 1. Từ có trọng số dương lớn đẩy email về spam, âm lớn đẩy về không spam.
- **Học bằng gradient descent:** mỗi vòng (epoch): dự đoán → tính sai số → chỉnh `w`, `b` một chút theo hướng làm lỗi giảm nhanh nhất. Lặp 300 lần, learning rate = 10.
- **Hàm lỗi:** binary cross-entropy (đoán sai mà tự tin thì bị phạt rất nặng). Gradient gọn: `dw = Xᵀ(ŷ − y)/n`.
- **Ngưỡng 0,5:** xác suất từ 0,5 trở lên thì kết luận spam.
- **Đọc trọng số thật:**
  - Hướng spam: `click`, `software`, `money`, `viagra`.
  - Hướng không spam: `enron`, `vince`, `thanks`, `please`.
  - Bias `b ≈ −0,84`: khi chưa có từ nào thì nghiêng về "không spam", hợp với tỉ lệ 75/25.
- **Learning rate:** quá nhỏ thì học quá chậm (project từng đoán toàn "không spam" khi để mặc định), quá lớn thì dao động.

### 4.9 Linear SVM — `models/svm.py`
- **Ý tưởng:** tìm đường phân chia có **lề (margin) rộng nhất** giữa hai lớp. Lề rộng thì biên giới ổn định hơn, tổng quát hóa tốt hơn.
- **Nhãn đổi thành -1/+1**, dự đoán bằng dấu của `w·x + b`.
- **Hinge loss `max(0, 1 − y·f(x))`:** email đã đúng phía và cách đủ xa (margin ≥ 1) thì không bị phạt, không tham gia cập nhật. Chỉ email sai phía hoặc quá sát biên mới làm mô hình điều chỉnh.
- **Điều chuẩn L2 và tham số `C`:** C lớn thì ưu tiên phân loại đúng (dễ overfit), C nhỏ thì ưu tiên lề rộng. Project dùng C = 1.
- **Huấn luyện:** mini-batch SGD (64 mẫu mỗi lần, trộn mỗi epoch), 100 epoch, learning rate = 1.
- **Xác suất của SVM** chỉ là `sigmoid(điểm)`, chưa hiệu chuẩn nên chỉ mang tính tham khảo.

### 4.10 Đánh giá — `evaluation/metrics.py`
Dựa trên **ma trận nhầm lẫn**:

| | Đoán spam | Đoán không spam |
|---|---|---|
| **Thật là spam** | TP (bắt đúng) | FN (bỏ sót) |
| **Thật không spam** | FP (báo nhầm) | TN (đúng) |

- **Accuracy** = (TP + TN) / tất cả. Dễ gây ảo tưởng khi lệch lớp.
- **Precision** = TP / (TP + FP). Trong số bị báo spam, bao nhiêu thật sự là spam. Thấp = email thật bị chặn nhầm.
- **Recall** = TP / (TP + FN). Trong số spam thật, bắt được bao nhiêu. Thấp = spam lọt vào hộp thư.
- **F1** = trung bình điều hòa của precision và recall.



## 5. Kết quả trên tập test (1.100 mẫu, 273 spam)

| Mô hình | Accuracy | Precision | Recall | F1 | Bỏ sót (FN) | Báo nhầm (FP) |
|---|---|---|---|---|---|---|
| Naive Bayes | 0,9827 | 0,9922 | 0,9377 | 0,9642 | 17 | 2 |
| Logistic Regression | 0,9845 | 0,9848 | 0,9524 | 0,9683 | 13 | 4 |
| Linear SVM | 0,9955 | 1,0000 | 0,9817 | 0,9908 | 5 | 0 |

**Cách đọc:**
- SVM tốt nhất tổng thể (F1: 0,9908), đạt độ chính xác và độ phủ cao nhất.
- Naive Bayes ít báo nhầm nhất (2), an toàn cho email thật nhưng bỏ sót nhiều spam hơn (FN=17).
- Mặc dù điểm số chênh lệch không lớn, nhưng SVM thể hiện hiệu suất tổng thể tốt nhất trên tập test mới.

**Đổi ngưỡng cho Naive Bayes (đánh đổi precision và recall):**

| Ngưỡng | Precision | Recall |
|---|---|---|
| 0,3 | 0,946 | 0,963 |
| 0,5 | 0,992 | 0,934 |
| 0,7 | 0,996 | 0,850 |



## 6. Hạn chế của project 

1. **Thiên lệch nguồn dữ liệu:** các từ như `enron`, `vince`, `kaminski` có trọng số "không spam" rất mạnh. Mô hình học "thư có tên Enron là thật", điều đúng trong tập này nhưng không đúng với email ngoài đời. Điểm 98–99% có thể cao hơn hiệu năng thực tế.
2. **Chưa có tập validation / cross-validation:** chỉ một lần chia train/test. Nếu chỉnh siêu tham số dựa trên điểm test thì điểm test bị lạc quan.
3. **Mất tín hiệu khi làm sạch:** chữ IN HOA, dấu `!`, số, giá tiền.
4. **TF-IDF không hiểu thứ tự từ** ("not free" gần giống "free").
5. **Xác suất của SVM chưa hiệu chuẩn**, xác suất của NB thường quá tự tin.

**Hướng cải thiện:** thêm n-gram (cặp từ), giữ lại đặc trưng số và dấu `!`, dùng validation hoặc cross-validation, dùng dữ liệu từ nhiều nguồn.



## 7. Các file chạy (theo thứ tự)

1. `prepare_data.py` — dữ liệu thô → làm sạch → tách từ → loại trùng → chia train/test → lưu `data/processed/`.
2. `train.py` — fit TF-IDF trên train → huấn luyện NB, LR, SVM → lưu vào `saved_models/`.
3. `evaluate.py` — nạp mô hình, đánh giá trên test → ghi `reports/`.
4. `predict.py` — nhập email mới → tiền xử lý giống hệt khi train → TF-IDF đã lưu → in nhãn.

Mỗi bước `prepare_data` / `train` / `evaluate` tự ghi một dòng log kèm thời gian hoàn thành vào **`logs/pipeline.log`** (xem `src/utils/logger.py`).

`train.py` chạy được mà không cần truyền tham số: `python -m scripts.train` sẽ train cả 3 mô hình với bộ tham số đã chọn sẵn trong `PRESETS` (nb `--alpha 1.0`; lr `--lr 10 --epochs 300`; svm `--C 1.0 --lr 1 --epochs 100`). Vẫn có thể truyền `--model` + các cờ để train riêng lẻ hoặc ghi đè từng tham số.

**Điểm cần nhớ:** email mới phải đi qua **đúng cùng** các bước làm sạch, tách từ và TF-IDF đã lưu, nếu không vector sẽ khác lúc huấn luyện và dự đoán sai.

**Định dạng lưu:** `tfidf.json` (từ vựng + IDF); `nb.npz` (log prior + log xác suất từ); `lr.npz` và `svm.npz` (trọng số + bias).


## 8. Thuật toán sử dụng

Tóm tắt các thuật toán cốt lõi trong project (chi tiết từng thành phần ở phần 4):

- **TF-IDF** — `features/tfidf.py`: biến mỗi email thành vector số. Công thức `idf = ln((1+N)/(1+df)) + 1`, điểm = TF × IDF, rồi chuẩn hóa L2. Giới hạn `max_features=5000`, `min_df=2`. `fit` chỉ trên train, `transform` dùng cho cả train và test.
- **Naive Bayes** — `models/naive_bayes.py`: Multinomial Naive Bayes, dự đoán bằng `log P(lớp) + Σ log P(từ | lớp)`, Laplace smoothing `alpha=1`, dùng log để tránh underflow khi nhân nhiều xác suất nhỏ.
- **Logistic Regression** — `models/logistic_regression.py`: gradient descent, hàm lỗi binary cross-entropy, gradient `dw = Xᵀ(ŷ − y)/n`, 300 epoch, learning rate = 10, ngưỡng dự đoán 0,5.
- **Linear SVM** — `models/svm.py`: hinge loss `max(0, 1 − y·f(x))`, chuẩn hóa L2, tham số `C = 1`, mini-batch SGD (batch 64, 100 epoch, learning rate = 1), nhãn đổi thành -1/+1.
- **Đánh giá** — `evaluation/metrics.py`: ma trận nhầm lẫn (TP, TN, FP, FN), tính accuracy, precision, recall, F1.




