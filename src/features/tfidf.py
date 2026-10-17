"""TF-IDF tự viết (fit/transform/save/load)."""
from __future__ import annotations
 
import json
import math
from collections import Counter
 
import numpy as np
 
 
class TfidfVectorizer:
    """Vector hóa TF-IDF.
 
    Parameters
    ----------
    max_features : số từ tối đa giữ lại (ưu tiên từ có document frequency cao).
    min_df : bỏ các từ xuất hiện trong ít hơn `min_df` văn bản.
    """
 
    def __init__(self, max_features: int = 5000, min_df: int = 2) -> None:
        self.max_features = max_features
        self.min_df = min_df
        self.vocabulary_: dict[str, int] | None = None
        self.idf_: np.ndarray | None = None
 
    # ------------------------------------------------------------------ fit
    def fit(self, docs: list[list[str]]) -> "TfidfVectorizer":
        """Học vocabulary và idf từ `docs` (list các list token)."""
        n_docs = len(docs)
 
        # Document frequency: mỗi từ chỉ đếm một lần trên mỗi văn bản.
        df: Counter[str] = Counter()
        for tokens in docs:
            df.update(set(tokens))
 
        # Lọc theo min_df.
        items = [(term, d) for term, d in df.items() if d >= self.min_df]
 
        # Sắp xếp ổn định: df giảm dần, hòa thì theo thứ tự chữ cái -> tái lập được.
        items.sort(key=lambda x: (-x[1], x[0]))
        if self.max_features is not None:
            items = items[: self.max_features]
 
        self.vocabulary_ = {term: idx for idx, (term, _) in enumerate(items)}
        self.idf_ = np.array(
            [math.log((1.0 + n_docs) / (1.0 + d)) + 1.0 for _, d in items],
            dtype=np.float64,
        )
        return self
 
    # ------------------------------------------------------------ transform
    def transform(self, docs: list[list[str]]) -> np.ndarray:
        """Chuyển `docs` thành ma trận (n_docs, n_features), L2-chuẩn hóa từng dòng."""
        if self.vocabulary_ is None or self.idf_ is None:
            raise RuntimeError(
                "TfidfVectorizer chưa được fit. Hãy gọi fit() hoặc load() trước khi transform()."
            )
 
        vocab = self.vocabulary_
        n_features = len(vocab)
        X = np.zeros((len(docs), n_features), dtype=np.float64)
 
        for i, tokens in enumerate(docs):
            for term, count in Counter(tokens).items():
                j = vocab.get(term)
                if j is not None:  # từ ngoài vocabulary bị bỏ qua
                    X[i, j] = count
 
        X *= self.idf_  # tf * idf
 
        # Chuẩn hóa L2 từng dòng; dòng toàn 0 (văn bản rỗng) giữ nguyên là 0.
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        X /= norms
 
        return X.astype(np.float32)
 
    def fit_transform(self, docs: list[list[str]]) -> np.ndarray:
        """fit rồi transform trên cùng `docs`."""
        return self.fit(docs).transform(docs)
 
    # ------------------------------------------------------------ save/load
    def save(self, path: str) -> None:
        """Ghi vocabulary + idf + tham số ra file JSON."""
        if self.vocabulary_ is None or self.idf_ is None:
            raise RuntimeError("TfidfVectorizer chưa được fit, không có gì để lưu.")
 
        data = {
            "max_features": self.max_features,
            "min_df": self.min_df,
            "vocabulary": self.vocabulary_,
            "idf": self.idf_.tolist(),  # float64 -> JSON giữ nguyên chính xác
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
 
    @classmethod
    def load(cls, path: str) -> "TfidfVectorizer":
        """Khôi phục TfidfVectorizer từ file JSON do `save` tạo ra."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
 
        vec = cls(max_features=data["max_features"], min_df=data["min_df"])
        vec.vocabulary_ = {term: int(idx) for term, idx in data["vocabulary"].items()}
        vec.idf_ = np.array(data["idf"], dtype=np.float64)
        return vec

