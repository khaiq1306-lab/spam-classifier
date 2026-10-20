"""Trích xuất đặc trưng văn bản (TF-IDF tự cài đặt).

Ví dụ:
    from src.features import TfidfVectorizer

    X = TfidfVectorizer(max_features=5000, min_df=2).fit_transform(token_lists)
"""

from .tfidf import TfidfVectorizer

__all__ = ["TfidfVectorizer"]
