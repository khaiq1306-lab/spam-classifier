"""Tiền xử lý văn bản: làm sạch, tách từ, bỏ stopwords, tạo n-gram.

Ví dụ:
    from src.preprocessing import Tokenizer, preprocess_corpus

    tokens = Tokenizer(stopwords="en").tokenize("This is NOT spam!!!")
    docs = preprocess_corpus(raw_texts, stopwords="en")  # list[str] cho TF-IDF
"""

from .cleaner import TextCleaner, clean_corpus, clean_text, strip_accents
from .tokenizer import (
    STOPWORDS,
    STOPWORDS_EN,
    STOPWORDS_VI,
    Tokenizer,
    get_stopwords,
    preprocess_corpus,
    tokenize,
)

__all__ = [
    "TextCleaner",
    "clean_text",
    "clean_corpus",
    "strip_accents",
    "Tokenizer",
    "tokenize",
    "preprocess_corpus",
    "get_stopwords",
    "STOPWORDS",
    "STOPWORDS_EN",
    "STOPWORDS_VI",
]
