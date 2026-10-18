"""
tokenizer.py - Tách văn bản thành các token và pipeline tiền xử lý hoàn chỉnh.

Chỉ dùng thư viện chuẩn của Python.

Ví dụ:
    from src.preprocessing.tokenizer import Tokenizer, preprocess_corpus

    tok = Tokenizer(stopwords="en")
    tok.tokenize("This is NOT a good product!!!")
    # -> ['not', 'good', 'product']

    # Dùng cho TF-IDF (Người 3): trả về list[str], mỗi phần tử là 1 văn bản sạch
    docs = preprocess_corpus(raw_texts, stopwords="en")
"""
import re
from typing import Callable, Iterable, List, Optional, Sequence, Set, Union

from .cleaner import TextCleaner

TOKEN_RE = re.compile(r"\w+", re.UNICODE)

# Cố ý KHÔNG đưa các từ phủ định (not, no, never / không, chưa, chẳng...) vào danh sách
# stopword, vì chúng thay đổi nghĩa của câu (rất quan trọng khi phân loại cảm xúc).
STOPWORDS_EN = frozenset("""
a about above after again all am an and any are as at be because been before being
below between both but by can did do does doing down during each few for from further
had has have having he her here hers herself him himself his how i if in into is it
its itself just me more most my myself of off on once only or other our ours ourselves
out over own same she should so some such than that the their theirs them themselves
then there these they this those through to too under until up very was we were what
when where which while who whom why will with you your yours yourself yourselves
""".split())

STOPWORDS_VI = frozenset("""
và của là có trong cho được một những các này đã với để khi ở thì mà như cũng
rất đang sẽ từ tại về bởi nên vì nhưng hay hoặc nếu thế đó đây kia ấy nào
ra vào lên xuống lại còn bị do theo trên dưới sau trước
""".split())
STOPWORDS: Set[str] = set(STOPWORDS_EN)
_BUILTIN_STOPWORDS = {
    "en": STOPWORDS_EN,
    "vi": STOPWORDS_VI,
    "en+vi": STOPWORDS_EN | STOPWORDS_VI,
}


def get_stopwords(spec: Union[None, str, Iterable[str]]) -> Set[str]:
    """Nhận None / 'en' / 'vi' / 'en+vi' / tập từ tùy chọn và trả về set."""
    if spec is None:
        return set()
    if isinstance(spec, str):
        if spec not in _BUILTIN_STOPWORDS:
            raise ValueError(
                f"stopwords='{spec}' không hợp lệ. Chọn một trong "
                f"{list(_BUILTIN_STOPWORDS)} hoặc truyền vào một tập từ."
            )
        return set(_BUILTIN_STOPWORDS[spec])
    return set(spec)


class Tokenizer:
    """
    Tách văn bản thành danh sách token.

    Tham số
    -------
    stopwords        : None | 'en' | 'vi' | 'en+vi' | tập từ tự chọn
    min_token_length : bỏ token ngắn hơn giá trị này (mặc định 2)
    ngram_range      : (1, 1) = unigram; (1, 2) = unigram + bigram...
    cleaner          : đối tượng TextCleaner; mặc định dùng cấu hình chuẩn.
                       Truyền False nếu văn bản đã được làm sạch từ trước.
    word_segmenter   : hàm tùy chọn str -> list[str] để tách từ ghép tiếng Việt
                       (ví dụ bọc pyvi / underthesea). Mặc định tách theo khoảng trắng.
    """

    def __init__(
        self,
        stopwords: Union[None, str, Iterable[str]] = None,
        min_token_length: int = 2,
        ngram_range: Sequence[int] = (1, 1),
        cleaner: Union[TextCleaner, bool, None] = None,
        word_segmenter: Optional[Callable[[str], List[str]]] = None,
    ):
        lo, hi = ngram_range
        if lo < 1 or hi < lo:
            raise ValueError("ngram_range phải có dạng (min_n, max_n) với 1 <= min_n <= max_n")

        self.stopwords = get_stopwords(stopwords)
        self.min_token_length = min_token_length
        self.ngram_range = (lo, hi)
        self.word_segmenter = word_segmenter
        if cleaner is False:
            self.cleaner = None
        else:
            self.cleaner = cleaner if cleaner else TextCleaner()

    def tokenize(self, text) -> List[str]:
        """Tách một văn bản thành danh sách token."""
        if self.cleaner is not None:
            text = self.cleaner.clean(text)
        elif not isinstance(text, str):
            text = "" if text is None else str(text)

        if self.word_segmenter is not None:
            tokens = list(self.word_segmenter(text))
        else:
            tokens = TOKEN_RE.findall(text)

        tokens = [
            t for t in tokens
            if len(t) >= self.min_token_length and t not in self.stopwords
        ]
        return self._make_ngrams(tokens)

    def _make_ngrams(self, tokens: List[str]) -> List[str]:
        lo, hi = self.ngram_range
        if (lo, hi) == (1, 1):
            return tokens
        out: List[str] = []
        for n in range(lo, hi + 1):
            if n == 1:
                out.extend(tokens)
            else:
                out.extend(" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1))
        return out

    def tokenize_batch(self, texts: Iterable) -> List[List[str]]:
        """Tách một danh sách văn bản -> list các list token."""
        return [self.tokenize(t) for t in texts]

    @staticmethod
    def detokenize(tokens: Iterable[str]) -> str:
        """Ghép token lại thành chuỗi (đầu vào cho TfidfVectorizer tự cài)."""
        return " ".join(tokens)

    __call__ = tokenize


_DEFAULT_TOKENIZERS = {}


def tokenize(text, remove_stopwords: bool = True, **kwargs) -> List[str]:
    """Chữ ký theo đặc tả: tokenize(text, remove_stopwords=True) -> list[str].

    Truyền thêm kwargs (stopwords=..., ngram_range=...) thì dùng Tokenizer riêng như cũ.
    """
    if kwargs:
        kwargs.setdefault("stopwords", STOPWORDS if remove_stopwords else None)
        return Tokenizer(**kwargs).tokenize(text)
    key = bool(remove_stopwords)
    if key not in _DEFAULT_TOKENIZERS:  # dùng lại một Tokenizer, không tạo mới cho từng email
        _DEFAULT_TOKENIZERS[key] = Tokenizer(stopwords=STOPWORDS if key else None)
    return _DEFAULT_TOKENIZERS[key].tokenize(text)

def preprocess_corpus(
    texts: Iterable,
    return_tokens: bool = False,
    **tokenizer_kwargs,
) -> Union[List[str], List[List[str]]]:
    """
    Pipeline đầy đủ: làm sạch -> tách từ -> (ghép lại thành chuỗi).

    return_tokens=False (mặc định): trả về list[str], mỗi phần tử là văn bản đã
                                    tiền xử lý, các token cách nhau bởi khoảng trắng.
                                    Dùng trực tiếp cho TF-IDF.
    return_tokens=True            : trả về list[list[str]].
    """
    tok = Tokenizer(**tokenizer_kwargs)
    token_lists = tok.tokenize_batch(texts)
    if return_tokens:
        return token_lists
    return [tok.detokenize(tokens) for tokens in token_lists]
