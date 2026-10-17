"""
cleaner.py - Làm sạch văn bản thô trước khi tách từ / trích xuất TF-IDF.

Chỉ dùng thư viện chuẩn của Python (re, html, unicodedata).
Hỗ trợ cả tiếng Anh lẫn tiếng Việt (giữ nguyên dấu nếu strip_accents=False).

Ví dụ:
    from src.preprocessing.cleaner import TextCleaner, clean_text

    cleaner = TextCleaner()
    cleaner.clean("Xem ngay <b>ưu đãi</b> tại https://abc.com !!! Gọi 0901234567")
    # -> "xem ngay ưu đãi tại gọi"
"""
import html
import re
import unicodedata
from typing import Iterable, List

# Các mẫu regex biên dịch sẵn để chạy nhanh hơn
URL_RE = re.compile(r"(?:https?://|ftp://|www\.)\S+", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
HTML_TAG_RE = re.compile(r"<[^>]+>")
NUMBER_RE = re.compile(r"\d+")
APOSTROPHE_RE = re.compile(r"['’`]")           # don't -> dont
NON_WORD_RE = re.compile(r"[^\w\s]|_", re.UNICODE)  # dấu câu, ký hiệu, gạch dưới
WHITESPACE_RE = re.compile(r"\s+")


def _to_str(text) -> str:
    """Chuyển mọi đầu vào về chuỗi. None / NaN -> chuỗi rỗng."""
    if text is None:
        return ""
    if isinstance(text, float) and text != text:   # NaN
        return ""
    return text if isinstance(text, str) else str(text)


def strip_accents(text: str) -> str:
    """Bỏ dấu tiếng Việt: 'Hà Nội đẹp' -> 'Ha Noi dep'."""
    text = text.replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFD", text)
    no_marks = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return unicodedata.normalize("NFC", no_marks)


class TextCleaner:
    """
    Bộ làm sạch văn bản có thể bật/tắt từng bước.

    Tham số
    -------
    lowercase          : chuyển về chữ thường
    remove_html        : bỏ thẻ HTML và giải mã ký tự như &amp;
    remove_urls        : bỏ đường dẫn http(s)://, www.
    remove_emails      : bỏ địa chỉ email
    remove_numbers     : bỏ chữ số (số điện thoại, giá tiền...)
    remove_punctuation : thay dấu câu và ký hiệu bằng khoảng trắng
    remove_accents     : bỏ dấu tiếng Việt (mặc định False vì thường nên giữ dấu)
    """

    def __init__(
        self,
        lowercase: bool = True,
        remove_html: bool = True,
        remove_urls: bool = True,
        remove_emails: bool = True,
        remove_numbers: bool = True,
        remove_punctuation: bool = True,
        remove_accents: bool = False,
    ):
        self.lowercase = lowercase
        self.remove_html = remove_html
        self.remove_urls = remove_urls
        self.remove_emails = remove_emails
        self.remove_numbers = remove_numbers
        self.remove_punctuation = remove_punctuation
        self.remove_accents = remove_accents

    def clean(self, text) -> str:
        """Làm sạch một văn bản, trả về chuỗi đã sạch."""
        text = _to_str(text)
        if not text:
            return ""

        # Chuẩn hóa Unicode (quan trọng với tiếng Việt: dấu dựng sẵn vs dấu tổ hợp)
        text = unicodedata.normalize("NFC", text)

        if self.remove_html:
            text = html.unescape(text)
            text = HTML_TAG_RE.sub(" ", text)
        if self.remove_urls:
            text = URL_RE.sub(" ", text)
        if self.remove_emails:
            text = EMAIL_RE.sub(" ", text)
        if self.lowercase:
            text = text.lower()
        if self.remove_accents:
            text = strip_accents(text)
        if self.remove_numbers:
            text = NUMBER_RE.sub(" ", text)
        if self.remove_punctuation:
            text = APOSTROPHE_RE.sub("", text)
            text = NON_WORD_RE.sub(" ", text)

        return WHITESPACE_RE.sub(" ", text).strip()

    def clean_batch(self, texts: Iterable) -> List[str]:
        """Làm sạch một danh sách văn bản."""
        return [self.clean(t) for t in texts]

    __call__ = clean


def clean_text(text, **kwargs) -> str:
    """Hàm tiện ích: clean_text("Hello!!!", remove_numbers=False)."""
    return TextCleaner(**kwargs).clean(text)


def clean_corpus(texts: Iterable, **kwargs) -> List[str]:
    """Hàm tiện ích: làm sạch cả danh sách văn bản."""
    return TextCleaner(**kwargs).clean_batch(texts)
