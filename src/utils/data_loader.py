"""Đọc CSV, chuẩn hóa nhãn về 0/1."""
import csv

# Email có thể rất dài (~44k ký tự), mặc định của csv (131072) chưa chắc đủ.
csv.field_size_limit(10**9)

LABEL_COLUMNS = ("spam", "label", "class")
TEXT_COLUMNS = ("text", "message", "email", "body")

LABEL_MAP = {
    "spam": 1,
    "1": 1,
    "ham": 0,
    "not spam": 0,
    "0": 0,
}


def _find_column(header: list[str], candidates: tuple[str, ...]) -> int | None:
    """Trả về chỉ số cột đầu tiên (theo thứ tự trong header) có tên thuộc candidates."""
    for i, name in enumerate(header):
        if name in candidates:
            return i
    return None


def _normalize_label(raw: str) -> int | None:
    """Đổi nhãn chuỗi sang 0/1; trả về None nếu không nhận ra."""
    key = " ".join(raw.lower().split())  # gộp khoảng trắng thừa, vd "Not  Spam"
    return LABEL_MAP.get(key)


def load_csv(path):
    """Đọc CSV, trả về (texts: list[str], labels: list[int]) với nhãn spam=1, not spam=0.

    Cột được nhận diện theo tên header (không phân biệt hoa thường), không đoán theo vị trí.
    Dòng thiếu text hoặc thiếu nhãn bị bỏ qua.
    """
    texts: list[str] = []
    labels: list[int] = []

    # newline="" để csv tự xử lý xuống dòng nằm trong trường text nhiều dòng.
    with open(path, "r", encoding="utf-8", errors="ignore", newline="") as f:
        reader = csv.reader(f)

        try:
            raw_header = next(reader)
        except StopIteration:
            raise ValueError(f"File CSV rỗng: {path}") from None

        # Bỏ BOM (nếu có) ở tên cột đầu, nếu không "text" sẽ thành "\ufefftext".
        header = [h.replace("\ufeff", "").strip().lower() for h in raw_header]

        label_col = _find_column(header, LABEL_COLUMNS)
        text_col = _find_column(header, TEXT_COLUMNS)
        if label_col is None or text_col is None:
            raise ValueError(
                f"Không nhận ra cột nhãn/văn bản. Các cột tìm thấy: {raw_header}. "
                f"Cột nhãn hợp lệ: {list(LABEL_COLUMNS)}; "
                f"cột văn bản hợp lệ: {list(TEXT_COLUMNS)}"
            )

        for row in reader:
            # Dòng ngắn hơn header thì thiếu trường -> bỏ.
            if len(row) <= max(label_col, text_col):
                continue

            text = row[text_col]
            raw_label = row[label_col].strip()
            if not text.strip() or not raw_label:
                continue

            label = _normalize_label(raw_label)
            if label is None:
                raise ValueError(
                    f"Nhãn không hợp lệ {raw_label!r} ở dòng {reader.line_num} của {path}"
                )

            texts.append(text)
            labels.append(label)

    return texts, labels