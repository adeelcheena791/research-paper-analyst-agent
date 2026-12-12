"""PDF reading and deterministic quote checking. No LLM calls here."""
import io
import re
import unicodedata

from pypdf import PdfReader


def extract_pages(file_bytes: bytes) -> list[str]:
    """Return the text of each page, in order."""
    try:
        return [page.extract_text().strip() for page in PdfReader(io.BytesIO(file_bytes)).pages]
    except Exception as e:
        raise RuntimeError(f"Could not read this PDF: {e}") from e


def truncate_for_context(text: str, max_chars: int) -> str:
    """Keep the start and end of a long paper, where the claims and limitations usually are."""
    if len(text) <= max_chars:
        return text
    head = text[: int(max_chars * 0.7)]
    tail = text[-int(max_chars * 0.3):]
    return head + "\n\n[... middle of paper omitted for length ...]\n\n" + tail


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"-\s*\n\s*", "", text)  # words hyphenated across lines
    return re.sub(r"[\W_]+", "", text)


def find_quote(quote: str, pages: list[str], min_chars: int = 15) -> int | None:
    """Return the 1-based page containing the quote, ignoring case, spacing and punctuation.

    Very short quotes are rejected because they match almost anywhere.
    """
    needle = _normalize(quote or "")
    if len(needle) < min_chars:
        return None
    for number, page in enumerate(pages, start=1):
        if needle in _normalize(page):
            return number
    return None
