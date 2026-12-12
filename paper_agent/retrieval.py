"""BM25 retrieval over page-tagged chunks, so chat can use any part of a long paper."""
import math
import re
from collections import Counter
from dataclasses import dataclass

STOPWORDS = frozenset("""
    a an and are as at be by can did do does for from has have how i in is it its of on or
    paper that the their there they this to was were what when where which who why will with you
""".split())  # noqa: SIM905


@dataclass(frozen=True)
class Chunk:
    page: int  # 1-based
    text: str


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


def chunk_pages(pages: list[str], size: int = 180, overlap: int = 40) -> list[Chunk]:
    """Split each page into overlapping word windows. Chunks never cross pages, so page numbers stay exact."""
    if not 0 <= overlap < size:
        raise ValueError("overlap must be at least 0 and smaller than size")
    chunks = []
    for number, page in enumerate(pages, start=1):
        words = page.split()
        for start in range(0, len(words), size - overlap):
            chunks.append(Chunk(number, " ".join(words[start:start + size])))
            if start + size >= len(words):
                break
    return chunks


class BM25Index:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks, self.k1, self.b = chunks, k1, b
        self.counts = [Counter(tokenize(c.text)) for c in chunks]
        self.lengths = [sum(c.values()) for c in self.counts]
        self.avg_length = (sum(self.lengths) / len(chunks) if chunks else 0) or 1
        doc_freq = Counter(term for counts in self.counts for term in counts)
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - df + 0.5) / (df + 0.5)) for t, df in doc_freq.items()}

    def search(self, query: str, k: int = 6) -> list[Chunk]:
        """Return up to k chunks that share a term with the query, best first."""
        terms = set(tokenize(query))
        scored = []
        for i, counts in enumerate(self.counts):
            norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_length)
            score = sum(self.idf[t] * counts[t] * (self.k1 + 1) / (counts[t] + norm) for t in terms if t in counts)
            if score > 0:
                scored.append((-score, i))
        return [self.chunks[i] for _, i in sorted(scored)[:k]]


def format_chunks(chunks: list[Chunk]) -> str:
    return "\n\n".join(f"[p. {c.page}] {c.text}" for c in chunks)


def unsupported_citations(answer: str, chunks: list[Chunk]) -> list[int]:
    """Pages the answer cites that were not in the passages the model was given."""
    cited = set()
    for group in re.findall(r"\[pp?\.\s*([^\]]+)\]", answer):
        cited.update(int(n) for n in re.findall(r"\d+", group))
    return sorted(cited - {c.page for c in chunks})
