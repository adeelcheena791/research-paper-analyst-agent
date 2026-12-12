"""The agent: extract, verify quotes, self-check, find a gap, and answer questions."""
import json
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor

from . import prompts
from .document import find_quote, truncate_for_context
from .llm import call_llm, parse_json_object
from .retrieval import BM25Index, format_chunks, unsupported_citations

MAX_CHARS = 40_000
SECTIONS = ("problem", "method", "results", "limitations")


def parse_breakdown(raw: str) -> dict:
    data = parse_json_object(raw)
    missing = [s for s in SECTIONS if not isinstance(data.get(s), str) or not data[s].strip()]
    if missing:
        raise ValueError(f"missing sections: {', '.join(missing)}")
    return data


def _ask(system, user, parse=parse_json_object):
    return call_llm([{"role": "system", "content": system}, {"role": "user", "content": user}], parse=parse)


def verify_evidence(breakdown: dict, pages: list[str]) -> dict:
    """Look up each supporting quote in the PDF text. This check does not use an LLM."""
    quotes = breakdown.get("evidence")
    quotes = quotes if isinstance(quotes, dict) else {}
    evidence = {}
    for section in SECTIONS:
        quote = quotes.get(section)
        quote = quote.strip() if isinstance(quote, str) else ""
        evidence[section] = {"quote": quote, "page": find_quote(quote, pages)}
    return evidence


def analyze(pages: list[str]) -> Iterator[dict]:
    """Yield each result as soon as it is ready, so the interface can show progress."""
    paper = truncate_for_context("\n\n".join(pages), MAX_CHARS)
    breakdown, model = _ask(prompts.EXTRACTION_SYSTEM_PROMPT, f"PAPER TEXT:\n\n{paper}", parse_breakdown)
    yield {"step": "breakdown", "model": model, "data": {
        "title": str(breakdown.get("title") or "Untitled paper"),
        **{s: breakdown[s] for s in SECTIONS},
        "evidence": verify_evidence(breakdown, pages),
    }}

    draft = json.dumps({s: breakdown[s] for s in SECTIONS}, indent=2, ensure_ascii=False)
    # Self-check and gap-finding do not depend on each other, so run them together.
    with ThreadPoolExecutor(max_workers=2) as pool:
        check = pool.submit(_ask, prompts.SELF_CHECK_SYSTEM_PROMPT,
                            f"ORIGINAL TEXT:\n\n{paper}\n\nDRAFT SUMMARY:\n\n{draft}")
        gap = pool.submit(_ask, prompts.GAP_FINDER_SYSTEM_PROMPT,
                          f"PAPER TEXT:\n\n{paper}\n\nKNOWN LIMITATIONS:\n{breakdown['limitations']}")
        data, model = check.result()
        yield {"step": "check", "model": model, "data": data}
        data, model = gap.result()
        yield {"step": "gap", "model": model, "data": data}


def answer_question(index: BM25Index, summary: str, history: list[dict], k: int = 6) -> dict:
    """Answer the last user message in `history` from passages retrieved from the whole paper."""
    # Include the previous question so follow-ups like "explain that simpler" still retrieve well.
    questions = [m["content"] for m in history if m["role"] == "user"][-2:]
    chunks = index.search(" ".join(questions), k)
    passages = format_chunks(chunks) or "(no matching passages)"
    context = f"Summary:\n{summary}\n\n--- Retrieved passages ---\n{passages}"
    messages = [{"role": "system", "content": prompts.CHAT_SYSTEM_PROMPT + context}]
    messages += [{"role": m["role"], "content": m["content"]} for m in history[-8:]]
    text, model = call_llm(messages, temperature=0.15)
    return {
        "content": text,
        "model": model,
        "pages": sorted({c.page for c in chunks}),
        "bad_citations": unsupported_citations(text, chunks),
    }
