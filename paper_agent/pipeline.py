"""The agent: extract, verify quotes, self-check, find a gap, and answer questions."""
import json
from concurrent.futures import ThreadPoolExecutor

from . import prompts
from .document import find_quote, truncate_for_context
from .llm import call_llm, parse_json_object
from .retrieval import BM25Index, Chunk, format_chunks, unsupported_citations

MAX_CHARS = 40_000
SECTIONS = ("problem", "method", "results", "limitations")


def _ask_json(api_key, models, system, user):
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    return call_llm(api_key, models, messages, parse=parse_json_object)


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


def analyze(api_key: str, models: list[str], pages: list[str]) -> dict:
    paper = truncate_for_context("\n\n".join(pages), MAX_CHARS)
    trace = []

    breakdown, model = _ask_json(api_key, models, prompts.EXTRACTION_SYSTEM_PROMPT, f"PAPER TEXT:\n\n{paper}")
    trace.append((f"1. Extract breakdown ({model})", breakdown))

    evidence = verify_evidence(breakdown, pages)
    trace.append(("2. Look up supporting quotes in the PDF (no LLM)", evidence))

    draft = json.dumps({s: breakdown.get(s) for s in SECTIONS}, indent=2, ensure_ascii=False)
    # Self-check and gap-finding do not depend on each other, so run them together.
    with ThreadPoolExecutor(max_workers=2) as pool:
        check_job = pool.submit(_ask_json, api_key, models, prompts.SELF_CHECK_SYSTEM_PROMPT,
                                f"ORIGINAL TEXT:\n\n{paper}\n\nDRAFT SUMMARY:\n\n{draft}")
        gap_job = pool.submit(_ask_json, api_key, models, prompts.GAP_FINDER_SYSTEM_PROMPT,
                              f"PAPER TEXT:\n\n{paper}\n\nKNOWN LIMITATIONS:\n{breakdown.get('limitations')}")
        check, check_model = check_job.result()
        gap, gap_model = gap_job.result()
    trace.append((f"3. Self-check ({check_model})", check))
    trace.append((f"4. Find research gap ({gap_model})", gap))

    return {"breakdown": breakdown, "evidence": evidence, "self_check": check, "gap": gap, "trace": trace}


def answer_question(api_key: str, models: list[str], index: BM25Index, breakdown: dict,
                    history: list[dict], k: int = 6) -> dict:
    """Answer the last user message in `history` from passages retrieved from the whole paper."""
    # Include the previous question so follow-ups like "explain that simpler" still retrieve well.
    questions = [m["content"] for m in history if m["role"] == "user"][-2:]
    chunks: list[Chunk] = index.search(" ".join(questions), k)
    summary = "\n".join(f"{s.title()}: {breakdown.get(s)}" for s in ("title", *SECTIONS))
    context = f"{summary}\n\n--- Retrieved passages ---\n{format_chunks(chunks) or '(no matching passages)'}"
    messages = [{"role": "system", "content": prompts.CHAT_SYSTEM_PROMPT + context}]
    messages += [{"role": m["role"], "content": m["content"]} for m in history[-8:]]
    text, _ = call_llm(api_key, models, messages, temperature=0.15)
    return {
        "content": text,
        "pages": sorted({c.page for c in chunks}),
        "bad_citations": unsupported_citations(text, chunks),
    }
