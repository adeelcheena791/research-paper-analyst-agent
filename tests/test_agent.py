"""All LLM calls are faked: these tests need no API key or network."""
import json

import pytest

from paper_agent import llm, pipeline
from paper_agent.document import extract_pages, find_quote, truncate_for_context
from paper_agent.retrieval import BM25Index, chunk_pages, unsupported_citations

PAGES = [
    "We study why large retrieval models forget rare entities during training.",
    "Our method adds a replay buffer that stores difficult negative examples.",
    "The ablation used a batch size of 512 on eight accelerators for three days.",
    "A limitation is that we only evaluate on English language question answering.",
]
BREAKDOWN = {
    "title": "Replay", "problem": "Models forget.", "method": "Replay.", "results": "Better.", "limitations": "English.",
    "evidence": {
        "problem": "large retrieval models forget rare entities",
        "method": "adds a replay buffer that stores difficult",
        "results": "improves accuracy by forty percent overall",
        "limitations": "",
    },
}


def make_pdf(pages):
    """Build a small valid PDF with one line of text per page."""
    n = len(pages)
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(n))
    objects = ["<< /Type /Catalog /Pages 2 0 R >>", f"<< /Type /Pages /Kids [{kids}] /Count {n} >>",
               "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    for i, text in enumerate(pages):
        stream = f"BT /F1 9 Tf 50 720 Td ({text}) Tj ET"
        objects.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                       f"/Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>")
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    body, offsets = "%PDF-1.4\n", []
    for number, obj in enumerate(objects, start=1):
        offsets.append(len(body))
        body += f"{number} 0 obj\n{obj}\nendobj\n"
    table = "".join(f"{offset:010d} 00000 n \n" for offset in offsets)
    size = len(objects) + 1
    return (f"{body}xref\n0 {size}\n0000000000 65535 f \n{table}"
            f"trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{len(body)}\n%%EOF").encode()


def test_pdf_pages_keep_their_order():
    pages = extract_pages(make_pdf(PAGES))
    assert len(pages) == 4 and "replay buffer" in pages[1]


def test_broken_pdf_gives_clear_error():
    with pytest.raises(RuntimeError, match="Could not read"):
        extract_pages(b"not a pdf")


def test_find_quote_ignores_layout_but_not_wording():
    pages = ["Intro.", "We propose retrieval-\naugmented   Generation, for  science."]
    assert find_quote("retrieval-augmented generation for science", pages) == 2
    assert find_quote("retrieval-augmented generation for medicine", pages) is None
    assert find_quote("we", pages) is None


def test_truncation_keeps_both_ends():
    text = "START" + "x" * 1000 + "END"
    short = truncate_for_context(text, 100)
    assert short.startswith("START") and short.endswith("END") and "omitted" in short


def test_retrieval_reaches_the_middle_of_the_paper():
    index = BM25Index(chunk_pages(PAGES))
    assert index.search("What batch size was used?", k=1)[0].page == 3
    assert index.search("zebra", k=3) == []
    assert BM25Index([]).search("anything") == []


def test_chunks_cover_every_word_and_overlap():
    words = [f"w{i}" for i in range(50)]
    chunks = chunk_pages([" ".join(words)], size=20, overlap=5)
    assert {w for c in chunks for w in c.text.split()} == set(words)
    assert chunks[0].text.split()[-5:] == chunks[1].text.split()[:5]


def test_citations_outside_retrieved_pages_are_flagged():
    chunks = chunk_pages(PAGES)[:2]
    assert unsupported_citations("Yes [p. 1]. Also [pp. 2, 9].", chunks) == [9]


@pytest.mark.parametrize("raw", ['{"a": 1}', '```json\n{"a": 1}\n```', 'Here {you} go: {"a": 1} done }'])
def test_parse_json_object(raw):
    assert llm.parse_json_object(raw) == {"a": 1}


def fake_calls(monkeypatch, outcomes):
    seen = []

    def call(api_key, model, messages, temperature, timeout):
        seen.append(model)
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(llm, "_call_once", call)
    return seen


def test_missing_model_is_skipped_and_bad_json_is_retried(monkeypatch):
    seen = fake_calls(monkeypatch, [llm.LLMError("gone", 404), "not json", '{"ok": true}'])
    result = llm.call_llm("k", ["a", "b"], [], parse=llm.parse_json_object, sleep=lambda s: None)
    assert result == ({"ok": True}, "b") and seen == ["a", "b", "b"]


def test_bad_api_key_stops_at_once(monkeypatch):
    seen = fake_calls(monkeypatch, [llm.LLMError("no", 401)])
    with pytest.raises(llm.LLMError, match="API key"):
        llm.call_llm("k", ["a", "b"], [], sleep=lambda s: None)
    assert seen == ["a"]


def fake_agent(api_key, model, messages, temperature, timeout):
    system = messages[0]["content"]
    if system.startswith("You are a strict, careful"):
        return json.dumps(BREAKDOWN)
    if system.startswith("You are a strict fact-checker"):
        return '{"verdict": "accurate", "issues_found": "None"}'
    if system.startswith("You are a research strategist"):
        return '{"has_opportunity": true, "gap_description": "<b>Other</b> languages", "potential_angle": "Test Urdu"}'
    assert "[p. 3]" in system
    return "They used a batch size of 512 [p. 3]."


def test_analysis_verifies_real_quotes_and_rejects_invented_ones(monkeypatch):
    monkeypatch.setattr(llm, "_call_once", fake_agent)
    result = pipeline.analyze("k", ["m"], PAGES)
    assert {s: e["page"] for s, e in result["evidence"].items()} == {
        "problem": 1, "method": 2, "results": None, "limitations": None}


def test_verify_evidence_survives_malformed_output():
    assert pipeline.verify_evidence({"evidence": "oops"}, PAGES)["problem"]["page"] is None


def test_chat_answers_from_retrieved_pages(monkeypatch):
    monkeypatch.setattr(llm, "_call_once", fake_agent)
    reply = pipeline.answer_question("k", ["m"], BM25Index(chunk_pages(PAGES)), BREAKDOWN,
                                     [{"role": "user", "content": "What batch size was used?"}])
    assert 3 in reply["pages"] and reply["bad_citations"] == []


def test_app_end_to_end(monkeypatch):
    """Run the real interface with a real PDF and a fake model."""
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(llm, "_call_once", fake_agent)
    monkeypatch.setattr(llm, "list_free_models", lambda: [llm.AUTO_FREE_MODEL])
    app = AppTest.from_file("../app.py", default_timeout=30).run()
    assert not app.exception
    if not hasattr(app, "file_uploader"):
        pytest.skip("this Streamlit version cannot simulate uploads")
    app.sidebar.text_input[0].set_value("k")
    app.file_uploader[0].upload("paper.pdf", make_pdf(PAGES), "application/pdf").run()
    app.button[0].click().run()
    page = " ".join(m.value for m in app.markdown)
    assert not app.exception and "Quote found on p. 1" in page and "&lt;b&gt;Other" in page
    app.chat_input[0].set_value("What batch size was used?").run()
    assert not app.exception and any("512 [p. 3]" in m.value for m in app.markdown)
