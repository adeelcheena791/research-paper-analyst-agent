"""All LLM calls are faked: these tests need no API key or network."""
import json
import threading
import time

import pytest
from fastapi.testclient import TestClient

import main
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

    def call(target, messages, temperature, timeout):
        seen.append(target)
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(llm, "_call_once", call)
    return seen


def test_busy_model_and_bad_json_fall_through_to_the_next_model(monkeypatch):
    seen = fake_calls(monkeypatch, [llm.LLMError("busy", 429), "not json", '{"ok": true}'])
    result = llm.call_llm([], targets=["a", "b", "c"], parse=llm.parse_json_object, sleep=lambda s: None)
    assert result == ({"ok": True}, "c") and seen == ["a", "b", "c"]


def test_second_round_runs_when_every_model_was_busy(monkeypatch):
    seen = fake_calls(monkeypatch, [llm.LLMError("busy", 429), llm.LLMError("busy", 429), "hello"])
    assert llm.call_llm([], targets=["a", "b"], sleep=lambda s: None) == ("hello", "a") and seen == ["a", "b", "a"]


def test_slow_model_is_overtaken_by_the_next_one(monkeypatch):
    release = threading.Event()

    def call(target, messages, temperature, timeout):
        if target == "slow":
            release.wait(5)
        return f"from {target}"

    monkeypatch.setattr(llm, "_call_once", call)
    assert llm.call_llm([], targets=["slow", "fast"], patience=0.05) == ("from fast", "fast")
    release.set()


def test_gemini_comes_first_when_a_key_is_set_and_never_shares_the_key():
    assert all(not t.api_key for t in llm.configured_targets({}))
    targets = llm.configured_targets({"GEMINI_API_KEY": "secret"})
    assert targets[0].base_url == llm.GEMINI_URL
    assert {t.base_url for t in targets if t.api_key} == {llm.GEMINI_URL}


def fake_agent(target, messages, temperature, timeout):
    system = messages[0]["content"]
    if system.startswith("You are a strict, careful"):
        return json.dumps(BREAKDOWN)
    if system.startswith("You are a strict fact-checker"):
        return '{"verdict": "accurate", "issues_found": "None"}'
    if system.startswith("You are a research strategist"):
        return '{"has_opportunity": true, "gap_description": "Other languages", "potential_angle": "Test Urdu"}'
    assert "[p. 3]" in system
    return "They used a batch size of 512 [p. 3]."


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(llm, "_call_once", fake_agent)
    main.papers.clear()
    main.hits.clear()
    return TestClient(main.app)


def test_malformed_evidence_is_treated_as_missing():
    assert pipeline.verify_evidence({"evidence": "oops"}, PAGES)["problem"]["page"] is None


def test_upload_analyze_and_chat(client):
    paper = client.post("/api/papers", content=make_pdf(PAGES)).json()
    assert paper["pages"] == 4
    events = [json.loads(line) for line in client.post(f"/api/papers/{paper['id']}/analyze").text.splitlines()]
    assert [e["step"] for e in events] == ["breakdown", "check", "gap", "done"]
    evidence = events[0]["data"]["evidence"]
    assert {s: e["page"] for s, e in evidence.items()} == {
        "problem": 1, "method": 2, "results": None, "limitations": None}
    reply = client.post(f"/api/papers/{paper['id']}/chat", json={
        "history": [{"role": "user", "content": "What batch size was used?"}]}).json()
    assert 3 in reply["pages"] and reply["bad_citations"] == []


def test_bad_uploads_are_explained(client):
    assert client.post("/api/papers", content=b"hello").status_code == 415
    assert client.post("/api/papers", content=b"%PDF-1.4 broken").status_code == 422
    assert client.post("/api/papers", content=make_pdf(["short"])).status_code == 422


def test_unknown_paper_and_ai_failure(client, monkeypatch):
    assert client.post("/api/papers/nope/analyze").status_code == 404
    paper = client.post("/api/papers", content=make_pdf(PAGES)).json()

    def fail(*args, **kwargs):
        raise llm.LLMError("secret detail")

    monkeypatch.setattr(pipeline, "call_llm", fail)
    last = client.post(f"/api/papers/{paper['id']}/analyze").text.splitlines()[-1]
    assert json.loads(last)["step"] == "error" and "secret" not in last


def test_slow_analysis_keeps_the_connection_open(client, monkeypatch):
    def slow(pages):
        time.sleep(0.1)
        yield {"step": "gap"}

    monkeypatch.setattr(main, "HEARTBEAT_SECONDS", 0.02)
    monkeypatch.setattr(main, "analyze", slow)
    paper = client.post("/api/papers", content=make_pdf(PAGES)).json()
    lines = client.post(f"/api/papers/{paper['id']}/analyze").text.splitlines()
    steps = [json.loads(line)["step"] for line in lines]
    assert steps[0] == "working" and steps[-2:] == ["gap", "done"]


def test_rate_limit(client, monkeypatch):
    monkeypatch.setattr(main, "REQUESTS_PER_MINUTE", 2)
    codes = [client.post("/api/papers/nope/analyze").status_code for _ in range(3)]
    assert codes == [404, 404, 429]


def test_site_is_served(client):
    page = client.get("/")
    assert "Research Paper Analyst" in page.text and page.headers["cache-control"] == "no-cache"
    assert client.get("/api/health").json() == {"status": "ok"}
