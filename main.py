"""Web API and static site. Run with: uvicorn main:app --reload"""
import hashlib
import json
import logging
import os
import queue
import threading
import time
from collections import OrderedDict, defaultdict, deque
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from paper_agent.document import extract_pages
from paper_agent.llm import LLMError
from paper_agent.pipeline import analyze, answer_question
from paper_agent.retrieval import BM25Index, chunk_pages

MAX_PDF_BYTES = 15 * 1024 * 1024
MAX_PAGES = 150
MAX_PAPERS = 20  # papers are kept in memory only, oldest dropped first
REQUESTS_PER_MINUTE = int(os.environ.get("REQUESTS_PER_MINUTE", "12"))
HEARTBEAT_SECONDS = 10
BUSY = "The free AI models are busy. Try again in a minute."

log = logging.getLogger("paper_analyst")
app = FastAPI(title="Research Paper Analyst", docs_url="/api/docs", openapi_url="/api/openapi.json")
papers: OrderedDict[str, dict] = OrderedDict()
hits: dict[str, deque] = defaultdict(deque)
lock = threading.Lock()


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=8000)


class ChatRequest(BaseModel):
    summary: str = Field(default="", max_length=8000)
    history: list[Message] = Field(min_length=1, max_length=20)


def limit_rate(request: Request) -> None:
    """Protect the shared free AI quota from one busy visitor."""
    visitor = request.headers.get("x-forwarded-for", "").split(",")[0].strip() or request.client.host
    now = time.monotonic()
    with lock:
        if len(hits) > 5000:
            hits.clear()
        recent = hits[visitor]
        while recent and now - recent[0] > 60:
            recent.popleft()
        if len(recent) >= REQUESTS_PER_MINUTE:
            raise HTTPException(429, "Too many requests. Wait a minute and try again.")
        recent.append(now)


def get_paper(paper_id: str) -> dict:
    with lock:
        if paper_id not in papers:
            raise HTTPException(404, "This paper is no longer in memory. Upload it again.")
        papers.move_to_end(paper_id)
        return papers[paper_id]


def load_paper(body: bytes) -> dict:
    pages = extract_pages(body)
    if len(pages) > MAX_PAGES:
        raise HTTPException(413, f"This PDF has {len(pages)} pages. The limit is {MAX_PAGES}.")
    if sum(map(len, pages)) < 200:
        raise HTTPException(422, "No readable text found. If this is a scanned PDF, run OCR on it first.")
    return {"pages": pages, "index": BM25Index(chunk_pages(pages))}


@app.middleware("http")
async def check_for_updates(request: Request, call_next):
    """Make browsers revalidate files, so visitors never run an old script after a deploy."""
    response = await call_next(request)
    response.headers.setdefault("Cache-Control", "no-cache")
    return response


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/papers")
async def upload(request: Request):
    limit_rate(request)
    body = bytearray()
    async for part in request.stream():
        body += part
        if len(body) > MAX_PDF_BYTES:
            raise HTTPException(413, "This PDF is larger than 15 MB.")
    if b"%PDF-" not in body[:1024]:
        raise HTTPException(415, "This file is not a PDF.")
    paper_id = hashlib.sha256(body).hexdigest()
    with lock:
        paper = papers.get(paper_id)
    if not paper:
        try:
            paper = await run_in_threadpool(load_paper, bytes(body))
        except RuntimeError as e:
            raise HTTPException(422, "This PDF could not be read. It may be damaged or password-protected.") from e
        with lock:
            papers[paper_id] = paper
            while len(papers) > MAX_PAPERS:
                papers.popitem(last=False)
    return {"id": paper_id, "pages": len(paper["pages"])}


@app.post("/api/papers/{paper_id}/analyze")
def analyze_paper(paper_id: str, request: Request):
    """Stream one JSON object per line: breakdown, check, gap, then done or error.

    "working" lines in between only keep the connection open.
    """
    limit_rate(request)
    pages = get_paper(paper_id)["pages"]

    events: queue.Queue[dict] = queue.Queue()

    def work():
        try:
            for event in analyze(pages):
                events.put(event)
            events.put({"step": "done"})
        except LLMError as e:
            log.warning("analysis failed: %s", e)
            events.put({"step": "error", "message": BUSY})
        except Exception:
            log.exception("analysis crashed")
            events.put({"step": "error", "message": "The analysis stopped unexpectedly. Try again."})

    def stream():
        threading.Thread(target=work, daemon=True).start()
        while True:
            try:
                event = events.get(timeout=HEARTBEAT_SECONDS)
            except queue.Empty:
                # Some networks close a connection that stays silent for a minute.
                event = {"step": "working"}
            yield json.dumps(event) + "\n"
            if event["step"] in ("done", "error"):
                return

    return StreamingResponse(stream(), media_type="application/x-ndjson", headers={"X-Accel-Buffering": "no"})


@app.post("/api/papers/{paper_id}/chat")
def chat(paper_id: str, body: ChatRequest, request: Request):
    limit_rate(request)
    if body.history[-1].role != "user":
        raise HTTPException(422, "The last message must be a question.")
    index = get_paper(paper_id)["index"]
    try:
        return answer_question(index, body.summary, [m.model_dump() for m in body.history])
    except LLMError as e:
        log.warning("chat failed: %s", e)
        raise HTTPException(503, BUSY) from e


app.mount("/", StaticFiles(directory=Path(__file__).parent / "web", html=True), name="web")
