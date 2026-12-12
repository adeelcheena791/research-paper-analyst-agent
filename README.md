# Research Paper Analyst Agent

[![tests](https://github.com/adeelcheena791/research-paper-analyst-agent/actions/workflows/tests.yml/badge.svg)](https://github.com/adeelcheena791/research-paper-analyst-agent/actions/workflows/tests.yml)

Upload a research paper and get a plain-English breakdown with **quotes checked and highlighted in the PDF**, a possible **research gap**, and a **chat that cites page numbers**.

**[Open the live app](https://research-paper-analyst-agent.onrender.com)**. It runs on a free plan, so the first visit can take about a minute.

I built it while reading dozens of AI papers to find a topic for my own.

## What it does

1. **Extracts** the problem, method, results and limitations, each with a supporting quote
2. **Checks every quote in code.** A found quote is highlighted on its page. If it is not in the PDF, the app says so
3. **Reviews its own summary** with a second LLM call that looks for unsupported claims
4. **Suggests a research gap** based on limitations the paper states
5. **Answers questions** from passages retrieved from the whole paper, with page citations

## Architecture

```
PDF -> text per page -+-> extract breakdown (LLM) -> check quotes against PDF (no LLM)
                      |            |
                      |            +-> self-check (LLM)  \  run in parallel
                      |            +-> find gap (LLM)    /
                      |
                      +-> page-tagged chunks -> BM25 index -> top 6 passages -> chat answer [p. N]
                                                                                    |
                                                              cited pages are checked against those passages
```

## Design decisions

| Problem | Approach |
|---|---|
| A model can invent evidence | Quotes are matched against the PDF text in code, not by another model |
| Long papers do not fit in a chat prompt | BM25 retrieves relevant passages from any page |
| Chat answers are hard to verify | Answers cite pages, and citations outside the retrieved passages are flagged |
| Free models are slow, busy or return broken JSON | Try the next model on failure, or start it alongside after 15 seconds and use the first good reply |
| One visitor could use up the free AI quota | Requests are limited per visitor |
| PDF text is untrusted | Replies are added to the page as text, never as HTML, and the chat prompt treats paper text as data |

BM25 was chosen over embeddings because it needs no model download, vector database or second API, and technical terms in papers often match exactly.

## Run it

```bash
git clone https://github.com/adeelcheena791/research-paper-analyst-agent.git
cd research-paper-analyst-agent
pip install -r requirements.txt
uvicorn main:app --reload
```

Open http://localhost:8000. It works without an API key by using free models through [Kilo](https://kilo.ai), which usually take one to two minutes per paper.

For another AI service, set these environment variables. The free Kilo models stay as a backup.

| Variable | Use |
|---|---|
| `GEMINI_API_KEY` | Use Google Gemini first. Create a key at [aistudio.google.com](https://aistudio.google.com/apikey) |
| `LLM_BASE_URL`, `LLM_MODELS`, `LLM_API_KEY` | Use any OpenAI-compatible service first. `LLM_MODELS` is a comma-separated list |
| `REQUESTS_PER_MINUTE` | Limit per visitor, 12 by default |

Uploaded papers are kept in memory only, and the last 20 are remembered until the server restarts. Their text is sent to the AI service, which may keep a copy, so do not upload confidential work.

## Deploy

`render.yaml` describes a free [Render](https://render.com) web service. The free plan sleeps when idle, so the first visit can take about a minute.

## Tests

```bash
pip install pytest httpx
python -m pytest -q
```

The LLM is faked, so tests need no key or network. They cover the API from upload to chat with a generated PDF.

## Project structure

```
main.py                    FastAPI server: upload, analysis stream, chat
web/                       interface in plain HTML, CSS and JavaScript, with pdf.js
paper_agent/document.py    PDF text and quote checking
paper_agent/retrieval.py   chunking, BM25, citation checking
paper_agent/llm.py         AI client with fallback between models
paper_agent/pipeline.py    the agent's steps
paper_agent/prompts.py     system prompts
tests/                     automated tests
```

## Limitations

- A found quote proves the text exists in the paper, not that the summary interprets it correctly
- The breakdown step reads the first 28,000 and last 12,000 characters of papers longer than 40,000. Chat searches everything
- BM25 matches words, so a question phrased very differently from the paper may miss the right passage
- Scanned PDFs need OCR first
- Summary and answer quality have not been measured on a benchmark yet

## Roadmap

- [ ] Small labelled question set to measure retrieval and answer quality
- [ ] Compare BM25 with embedding and hybrid retrieval
- [ ] Find gaps across several papers

## License

MIT
