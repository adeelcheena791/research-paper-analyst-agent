# Research Paper Analyst Agent

[![tests](https://github.com/adeelcheena791/research-paper-analyst-agent/actions/workflows/tests.yml/badge.svg)](https://github.com/adeelcheena791/research-paper-analyst-agent/actions/workflows/tests.yml)

Upload a research paper and get a plain-English breakdown with **quotes checked against the PDF**, a possible **research gap**, and a **chat that cites page numbers**.

I built it while reading dozens of AI papers to find a topic for my own.

## What it does

1. **Extracts** the problem, method, results and limitations, each with a supporting quote
2. **Checks every quote in code.** If the quote is not in the PDF, the app says so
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
| Free models return broken JSON or disappear | Retry, then move to the next model. A rejected API key stops at once |
| PDF text is untrusted | Model output is escaped before display, and the chat prompt treats paper text as data |

BM25 was chosen over embeddings because it needs no model download, vector database or second API, and technical terms in papers often match exactly.

## Run it

```bash
git clone https://github.com/adeelcheena791/research-paper-analyst-agent.git
cd research-paper-analyst-agent
pip install -r requirements.txt
streamlit run app.py
```

Paste an [OpenRouter](https://openrouter.ai) API key in the sidebar, upload a PDF and click **Analyze this paper**. The default setting uses free models.

## Tests

```bash
pip install pytest
python -m pytest -q
```

The LLM is faked, so tests need no key or network. They include a full run of the interface with a generated PDF.

## Project structure

```
app.py                     Streamlit interface
paper_agent/document.py    PDF text and quote checking
paper_agent/retrieval.py   chunking, BM25, citation checking
paper_agent/llm.py         OpenRouter client, retries, fallback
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
