# 📄 Research Paper Analyst Agent

An agent that reads an AI / ML / software research paper (PDF) and:

1. **Plans** what to extract (problem, method, results, limitations)
2. **Extracts** a strict, grounded breakdown in plain English — no hallucinated facts
3. **Self-checks** its own breakdown against the original text and corrects itself if needed
4. **Find a potential research gap** — a concrete angle you could use as a starting point for your own paper
5. **Chat about the paper** — ask follow-up questions, request simpler explanations, in a dedicated chat tab

Every analysis step is logged in a visible **reasoning trace**, so you can see exactly what the agent did and why — not just a final answer.

## What's new in this version

- **~30% faster**: the self-check and gap-finding steps are independent of each other, so they now run *in parallel* instead of one after another.
- **Paper chatbot**: a dedicated tab where you can ask anything about the uploaded paper. It only answers from the paper's content, and will re-explain more simply if you say you're confused.
- **Redesigned interface**: tabbed layout (Breakdown / Chat / Reasoning trace), styled cards, and a cleaner visual theme.
- **Re-analyze without losing your place**: results are cached per file in the session, so switching tabs doesn't re-run the analysis.

## Why this is more than "paste into ChatGPT"

- **Grounded extraction**: the model is instructed to use only what's explicitly in the text, and to say "not clearly stated" rather than guess.
- **Self-verification pass**: a second, independent model call fact-checks the first summary against the source text and flags/corrects unsupported claims.
- **Gap-finding is evidence-based**: the "potential research angle" is derived only from the paper's own stated limitations/future work — the agent is told not to invent unrelated directions.
- **Low temperature (0.2)**: tuned for accuracy over creative writing.
- **Retries with backoff**: API calls retry automatically on transient failures instead of crashing the app.

## Setup

```bash
pip install -r requirements.txt
```

## Run locally

```bash
streamlit run app.py
```

Then open the local URL Streamlit prints (usually `http://localhost:8501`).

In the sidebar:
1. Paste your **OpenRouter API key** (the same one you use in your other projects)
2. Pick a free model (defaults work fine), or type a custom OpenRouter model name
3. Upload a PDF and click **Analyze this paper**

## Deploying (free)

1. Push this folder to a GitHub repo
2. Go to [share.streamlit.io](https://share.streamlit.io), connect the repo, set the main file to `app.py`
3. Done — you get a live URL to put in your portfolio/README

Note: don't hardcode your API key anywhere in the repo. Users (including you on the deployed version) enter it in the sidebar each session — it's never stored.

## Architecture

```
PDF upload
   │
   ▼
Extract text (PyMuPDF)
   │
   ▼
Step 1: Plan what to extract
   │
   ▼
Step 2: Extract breakdown (strict, grounded prompt) ──▶ JSON
   │
   ▼
Step 3: Self-check breakdown against original text ──▶ corrects if needed
   │
   ▼
Step 4: Find potential research gap from stated limitations
   │
   ▼
Display breakdown + reasoning trace
```

## Known limits (Phase 1 — by design)

- Handles **one paper at a time**. Comparing across multiple papers to find cross-paper gaps is Phase 2/3 of the larger project.
- Scanned/image-only PDFs won't extract text (no OCR yet) — you'll get a clear error message instead of a silent failure.
- Very long papers are truncated to keep within a safe context size for free-tier models (keeps the start and end of the paper, since abstracts/intros and conclusions carry the most relevant info).

## Roadmap (later phases)

- **Phase 2**: Save every analyzed paper to a small database so they accumulate over time
- **Phase 3**: Compare across all saved papers to find gaps, contradictions, and repeated "future work" themes
- **Phase 4**: Draft assistant — help write a problem statement and related-work section based on your paper library
