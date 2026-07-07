# 📄 Research Paper Analyst Agent

An AI agent that reads a research paper, gives you a **fact-checked, plain-English breakdown**, flags a **potential research gap** you could build your own paper on, and lets you **chat with it** about anything you don't understand.

Built because I was reading dozens of AI/ML papers to find a topic for my own paper — this is the tool I wished existed.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red)
![License](https://img.shields.io/badge/License-MIT-green)

---

## ✨ What it does

Upload a PDF. The agent:

1. **Extracts** the text from the paper
2. **Plans** what to look for — problem, method, results, limitations
3. **Extracts a grounded breakdown** — strictly instructed to say *"not clearly stated"* instead of guessing, so it never invents facts
4. **Self-checks** its own breakdown against the original text, and corrects itself if it finds an unsupported claim
5. **Finds a potential research gap** — a concrete angle for your own paper, based only on what the paper itself admits is unsolved
6. **Answers follow-up questions** in a chat box below the breakdown — grounded in the paper, and happy to re-explain things more simply if you're stuck

Every analysis step is logged in a visible **reasoning trace**, so it's never a black box.

---

## 🧠 Why this is more than "paste into ChatGPT"

| Concern | How this project handles it |
|---|---|
| Hallucinated facts | Strict grounding prompt — the model must say what it can't find rather than guess |
| Unverified summaries | A second, independent model call fact-checks the first summary against the source text |
| Vague "future research" ideas | The gap-finder is evidence-based — it only points to limitations the paper itself states |
| Free-model slugs going stale | Model list is fetched **live** from OpenRouter, plus an automatic fallback chain if one model is down |
| Slow response times | Independent steps (self-check + gap-finding) run **in parallel**, cutting total wait time by ~30% |
| "Black box" AI output | Full reasoning trace shown, so every step is visible and inspectable |

---

## 🖥️ Screenshots

*(Add a screenshot of the breakdown view and the chat view here once you have one — this is one of the highest-impact things you can add to this README.)*

---

## 🛠️ Tech stack

- **Python** — core logic
- **Streamlit** — web interface
- **PyMuPDF (fitz)** — PDF text extraction
- **OpenRouter API** — LLM access (works with free-tier models, no cost to run)
- **requests** — API calls with retry + automatic model fallback

---

## 🚀 Getting started

### 1. Clone the repo
```bash
git clone https://github.com/adeelcheena791/research-paper-analyst-agent.git
cd research-paper-analyst-agent
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run it
```bash
streamlit run app.py
```

### 4. Use it
- Paste your **OpenRouter API key** in the sidebar (get one free at [openrouter.ai](https://openrouter.ai))
- Leave the model as `openrouter/free` (auto-picks a working free model) or choose another
- Upload a PDF and click **Analyze this paper**
- Once it's done, scroll down to ask the chatbot follow-up questions

No API costs — everything here runs on OpenRouter's free-tier models.

---

## 🏗️ Architecture

```
PDF upload
   │
   ▼
Extract text (PyMuPDF)
   │
   ▼
Step 1 — Plan what to extract
   │
   ▼
Step 2 — Extract breakdown (strict, grounded prompt) ──▶ JSON
   │
   ├──────────────┬───────────────────────┐
   ▼              ▼                       │
Step 3          Step 4                    │  (run in parallel —
Self-check      Gap-finder                │   independent of each other)
   │              │                       │
   └──────┬───────┘                       │
          ▼                               │
   Corrected breakdown ◀───────────────────┘
          │
          ▼
  Display breakdown + reasoning trace
          │
          ▼
  Chat tab — grounded Q&A about this paper
```

---

## ⚠️ Known limitations (by design, for v1)

- Works best on **AI/ML/software/CS papers** — other fields are supported, but the free LLMs know that domain less deeply, so explanations may be less precise.
- Handles **one paper at a time**. Comparing multiple papers to find cross-paper research gaps is a planned Phase 2.
- **Scanned/image-only PDFs** won't extract text (no OCR yet) — you'll get a clear error instead of a silent failure.
- Very long papers are truncated to fit free-model context limits (keeps the start and end of the paper, since that's usually where the problem statement and conclusion live).
- Free-tier models can be rate-limited or slow under heavy load — this is an OpenRouter constraint, not a bug in the app.

---

## 🗺️ Roadmap

- [ ] **Phase 2** — Save every analyzed paper to a lightweight database so they accumulate over time
- [ ] **Phase 3** — Compare across all saved papers to find gaps, contradictions, and repeated "future work" themes
- [ ] **Phase 4** — Drafting assistant: help write a problem statement and related-work section from your paper library
- [ ] OCR support for scanned PDFs
- [ ] Export breakdown as Markdown/PDF

---

## 🤝 Contributing

This is a personal learning project, but suggestions and PRs are welcome — open an issue if you spot a bug or have an idea.

## 📜 License

MIT — free to use, modify, and build on.
