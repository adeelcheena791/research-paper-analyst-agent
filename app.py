"""
Research Paper Analyst Agent
----------------------------
Upload an AI / ML / software research paper (PDF). The agent:
  1. Extracts text from the PDF
  2. Plans what to look for (problem, method, results, limitations)
  3. Extracts a strict, grounded breakdown (no hallucination allowed)
  4. Self-checks its own breakdown against the source text
  5. Finds a potential research gap / angle you could write a paper on
  6. Lets you chat with an assistant that only talks about THIS paper,
     and will re-explain anything more simply if you're confused.
"""

import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor

import fitz  # PyMuPDF
import requests
import streamlit as st

# --------------------------------------------------------------------------
# CONFIG
# --------------------------------------------------------------------------

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"

AUTO_FREE_MODEL = "openrouter/free"

FALLBACK_MODELS = [
    AUTO_FREE_MODEL,
    "meta-llama/llama-3.3-70b:free",
    "deepseek/deepseek-r1-distill:free",
    "openai/gpt-oss-20b:free",
]

MAX_CHARS = 40000       # context budget for the main breakdown steps
CHAT_CONTEXT_CHARS = 25000  # larger budget for chat replies — accuracy over raw speed


@st.cache_data(ttl=1800)
def fetch_live_free_models() -> list:
    """Ask OpenRouter live which models are free right now, so the list never goes stale."""
    try:
        resp = requests.get(OPENROUTER_MODELS_URL, timeout=15)
        resp.raise_for_status()
        data = resp.json().get("data", [])
        free = []
        for m in data:
            pricing = m.get("pricing", {})
            try:
                if float(pricing.get("prompt", "1")) == 0 and float(pricing.get("completion", "1")) == 0:
                    free.append(m["id"])
            except (TypeError, ValueError):
                continue
        free = sorted(set(free))
        if free:
            return [AUTO_FREE_MODEL] + [m for m in free if m != AUTO_FREE_MODEL]
    except Exception:
        pass
    return FALLBACK_MODELS


# --------------------------------------------------------------------------
# PDF + TEXT HELPERS
# --------------------------------------------------------------------------

def extract_text_from_pdf(file_bytes: bytes) -> str:
    try:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        text = "".join(page.get_text() for page in doc)
        doc.close()
        return text.strip()
    except Exception as e:
        raise RuntimeError(f"Could not read this PDF: {e}")


def truncate_for_context(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    head = text[: int(max_chars * 0.7)]
    tail = text[-int(max_chars * 0.3):]
    return head + "\n\n[... middle of paper omitted for length ...]\n\n" + tail


# --------------------------------------------------------------------------
# MODEL CALL (with fallback chain across free models)
# --------------------------------------------------------------------------

def _call_single_model(api_key: str, model: str, system_prompt: str, user_prompt: str,
                        timeout: int = 60, temperature: float = 0.2) -> str:
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
    }
    resp = requests.post(headers=headers, url=OPENROUTER_URL, json=payload, timeout=timeout)
    if resp.status_code != 200:
        raise RuntimeError(f"status {resp.status_code}: {resp.text[:300]}")
    return resp.json()["choices"][0]["message"]["content"]


def call_openrouter(api_key: str, model_chain: list, system_prompt: str, user_prompt: str,
                     max_retries_per_model: int = 2, timeout: int = 60, temperature: float = 0.2) -> tuple:
    last_error = None
    for model in model_chain:
        for attempt in range(1, max_retries_per_model + 1):
            try:
                result = _call_single_model(api_key, model, system_prompt, user_prompt, timeout, temperature)
                return result, model
            except Exception as e:
                last_error = f"[{model}] {e}"
                if "404" in str(e) or "400" in str(e):
                    break
                time.sleep(1.2 * attempt)
    raise RuntimeError(f"All models in the fallback chain failed. Last error: {last_error}")


def extract_json(raw: str) -> dict:
    cleaned = raw.strip()
    cleaned = re.sub(r"^```json", "", cleaned, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"^```", "", cleaned).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()
    try:
        return json.loads(cleaned)
    except Exception:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise ValueError("Model did not return valid JSON:\n" + raw[:500])


# --------------------------------------------------------------------------
# PROMPTS
# --------------------------------------------------------------------------

EXTRACTION_SYSTEM_PROMPT = """You are a strict, careful research paper analyst.

RULES:
- Use ONLY information explicitly present in the paper text given to you.
- NEVER invent facts, numbers, method names, or results not in the text.
- If a section isn't clearly stated, say "Not clearly stated in the provided text."
- Write in plain, simple English. Explain any technical term briefly.
- Rephrase in your own words, don't copy long sentences verbatim.
- Output ONLY valid JSON, no markdown fences, no text outside the JSON.

Return JSON with exactly these keys:
{
  "title": "paper title if identifiable, else 'Unknown'",
  "problem": "1-3 plain-English sentences on what problem this paper addresses",
  "method": "1-3 plain-English sentences on what they actually did",
  "results": "1-3 plain-English sentences on what they found",
  "limitations": "1-3 plain-English sentences on what the paper admits is unsolved or limited",
  "evidence_notes": "briefly note which part of the text each section came from"
}"""

SELF_CHECK_SYSTEM_PROMPT = """You are a strict fact-checker reviewing another AI's summary of a
research paper against the ORIGINAL paper text.

RULES:
- Flag anything in the draft NOT supported by the original text.
- Flag anything important the draft missed.
- If accurate and complete, say so plainly — don't invent problems.
- Output ONLY valid JSON, no markdown fences.

Return JSON with exactly these keys:
{
  "verdict": "accurate" or "needs_correction",
  "issues_found": "specific issues, or 'None' if accurate",
  "corrected_summary": "corrected plain-English text if needed, else 'No correction needed'"
}"""

GAP_FINDER_SYSTEM_PROMPT = """You are a research strategist helping someone find a promising angle
for their OWN future paper, based on ONE paper they just read.

RULES:
- Base your answer ONLY on the limitations, assumptions, or future-work mentioned in this paper.
- Do NOT invent a direction unrelated to what the paper actually says is unsolved.
- Be concrete: name the specific assumption or untested condition.
- If there's genuinely no clear opening, say so honestly.
- Output ONLY valid JSON, no markdown fences.

Return JSON with exactly these keys:
{
  "has_opportunity": true or false,
  "gap_description": "the specific unsolved piece, in plain English",
  "potential_angle": "concrete suggestion for a new paper, or 'None'"
}"""

CHAT_SYSTEM_PROMPT_TEMPLATE = """You are a careful research assistant helping someone understand ONE
specific paper. Answer ONLY using the paper context given below — never invent facts about the paper.

RULES:
- Before answering, check: is this actually supported by the paper context below? If not, say
  "The paper doesn't clearly cover that" instead of guessing or making something up.
- Always explain in plain, simple English. Avoid unexplained jargon.
- If the user says they don't understand, or asks you to simplify, re-explain your last point
  using a simpler analogy or everyday example — don't just repeat the same words.
- Keep answers focused and not too long unless the user asks for detail.
- You may briefly use general background knowledge to explain a concept the paper assumes
  the reader knows, but clearly separate that from what the paper itself says, and always keep
  the discussion grounded in what THIS paper actually states.
- Do not exaggerate the paper's claims or results beyond what it actually reports.

PAPER CONTEXT (breakdown + excerpt of original text):
{context}
"""


# --------------------------------------------------------------------------
# ANALYSIS PIPELINE (parallelized for speed)
# --------------------------------------------------------------------------

def run_full_analysis(api_key: str, model_chain: list, paper_text: str, trace: list) -> dict:
    """
    Step 2 (extraction) must run first since steps 3 and 4 depend on it.
    But steps 3 (self-check) and 4 (gap-finder) are independent of each
    other, so they run IN PARALLEL — this is the main speed fix, cutting
    roughly a third of the total wait time.
    """
    trace.append(("Step 1: Planning", "Decided to extract: problem, method, results, limitations."))

    trace.append(("Step 2: Extracting breakdown", "Sending paper text with strict grounding rules..."))
    extraction_raw, used_model = call_openrouter(
        api_key, model_chain, EXTRACTION_SYSTEM_PROMPT, f"PAPER TEXT:\n\n{paper_text}"
    )
    breakdown = extract_json(extraction_raw)
    trace.append((f"Step 2 result (model: {used_model})", breakdown))

    draft_summary_text = json.dumps({
        "problem": breakdown.get("problem"),
        "method": breakdown.get("method"),
        "results": breakdown.get("results"),
        "limitations": breakdown.get("limitations"),
    }, indent=2)

    trace.append(("Step 3 + 4: Running in parallel", "Self-check and gap-finding don't depend on each "
                                                       "other, so both run at the same time to save time."))

    with ThreadPoolExecutor(max_workers=2) as executor:
        check_future = executor.submit(
            call_openrouter, api_key, model_chain, SELF_CHECK_SYSTEM_PROMPT,
            f"ORIGINAL TEXT:\n\n{paper_text}\n\nDRAFT SUMMARY:\n\n{draft_summary_text}"
        )
        gap_future = executor.submit(
            call_openrouter, api_key, model_chain, GAP_FINDER_SYSTEM_PROMPT,
            f"PAPER TEXT:\n\n{paper_text}\n\nKNOWN LIMITATIONS:\n{breakdown.get('limitations')}"
        )
        check_raw, check_model = check_future.result()
        gap_raw, gap_model = gap_future.result()

    check_result = extract_json(check_raw)
    trace.append((f"Step 3 result (model: {check_model})", check_result))

    gap = extract_json(gap_raw)
    trace.append((f"Step 4 result (model: {gap_model})", gap))

    if check_result.get("verdict") == "needs_correction" and check_result.get("corrected_summary") not in (None, "No correction needed"):
        trace.append(("Step 3b: Applying correction", "Self-check found issues — using corrected summary."))
        breakdown["_correction_note"] = check_result.get("issues_found")
        breakdown["_corrected_summary"] = check_result.get("corrected_summary")

    return {"breakdown": breakdown, "self_check": check_result, "gap": gap}


def build_chat_context(breakdown: dict, paper_text: str) -> str:
    excerpt = truncate_for_context(paper_text, CHAT_CONTEXT_CHARS)
    return (
        f"Title: {breakdown.get('title')}\n"
        f"Problem: {breakdown.get('problem')}\n"
        f"Method: {breakdown.get('method')}\n"
        f"Results: {breakdown.get('results')}\n"
        f"Limitations: {breakdown.get('limitations')}\n\n"
        f"--- Excerpt of original paper text ---\n{excerpt}"
    )


# --------------------------------------------------------------------------
# STYLING
# --------------------------------------------------------------------------

CUSTOM_CSS = """
<style>
.hero {
    padding: 1.6rem 1.8rem;
    border-radius: 16px;
    background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%);
    margin-bottom: 1.4rem;
}
.hero h1 { color: #ffffff; margin: 0; font-size: 1.7rem; }
.hero p { color: #f1f0ff; margin: 0.3rem 0 0 0; font-size: 0.95rem; }

.info-card {
    background: #ffffff;
    border: 1px solid #e2e5ec;
    border-left: 5px solid #7c3aed;
    border-radius: 10px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.9rem;
    box-shadow: 0 1px 3px rgba(0,0,0,0.06);
}
.info-card h4 { margin: 0 0 0.4rem 0; color: #111827; font-size: 1.02rem; }
.info-card p { margin: 0; color: #374151; font-size: 0.95rem; line-height: 1.55; }

.card-problem { border-left-color: #4f46e5; }
.card-method { border-left-color: #7c3aed; }
.card-results { border-left-color: #16a34a; }
.card-limitations { border-left-color: #d97706; }
.card-gap { border-left-color: #db2777; }

.verdict-good {
    background: #f0fdf4; border: 1px solid #86efac; border-radius: 10px;
    padding: 0.8rem 1rem; color: #166534; font-size: 0.93rem;
}
.verdict-fixed {
    background: #fffbeb; border: 1px solid #fcd34d; border-radius: 10px;
    padding: 0.8rem 1rem; color: #92400e; font-size: 0.93rem;
}
.section-label {
    font-size: 1.1rem; font-weight: 700; color: #111827;
    margin: 1.6rem 0 0.6rem 0; padding-top: 0.6rem; border-top: 1px solid #e5e7eb;
}
</style>
"""


# --------------------------------------------------------------------------
# STREAMLIT APP
# --------------------------------------------------------------------------

st.set_page_config(page_title="Research Paper Analyst", page_icon="📄", layout="wide")
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

st.markdown(
    """<div class="hero">
        <h1>📄 Research Paper Analyst Agent</h1>
        <p>Upload a paper → get a plain-English breakdown, a fact-checked summary, a potential
        research angle, and a chatbot that explains anything you're stuck on.</p>
    </div>""",
    unsafe_allow_html=True,
)

if "analyses" not in st.session_state:
    st.session_state.analyses = {}  # file_hash -> result dict (avoids recomputing on rerun)
if "chat_history" not in st.session_state:
    st.session_state.chat_history = {}  # file_hash -> list of {role, content}

with st.sidebar:
    st.header("⚙️ Settings")
    api_key = st.text_input("OpenRouter API key", type="password",
                             help="Your existing OpenRouter key. Never stored.")

    live_models = fetch_live_free_models()
    st.caption(f"✅ {len(live_models)} free models available right now.")
    model_choice = st.selectbox("Model", live_models, index=0,
                                 help="'openrouter/free' auto-picks a working free model for you.")
    custom_model = st.text_input("Or custom OpenRouter model name (optional)")

    primary = custom_model.strip() if custom_model.strip() else model_choice
    model_chain = [primary]
    for m in [AUTO_FREE_MODEL] + live_models:
        if m not in model_chain:
            model_chain.append(m)
    model_chain = model_chain[:4]

    st.markdown("---")
    st.markdown(
        "**Speed note:** self-check and gap-finding now run *in parallel*, "
        "cutting total wait time by roughly a third. Free models can still be "
        "slow under load — that's OpenRouter's rate limits, not this app."
    )

uploaded_file = st.file_uploader("Upload a paper (PDF)", type=["pdf"])

if uploaded_file and not api_key:
    st.warning("Enter your OpenRouter API key in the sidebar to run the analysis.")

if uploaded_file and api_key:
    file_bytes = uploaded_file.read()
    file_hash = hashlib.md5(file_bytes).hexdigest()

    already_done = file_hash in st.session_state.analyses
    run_clicked = st.button("Analyze this paper" if not already_done else "Re-analyze this paper",
                             type="primary")

    if run_clicked:
        trace = []
        try:
            with st.status("Reading PDF...", expanded=True) as status:
                raw_text = extract_text_from_pdf(file_bytes)
                if not raw_text or len(raw_text) < 200:
                    status.update(label="Could not extract enough text from this PDF.", state="error")
                    st.error("This PDF doesn't seem to contain extractable text (may be scanned images). "
                             "Try a different PDF, or OCR it first.")
                    st.stop()

                paper_text = truncate_for_context(raw_text, MAX_CHARS)
                status.update(label=f"Extracted {len(raw_text):,} characters. Running the agent "
                                     f"(steps 3+4 in parallel)...", state="running")
                result = run_full_analysis(api_key.strip(), model_chain, paper_text, trace)
                result["paper_text"] = paper_text
                result["trace"] = trace
                status.update(label="Done!", state="complete")

            st.session_state.analyses[file_hash] = result
            st.session_state.chat_history[file_hash] = []

        except Exception as e:
            st.error(f"Something went wrong: {e}")
            st.info("The app already tried several free models automatically. This usually means "
                     "your API key is invalid, or OpenRouter's free tier is temporarily overloaded — "
                     "wait a minute and try again.")
            st.stop()

    if file_hash in st.session_state.analyses:
        result = st.session_state.analyses[file_hash]
        breakdown, check_result, gap = result["breakdown"], result["self_check"], result["gap"]

        st.markdown(f"### {breakdown.get('title', 'Unknown Title')}")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f'<div class="info-card card-problem"><h4>🎯 Problem</h4><p>{breakdown.get("problem","—")}</p></div>', unsafe_allow_html=True)
            st.markdown(f'<div class="info-card card-method"><h4>🔧 Method</h4><p>{breakdown.get("method","—")}</p></div>', unsafe_allow_html=True)
        with col2:
            st.markdown(f'<div class="info-card card-results"><h4>📊 Results</h4><p>{breakdown.get("results","—")}</p></div>', unsafe_allow_html=True)
            st.markdown(f'<div class="info-card card-limitations"><h4>⚠️ Limitations</h4><p>{breakdown.get("limitations","—")}</p></div>', unsafe_allow_html=True)

        if "_corrected_summary" in breakdown:
            st.markdown(f'<div class="verdict-fixed">🔧 <b>Self-check found and fixed an issue:</b> {breakdown.get("_correction_note")}<br><br><b>Corrected:</b> {breakdown.get("_corrected_summary")}</div>', unsafe_allow_html=True)
        else:
            if check_result.get("verdict") == "accurate":
                st.markdown('<div class="verdict-good">✅ Self-check passed — breakdown matches the original text.</div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        if gap.get("has_opportunity"):
            st.markdown(
                f'<div class="info-card card-gap"><h4>💡 Potential Research Angle</h4>'
                f'<p><b>Gap:</b> {gap.get("gap_description")}</p>'
                f'<p><b>Possible angle:</b> {gap.get("potential_angle")}</p></div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown('<div class="info-card card-gap"><h4>💡 Potential Research Angle</h4>'
                         '<p>No clear opening found in this paper\'s stated limitations.</p></div>',
                         unsafe_allow_html=True)

        with st.expander("🧠 See the full reasoning trace (what the agent did, step by step)"):
            for step_name, step_content in result["trace"]:
                st.markdown(f"**{step_name}**")
                if isinstance(step_content, dict):
                    st.json(step_content)
                else:
                    st.write(step_content)
                st.markdown("---")

        st.markdown('<div class="section-label">💬 Ask about this paper</div>', unsafe_allow_html=True)
        st.caption("Ask anything about this paper. If an answer doesn't make sense, just say "
                   "\"I don't understand\" or \"explain simpler\" and it'll re-explain.")

        history = st.session_state.chat_history.setdefault(file_hash, [])

        chat_container = st.container()
        with chat_container:
            for msg in history:
                with st.chat_message(msg["role"]):
                    st.write(msg["content"])

        quick_col1, quick_col2 = st.columns(2)
        quick_simplify = quick_col1.button("🔎 Explain the method simpler")
        quick_why = quick_col2.button("❓ Why does this matter?")

        user_msg = st.chat_input("Ask a question about this paper...")

        if quick_simplify:
            user_msg = "Can you explain the method in a much simpler way, like to a beginner?"
        if quick_why:
            user_msg = "Why does this paper's result actually matter in the real world?"

        if user_msg:
            history.append({"role": "user", "content": user_msg})
            with chat_container:
                with st.chat_message("user"):
                    st.write(user_msg)

                context = build_chat_context(breakdown, result["paper_text"])
                system_prompt = CHAT_SYSTEM_PROMPT_TEMPLATE.format(context=context)
                convo_text = "\n".join(f'{m["role"]}: {m["content"]}' for m in history[-8:])

                with st.chat_message("assistant"):
                    with st.spinner("Thinking..."):
                        try:
                            reply, used_model = call_openrouter(
                                api_key.strip(), model_chain, system_prompt, convo_text,
                                max_retries_per_model=2, temperature=0.15
                            )
                        except Exception as e:
                            reply = f"Sorry, I couldn't get a response right now ({e}). Try again in a moment."
                    st.write(reply)
            history.append({"role": "assistant", "content": reply})

else:
    st.info("Upload a PDF and enter your OpenRouter API key to get started.")
