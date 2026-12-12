"""Streamlit interface for the Research Paper Analyst Agent."""
import hashlib
from html import escape

import streamlit as st

from paper_agent.document import extract_pages
from paper_agent.llm import AUTO_FREE_MODEL, LLMError, list_free_models
from paper_agent.pipeline import analyze, answer_question
from paper_agent.retrieval import BM25Index, chunk_pages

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

.info-card .evidence { margin-top: 0.6rem; font-size: 0.82rem; color: #6b7280; }

.card-problem { border-left-color: #4f46e5; }
.card-method { border-left-color: #7c3aed; }
.card-results { border-left-color: #16a34a; }
.card-limitations { border-left-color: #d97706; }
.card-gap { border-left-color: #db2777; }

</style>
"""


@st.cache_data(ttl=1800)
def free_models() -> list[str]:
    return list_free_models()


def card(kind: str, heading: str, body, evidence: dict | None = None) -> None:
    """Show one section. Model output is escaped because it can contain text from the PDF."""
    note = ""
    if evidence and evidence["page"]:
        note = f'<p class="evidence">✓ Quote found on p. {evidence["page"]}: “{escape(evidence["quote"])}”</p>'
    elif evidence:
        note = '<p class="evidence">⚠ No matching quote found in the PDF. Check this section yourself.</p>'
    st.markdown(
        f'<div class="info-card card-{kind}"><h4>{heading}</h4><p>{escape(str(body or "—"))}</p>{note}</div>',
        unsafe_allow_html=True,
    )


def show_message(message: dict) -> None:
    with st.chat_message(message["role"]):
        st.write(message["content"])
        if message.get("pages"):
            st.caption("Passages used from: " + ", ".join(f"p. {p}" for p in message["pages"]))
        if message.get("bad_citations"):
            pages = ", ".join(f"p. {p}" for p in message["bad_citations"])
            st.warning(f"This answer cites {pages}, which was not in the retrieved passages. Verify it in the paper.")


def show_analysis(result: dict) -> None:
    breakdown, evidence = result["breakdown"], result["evidence"]
    check, gap = result["self_check"], result["gap"]
    st.subheader(str(breakdown.get("title") or "Unknown title"))
    left, right = st.columns(2)
    with left:
        card("problem", "🎯 Problem", breakdown.get("problem"), evidence["problem"])
        card("method", "🔧 Method", breakdown.get("method"), evidence["method"])
    with right:
        card("results", "📊 Results", breakdown.get("results"), evidence["results"])
        card("limitations", "⚠️ Limitations", breakdown.get("limitations"), evidence["limitations"])

    if check.get("verdict") == "accurate":
        st.success("The self-check found no unsupported claims.")
    else:
        st.warning(f"The self-check flagged: {check.get('issues_found') or 'no details given'}")
        correction = check.get("corrected_summary")
        if correction and correction != "No correction needed":
            st.info(f"Suggested correction: {correction}")

    if gap.get("has_opportunity") is True:
        card("gap", "💡 Possible research gap", gap.get("gap_description"))
        card("gap", "🧭 Possible angle", gap.get("potential_angle"))
    else:
        card("gap", "💡 Possible research gap", "No clear opening in this paper's stated limitations.")

    with st.expander("See every step the agent took"):
        for name, content in result["trace"]:
            st.markdown(f"**{name}**")
            st.json(content)


def show_chat(result: dict, history: list[dict], api_key: str, models: list[str]) -> None:
    st.subheader("💬 Ask about this paper")
    for message in history:
        show_message(message)
    simpler, why = st.columns(2)
    question = st.chat_input("Ask a question about this paper...")
    if simpler.button("🔎 Explain the method simpler"):
        question = "Can you explain the method in a much simpler way, like to a beginner?"
    if why.button("❓ Why does this matter?"):
        question = "Why do this paper's results matter in the real world?"
    if not question:
        return
    asked = {"role": "user", "content": question}
    show_message(asked)
    try:
        with st.spinner("Searching the paper..."):
            reply = answer_question(api_key, models, result["index"], result["breakdown"], [*history, asked])
    except LLMError as e:
        st.error(f"Could not get an answer: {e}")
        return
    reply["role"] = "assistant"
    show_message(reply)
    history += [asked, reply]


def main() -> None:
    st.set_page_config(page_title="Research Paper Analyst", page_icon="📄", layout="wide")
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.markdown(
        '<div class="hero"><h1>📄 Research Paper Analyst Agent</h1>'
        "<p>Upload a paper to get a plain-English breakdown with checked quotes, a possible research gap, "
        "and a chat that cites page numbers.</p></div>",
        unsafe_allow_html=True,
    )
    results = st.session_state.setdefault("results", {})
    chats = st.session_state.setdefault("chats", {})

    with st.sidebar:
        st.header("⚙️ Settings")
        api_key = st.text_input("OpenRouter API key", type="password",
                                help="Kept only for this browser session.").strip()
        available = free_models()
        choice = st.selectbox("Model", available, help=f"'{AUTO_FREE_MODEL}' picks a free model for you.")
        custom = st.text_input("Or another OpenRouter model name (optional)").strip()
        models = list(dict.fromkeys([custom or choice, AUTO_FREE_MODEL, *available]))[:4]

    uploaded = st.file_uploader("Upload a paper (PDF)", type=["pdf"])
    if not uploaded or not api_key:
        st.info("Upload a PDF and enter your OpenRouter API key to get started.")
        return

    file_bytes = uploaded.getvalue()
    key = hashlib.sha256(file_bytes).hexdigest()
    if st.button("Re-analyze this paper" if key in results else "Analyze this paper", type="primary"):
        try:
            with st.spinner("Reading and analyzing the paper..."):
                pages = extract_pages(file_bytes)
                if sum(map(len, pages)) < 200:
                    st.error("No readable text found. This may be a scanned PDF: run OCR on it first.")
                    return
                result = analyze(api_key, models, pages)
                result["index"] = BM25Index(chunk_pages(pages))
        except RuntimeError as e:
            st.error(f"Analysis failed: {e}")
            return
        results[key], chats[key] = result, []

    if key in results:
        show_analysis(results[key])
        show_chat(results[key], chats[key], api_key, models)


main()
