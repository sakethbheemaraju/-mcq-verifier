import html
import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")                  # models come from the local cache (download_models.py)
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import streamlit as st

from agents import llm
from agents.generator import generate_quiz, to_json_list
from core.grounding import ChapterIndex, ground_all
from core.ingest import ingest
from core.quiz import QuizError, load_quiz

SAMPLE_PDF = Path("data/samples/chapter.pdf")
SAMPLE_QUIZ = Path("data/samples/sample_mcqs.json")

FLAG_HELP = {
    "UNGROUNDED": "No supporting text found in the chapter. The fact may be made up.",
    "WEAK_GROUNDING": "Only weak support found. Check this question by hand.",
    "CONTRADICTED": "The chapter says something different. The answer key is probably wrong.",
    "WRONG_KEY": "The chapter supports a different option than the answer key.",
}
BAD_FLAGS = {"UNGROUNDED", "CONTRADICTED", "WRONG_KEY"}

st.set_page_config(page_title="GroundCheck", page_icon="✅", layout="wide")

st.title("GroundCheck")
st.caption("Source-Grounded MCQ & Distractor Verifier")


@st.cache_data(show_spinner="Reading the PDF...")
def load_pdf(pdf_bytes: bytes):
    """Cached by the file's bytes: the same PDF is read only once."""
    import io

    return ingest(io.BytesIO(pdf_bytes))


@st.cache_resource(show_spinner="Building the search index (first time loads the AI models)...")
def build_index(pdf_bytes: bytes) -> ChapterIndex:
    pages, passages = load_pdf(pdf_bytes)
    return ChapterIndex(pages, passages)


def highlight(page_text: str, start: int, end: int, context: int = 250) -> str:
    """The evidence highlighted inside its surrounding text, as safe HTML."""
    a, b = max(0, start - context), min(len(page_text), end + context)
    before, hit, after = page_text[a:start], page_text[start:end], page_text[end:b]
    return (
        f"<div style='line-height:1.6'>{'…' if a > 0 else ''}{html.escape(before)}"
        f"<mark style='background:#c8f7c5;padding:2px 0'>{html.escape(hit)}</mark>"
        f"{html.escape(after)}{'…' if b < len(page_text) else ''}</div>"
    )


# ---- 1. Chapter -------------------------------------------------------------
st.header("1. Chapter")
uploaded = st.file_uploader("Upload a textbook chapter (PDF)", type="pdf")
use_sample = st.toggle("Use the sample chapter (NCERT Class 9: Exploring Mixtures)", value=uploaded is None)

if uploaded is not None and not use_sample:
    pdf_bytes = uploaded.getvalue()
elif use_sample and SAMPLE_PDF.exists():
    pdf_bytes = SAMPLE_PDF.read_bytes()
else:
    st.info("Upload a PDF to begin.")
    st.stop()

pages, passages = load_pdf(pdf_bytes)

empty_pages = [p.number for p in pages if len(p.text) < 40]
c1, c2, c3 = st.columns(3)
c1.metric("Pages", len(pages))
c2.metric("Passages", len(passages))
c3.metric("Pages without text", len(empty_pages))
if empty_pages:
    st.warning(f"No text found on pages {empty_pages}. They may be scanned images (OCR is not supported).")
if not passages:
    st.error("No text could be read from this PDF.")
    st.stop()

with st.expander("Browse passages"):
    page_no = st.selectbox("Page", sorted({p.page for p in passages}))
    for p in (p for p in passages if p.page == page_no):
        st.markdown(f"**{p.id}** · page {p.page} · chars {p.start}–{p.end}")
        st.write(p.text)

# ---- sidebar: Gemini status -------------------------------------------------
with st.sidebar:
    st.subheader("Gemini")
    if llm.has_key():
        st.success("API key found")
        st.caption(f"Model: {os.getenv('GEMINI_MODEL') or 'chosen automatically on first use'}")
        st.metric("Tokens used this session", f"{llm.usage.total:,}", help="The hackathon gives 1,00,000 tokens.")
        st.caption(f"{llm.usage.calls} calls · prompt {llm.usage.prompt_tokens:,} · output {llm.usage.output_tokens:,}")
    else:
        st.warning("No API key. Add GEMINI_API_KEY=... to the .env file, then restart the app.")

# ---- 2. Quiz ----------------------------------------------------------------
st.header("2. Quiz")
source = st.radio(
    "Where does the quiz come from?",
    ["Sample quiz (13 questions, some deliberately bad)", "Upload a quiz (JSON)", "Generate with AI (Gemini)"],
    horizontal=True,
)

mcqs = None
if source.startswith("Sample"):
    mcqs = load_quiz(SAMPLE_QUIZ.read_bytes())

elif source.startswith("Upload"):
    quiz_file = st.file_uploader("Quiz file", type="json")
    if quiz_file is None:
        st.info('Format: [{"question": "...", "options": ["A", "B", "C", "D"], "answer_index": 0}]')
        st.stop()
    try:
        mcqs = load_quiz(quiz_file.getvalue())
    except QuizError as e:
        st.error(str(e))
        st.stop()

else:
    if not llm.has_key():
        st.error("Gemini needs an API key: add GEMINI_API_KEY=... to the .env file and restart the app.")
        st.stop()
    c1, c2 = st.columns([1, 3])
    n_questions = c1.number_input("Questions", min_value=3, max_value=15, value=8)
    seed = c2.number_input("Variation (change it to get different passages and questions)", 0, 999, 0)
    if st.button("✨ Generate quiz from this chapter"):
        try:
            with st.spinner("Gemini is writing the quiz..."):
                st.session_state.generated = generate_quiz(passages, int(n_questions), int(seed))
                st.session_state.generated_for = hash(pdf_bytes)
        except (llm.LLMError, ValueError) as e:
            st.error(str(e))
            st.stop()
    if st.session_state.get("generated_for") != hash(pdf_bytes):
        st.info("Click the button to let Gemini write a quiz from this chapter.")
        st.stop()
    mcqs = st.session_state.generated
    st.download_button(
        "Download this quiz (JSON)",
        json.dumps(to_json_list(mcqs), indent=2, ensure_ascii=False),
        file_name="generated_quiz.json",
        mime="application/json",
    )

with st.expander(f"{len(mcqs)} questions loaded: preview"):
    for m in mcqs:
        st.markdown(f"**{m.id}.** {m.question}")
        st.markdown(" · ".join(f"**{o} ✔**" if i == m.answer_index else o for i, o in enumerate(m.options)))

# ---- 3. Grounding -----------------------------------------------------------
st.header("3. Source check")
if not st.button("Check every answer against the chapter", type="primary"):
    st.stop()

index = build_index(pdf_bytes)
passage_by_id = {p.id: p for p in passages}
with st.spinner("Finding the evidence for every answer..."):
    results = ground_all(mcqs, index)

grounded = sum(1 for r in results if not r.flags)
c1, c2, c3 = st.columns(3)
c1.metric("Grounded", f"{grounded} / {len(mcqs)}")
c2.metric("Weak", sum(1 for r in results if "WEAK_GROUNDING" in r.flags))
c3.metric("Failed (made up / wrong key)", sum(1 for r in results if BAD_FLAGS & set(r.flags)))

for mcq, r in zip(mcqs, results):
    badge = "✅" if not r.flags else ("⚠️" if r.flags == ["WEAK_GROUNDING"] else "❌")
    label = f"{badge} {mcq.id}: {mcq.question}  ·  score {r.score:.2f}"
    with st.expander(label, expanded=bool(r.flags)):
        for flag in r.flags:
            msg = f"**{flag}**: {FLAG_HELP[flag]}"
            if flag == "WRONG_KEY" and r.better_option is not None:
                msg += f" The chapter supports **{mcq.options[r.better_option]}**, not **{mcq.answer}**."
            (st.warning if flag == "WEAK_GROUNDING" else st.error)(msg)

        st.markdown("**How strongly the evidence supports each option:**")
        for i, (option, support) in enumerate(zip(mcq.options, r.option_support)):
            tag = "  ← answer key" if i == mcq.answer_index else ""
            st.progress(min(max(support, 0.0), 1.0), text=f"{option}: {support:.2f}{tag}")
        if mcq.source_passage and mcq.source_passage in passage_by_id:
            cited = passage_by_id[mcq.source_passage]
            same = cited.page == r.page and cited.start <= r.end and r.start <= cited.end
            st.markdown(
                f"**Generator says it used:** {cited.id} (page {cited.page}) · "
                + ("✅ the checker found its evidence in that same passage" if same
                   else f"⚠️ the checker found its best evidence elsewhere (page {r.page})")
            )
            if mcq.explanation:
                st.caption(f"Generator's reason: {mcq.explanation}")
        st.markdown(f"**Best evidence:** page {r.page}, characters {r.start}–{r.end}")
        st.markdown(highlight(index.pages[r.page].text, r.start, r.end), unsafe_allow_html=True)
        st.caption(
            f"similarity {r.similarity:.2f} · supports {r.entailment:.2f} · "
            f"contradicts {r.contradiction:.2f} · score = 0.4 × similarity + 0.6 × supports"
        )
