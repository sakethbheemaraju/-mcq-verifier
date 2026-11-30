import html
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")                  # models come from the local cache (download_models.py)
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import streamlit as st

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

# ---- 2. Quiz ----------------------------------------------------------------
st.header("2. Quiz")
quiz_file = st.file_uploader("Upload a quiz (JSON)", type="json")
use_sample_quiz = st.toggle("Use the sample quiz (13 questions, some deliberately bad)", value=quiz_file is None)

if quiz_file is not None and not use_sample_quiz:
    quiz_bytes = quiz_file.getvalue()
elif use_sample_quiz and SAMPLE_QUIZ.exists():
    quiz_bytes = SAMPLE_QUIZ.read_bytes()
else:
    st.info('Upload a quiz. Format: [{"question": "...", "options": ["A", "B", "C", "D"], "answer_index": 0}]')
    st.stop()

try:
    mcqs = load_quiz(quiz_bytes)
except QuizError as e:
    st.error(str(e))
    st.stop()
st.write(f"{len(mcqs)} questions loaded.")

# ---- 3. Grounding -----------------------------------------------------------
st.header("3. Source check")
if not st.button("Check every answer against the chapter", type="primary"):
    st.stop()

index = build_index(pdf_bytes)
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
        st.markdown(f"**Best evidence:** page {r.page}, characters {r.start}–{r.end}")
        st.markdown(highlight(index.pages[r.page].text, r.start, r.end), unsafe_allow_html=True)
        st.caption(
            f"similarity {r.similarity:.2f} · supports {r.entailment:.2f} · "
            f"contradicts {r.contradiction:.2f} · score = 0.4 × similarity + 0.6 × supports"
        )
