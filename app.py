from pathlib import Path

import streamlit as st

from core.ingest import ingest

SAMPLE_PDF = Path("data/samples/chapter.pdf")

st.set_page_config(page_title="GroundCheck", page_icon="✅", layout="wide")

st.title("GroundCheck")
st.caption("Source-Grounded MCQ & Distractor Verifier")


@st.cache_data(show_spinner="Reading the PDF...")
def load_pdf(pdf_bytes: bytes):
    """Cached by the file's bytes: the same PDF is read only once."""
    import io

    return ingest(io.BytesIO(pdf_bytes))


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

st.info("Next step: upload a quiz and find the source passage for every answer.")
