import html
import json
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")                  # models come from the local cache (download_models.py)
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import streamlit as st

from agents import llm
from agents.generator import generate_quiz, to_json_list
from agents.orchestrator import MAX_ROUNDS, run_fix_loop
from core.grounding import ChapterIndex, ground_all
from core.coverage import coverage
from core.coverage import summary as cov_summary
from core.distractors import analyse_all
from core.scoring import FAIL_FLAGS, FLAG_HELP, trust_score, verdicts
from core.ingest import ingest_many
from core.quiz import QuizError, load_quiz

SAMPLE_PDF = Path("data/samples/chapter.pdf")
SAMPLE_QUIZ = Path("data/samples/sample_mcqs.json")


st.set_page_config(page_title="GroundCheck", page_icon="✅", layout="wide")

st.title("GroundCheck")
st.caption("Source-Grounded MCQ & Distractor Verifier")


@st.cache_data(show_spinner="Reading the PDFs...")
def load_pdfs(files: tuple[tuple[str, bytes], ...]):
    """Cached by the files' names + bytes: the same set of PDFs is read only once.
    Several PDFs become ONE source: all their pages are searched together."""
    import io

    return ingest_many([(name, io.BytesIO(data)) for name, data in files])


@st.cache_resource(show_spinner="Building the search index (first time loads the AI models)...")
def build_index(files: tuple[tuple[str, bytes], ...]) -> ChapterIndex:
    pages, passages = load_pdfs(files)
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
uploaded = st.file_uploader("Upload textbook chapters (one or more PDFs: they are checked as one source)",
                            type="pdf", accept_multiple_files=True)
use_sample = st.toggle("Use the sample chapter (NCERT Class 9: Exploring Mixtures)", value=not uploaded)

if uploaded and not use_sample:
    files = tuple((f.name, f.getvalue()) for f in uploaded)
elif use_sample and SAMPLE_PDF.exists():
    files = (("chapter.pdf", SAMPLE_PDF.read_bytes()),)
else:
    st.info("Upload one or more PDFs to begin.")
    st.stop()

source_key = hash(files)            # changes when any file is added, removed or different
pages, passages = load_pdfs(files)
page_by_no = {p.number: p for p in pages}


def page_label(no: int) -> str:
    """'page 4 of chapter2.pdf' with several PDFs, 'page 4' with one."""
    return page_by_no[no].label if no in page_by_no else f"page {no}"


empty_pages = [p.label for p in pages if len(p.text) < 40]
c1, c2, c3, c4 = st.columns(4)
c1.metric("PDFs", len(files))
c2.metric("Pages", len(pages))
c3.metric("Passages", len(passages))
c4.metric("Pages without text", len(empty_pages))
if len(files) > 1:
    st.caption(" · ".join(f"**{name}**: {sum(p.source == name for p in pages)} pages" for name, _ in files))
if empty_pages:
    st.warning(f"No text found on: {', '.join(empty_pages)}. They may be scanned images (OCR is not supported).")
if not passages:
    st.error("No text could be read from these PDFs.")
    st.stop()

with st.expander("Browse passages"):
    page_no = st.selectbox("Page", sorted({p.page for p in passages}), format_func=page_label)
    for p in (p for p in passages if p.page == page_no):
        st.markdown(f"**{p.id}** · {page_label(p.page)} · chars {p.start}–{p.end}")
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
                st.session_state.generated_for = source_key
        except (llm.LLMError, ValueError) as e:
            st.error(str(e))
            st.stop()
    if st.session_state.get("generated_for") != source_key:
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

# ---- 3. Verify -------------------------------------------------------------
st.header("3. Verify")
st.caption("Every answer is checked against the chapter, and every wrong option is checked for being a fair trap.")
if st.button("Check every answer against the chapter", type="primary"):
    st.session_state.checked_for = (source_key, tuple(m.id + m.question for m in mcqs))
if st.session_state.get("checked_for") != (source_key, tuple(m.id + m.question for m in mcqs)):
    st.stop()

index = build_index(files)
passage_by_id = {p.id: p for p in passages}
verify_key = (source_key, tuple((m.id, m.question, tuple(m.options), m.answer_index) for m in mcqs))
if st.session_state.get("verified", (None,))[0] != verify_key:   # clicks elsewhere must not re-check the quiz
    with st.spinner("Finding the evidence for every answer and scoring every option..."):
        t0 = time.time()
        results = ground_all(mcqs, index)
        reports = verdicts(mcqs, results, analyse_all(mcqs, results, index))
        st.session_state.verified = (verify_key, results, reports, time.time() - t0)
_, results, reports, verify_seconds = st.session_state.verified
st.caption(f"Checked {len(mcqs)} questions in {verify_seconds:.1f} s, offline.")

# ---- report card ------------------------------------------------------------
n = len(reports)
n_pass = sum(r.verdict == "PASS" for r in reports)
n_warn = sum(r.verdict == "WARN" for r in reports)
n_fail = sum(r.verdict == "FAIL" for r in reports)
trust = trust_score(reports)

st.subheader("Quiz report card")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Trust score", f"{trust:.0f}%", help="(PASS + half of WARN) / all questions")
c2.metric("🟢 Pass", n_pass)
c3.metric("🟡 Check", n_warn)
c4.metric("🔴 Fail", n_fail)
if n_fail == 0 and trust >= 80:
    st.success("✅ **GroundCheck Verified**: every answer is backed by the chapter and no question failed.")
elif n_fail:
    st.error(f"❌ **Not ready for students**: {n_fail} question(s) failed. Fix or remove them before use.")
else:
    st.warning("⚠️ **Usable with care**: no failures, but some questions need a teacher's look.")

all_flags = [f for r in reports for f in r.flags]
if all_flags:
    counts = {f: all_flags.count(f) for f in dict.fromkeys(all_flags)}
    st.caption("Problems found: " + " · ".join(f"{f.replace('_', ' ').lower()} × {c}" for f, c in counts.items()))

# ---- coverage map -----------------------------------------------------------
# Status colours (good / warning / critical) always come with an icon + a word, never colour alone.
TILE = {
    "PASS": ("#0aac23", "#ffffff", "✓", "tested, all fine"),
    "WARN": ("#fbb315", "#0b0b0b", "!", "tested, needs a look"),
    "FAIL": ("#dc3c3d", "#ffffff", "✕", "tested, a question failed"),
    "UNTESTED": ("rgba(128,128,128,0.12)", "inherit", "–", "not tested"),
    "EXERCISES": ("transparent", "rgba(128,128,128,0.9)", "·", "exercise page"),
}
cov = coverage(index, reports)
tested, total, untested = cov_summary(cov)
st.subheader("Chapter coverage")
st.markdown(
    f"The quiz tests **{tested} of {total}** teaching pages."
    + (f" Not tested: **{', '.join(map(page_label, untested))}**." if untested else " Every teaching page is tested.")
)
tiles = []
for p in cov:
    bg, fg, icon, word = TILE[p.status]
    tip = f"{page_label(p.page).capitalize()}: {word}" + (f" ({', '.join(p.questions)})" if p.questions else "") \
        + (f"\n{p.preview}…" if p.preview and p.status != "EXERCISES" else "")
    border = "1px dashed rgba(128,128,128,0.5)" if p.status == "EXERCISES" else "1px solid rgba(128,128,128,0.25)"
    tiles.append(
        f"<div title='{html.escape(tip, quote=True)}' style='width:44px;height:52px;border-radius:4px;background:{bg};"
        f"color:{fg};border:{border};display:flex;flex-direction:column;align-items:center;justify-content:center;"
        f"font:600 13px/1.1 sans-serif;cursor:default'><span>{p.page}</span><span style='font-size:15px'>{icon}</span></div>"
    )
legend = " ".join(
    f"<span style='display:inline-flex;align-items:center;gap:4px;margin-right:14px'>"
    f"<span style='display:inline-block;width:14px;height:14px;border-radius:3px;background:{bg};border:1px solid rgba(128,128,128,0.35);"
    f"color:{fg};font:700 10px/14px sans-serif;text-align:center'>{icon}</span>{word}</span>"
    for bg, fg, icon, word in TILE.values()
)
st.markdown(f"<div style='font-size:13px;margin-bottom:6px'>{legend}</div>"
            f"<div style='display:flex;flex-wrap:wrap;gap:2px'>{''.join(tiles)}</div>", unsafe_allow_html=True)
with st.expander("Coverage as a table"):
    st.dataframe(
        [{"Page": page_label(p.page), "Status": TILE[p.status][3], "Questions": ", ".join(p.questions), "Starts with": p.preview}
         for p in cov],
        hide_index=True, width="stretch",
    )

# ---- per question -----------------------------------------------------------
BADGE = {"PASS": "🟢", "WARN": "🟡", "FAIL": "🔴"}
for mcq, rep in zip(mcqs, reports):
    r = rep.grounding
    label = f"{BADGE[rep.verdict]} {rep.verdict} · {mcq.id}: {mcq.question}  ·  quality {rep.quality:.0f}/100"
    with st.expander(label, expanded=rep.verdict != "PASS"):
        for flag in rep.flags:
            msg = f"**{flag.replace('_', ' ').title()}**: {FLAG_HELP.get(flag, flag)}"
            if flag == "WRONG_KEY" and r.better_option is not None:
                msg += f" The chapter supports **{mcq.options[r.better_option]}**, not **{mcq.answer}**."
            bad_opts = [d.option for d in rep.distractors if flag in d.flags]
            if bad_opts:
                msg += " → " + ", ".join(f"*{o}*" for o in bad_opts)
            (st.error if flag in FAIL_FLAGS else st.warning)(msg)

        rows = []
        dist = {d.index: d for d in rep.distractors}
        for i, (option, support) in enumerate(zip(mcq.options, r.option_support)):
            d = dist.get(i)
            rows.append({
                "Option": option,
                "": "✔ answer key" if i == mcq.answer_index else "",
                "Book supports it": round(support, 2),
                "Believable as a trap (0-100)": None if d is None else d.plausibility,
                "Problems": "" if d is None else ", ".join(f.replace("_", " ").lower() for f in d.flags),
            })
        st.dataframe(
            rows, hide_index=True, width="stretch",
            column_config={
                "Book supports it": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.2f"),
                "Believable as a trap (0-100)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f"),
            },
        )

        if mcq.source_passage and mcq.source_passage in passage_by_id:
            cited = passage_by_id[mcq.source_passage]
            same = cited.page == r.page and cited.start <= r.end and r.start <= cited.end
            st.markdown(
                f"**Generator says it used:** {cited.id} ({page_label(cited.page)}) · "
                + ("✅ the checker found its evidence in that same passage" if same
                   else f"⚠️ the checker found its best evidence elsewhere ({page_label(r.page)})")
            )
            if mcq.explanation:
                st.caption(f"Generator's reason: {mcq.explanation}")
        if r.evidence:
            st.markdown(f"**Best evidence:** {page_label(r.page)}, characters {r.start}–{r.end}")
            st.markdown(highlight(index.pages[r.page].text, r.start, r.end), unsafe_allow_html=True)
            st.caption(
                f"similarity {r.similarity:.2f} · supports {r.entailment:.2f} · "
                f"contradicts {r.contradiction:.2f} · grounding score {r.score:.2f} = 0.4 × similarity + 0.6 × supports"
            )


# ---- 4. Fix with the agent team ----------------------------------------------
st.header("4. Fix with the agent team")
to_fix = [r for r in reports if r.verdict != "PASS"]
st.markdown(
    "**🔍 Verifier** finds the problems → **🛠 Fixer** (Gemini) rewrites only the flagged questions from the exact "
    "textbook text → **🔍 Verifier** checks every fix again (up to 4 rounds; Gemini is told why a fix was rejected). "
    "A question that cannot be repaired is **replaced** by a new one from an untested part of the chapter; anything "
    "still unverified is **left out**, so the downloaded quiz contains only verified questions. "
    "Gemini never decides what passes."
)
if not to_fix:
    st.success("Nothing to fix: every question passed.")
    st.stop()
if not llm.has_key():
    st.info("Add a Gemini API key to .env to let the Fixer agent repair the flagged questions.")
    st.stop()

include_warn = st.toggle("Also fix 🟡 'check' questions (not only 🔴 failures)", value=True)
run_key = (st.session_state.get("checked_for"), include_warn)
ICON = {"Verifier": "🔍", "Fixer": "🛠", "Orchestrator": "🧭"}

if st.button(f"🛠 Fix {len(to_fix) if include_warn else sum(r.verdict == 'FAIL' for r in reports)} flagged question(s)",
             type="primary"):
    with st.status("The agent team is working...", expanded=True) as status:
        def show(e):
            status.write(f"`{e.seconds:5.1f}s` {ICON.get(e.agent, '•')} **{e.agent}**: {e.message}")
        fix_run = run_fix_loop(mcqs, reports, index, passages, include_warn=include_warn, on_event=show)
        status.update(label=f"Done: trust score {trust:.0f}% → {trust_score([r for _, r in fix_run.final]) if fix_run.final else 0:.0f}%",
                      state="complete", expanded=False)
    st.session_state.fix_run = fix_run
    st.session_state.fix_run_key = run_key

fix_run = st.session_state.get("fix_run") if st.session_state.get("fix_run_key") == run_key else None
if fix_run is None:
    st.stop()

with st.expander("Agent timeline", expanded=False):
    for e in fix_run.events:
        st.markdown(f"`{e.seconds:5.1f}s` {ICON.get(e.agent, '•')} **{e.agent}**: {e.message}")

final = fix_run.final                                     # the safety net left out unverifiable questions
final_reports = [r for _, r in final]
new_trust = trust_score(final_reports) if final_reports else 0.0
n_final_pass = sum(r.verdict == "PASS" for r in final_reports)
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Trust score", f"{new_trust:.0f}%", delta=f"{new_trust - trust:+.0f} points")
c2.metric("🟢 Pass", n_final_pass, delta=n_final_pass - n_pass)
c3.metric("🔴 Fail", sum(r.verdict == "FAIL" for r in final_reports),
          delta=sum(r.verdict == "FAIL" for r in final_reports) - n_fail, delta_color="inverse")
c4.metric("Questions in final quiz", f"{len(final)} / {len(mcqs)}")
c5.metric("Gemini tokens", f"{fix_run.tokens:,}")
if final and all(r.verdict == "PASS" for r in final_reports):
    st.success(f"✅ **GroundCheck Verified**: all {len(final)} questions in the final quiz passed the checker. "
               "Every answer is backed by a sentence in the chapter.")
elif final and all(r.verdict != "FAIL" for r in final_reports):
    st.success("✅ **GroundCheck Verified**: no question in the final quiz fails. Some 🟡 'check' questions were "
               "left as they are (turn on 'Also fix check questions' to repair those too).")
if fix_run.replaced:
    st.info(f"🔄 {len(fix_run.replaced)} question(s) could not be repaired and were **replaced by a new question** "
            f"from a part of the chapter the quiz did not test yet: {', '.join(fix_run.replaced)}.")
if fix_run.removed:
    st.warning(f"🚫 {len(fix_run.removed)} question(s) could not be verified even after "
               f"{MAX_ROUNDS} fix rounds and a replacement, so they are **left out of the final quiz**: "
               + ", ".join(f"{m.id} ({r.verdict}: {', '.join(r.flags)})" for m, r in fix_run.removed)
               + ". Nothing unverified reaches students.")

st.subheader("Before → after")
original = {m.id: (m, r) for m, r in zip(mcqs, reports)}
for m_new, r_new in final:
    m_old, r_old = original[m_new.id]
    if m_new is m_old:
        continue                                          # unchanged question
    tag = "🔄 new question" if m_new.id in fix_run.replaced else "🛠 fixed"
    with st.expander(f"{BADGE[r_old.verdict]} → {BADGE[r_new.verdict]}  {m_new.id} ({tag}): {m_new.question}"):
        left, right = st.columns(2)
        for col, title, m, rep in ((left, "Before", m_old, r_old), (right, "After", m_new, r_new)):
            col.markdown(f"**{title}** · {BADGE[rep.verdict]} {rep.verdict} · quality {rep.quality:.0f}")
            col.markdown(m.question)
            col.markdown("\n".join(f"- {'**' + o + ' ✔**' if i == m.answer_index else o}" for i, o in enumerate(m.options)))
            if rep.flags:
                col.caption("Problems: " + ", ".join(f.replace("_", " ").lower() for f in rep.flags))
        g = r_new.grounding
        if g.evidence:
            st.markdown(f"**Proof for the new version:** {page_label(g.page)}")
            st.markdown(highlight(index.pages[g.page].text, g.start, g.end, context=120), unsafe_allow_html=True)
        note = m_new.explanation.split("[fix:")[-1].rstrip("]").strip() if "[fix:" in m_new.explanation else ""
        if note:
            st.caption(f"Fixer's note: {note}")

rejected = [c for c in fix_run.changes if not c.kept]
if rejected:
    with st.expander(f"{len(rejected)} fix(es) rejected by the Verifier"):
        for c in rejected:
            st.markdown(f"**{c.id}** (round {c.round}): {c.after.question} → {c.after_report.verdict} "
                        f"({', '.join(c.after_report.flags) or 'no improvement'})")

st.download_button(
    f"Download the verified quiz ({len(final)} questions, JSON)",
    json.dumps(to_json_list([m for m, _ in final]), indent=2, ensure_ascii=False),
    file_name="fixed_quiz.json", mime="application/json",
)
