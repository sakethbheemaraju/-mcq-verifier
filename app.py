import csv
import html
import io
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
from core.coverage import coverage
from core.coverage import summary as cov_summary
from core.distractors import analyse_all
from core.grounding import ChapterIndex, ground_all
from core.ingest import ingest_many
from core.quiz import QuizError, load_quiz
from core.scoring import FAIL_FLAGS, FLAG_HELP, trust_score, verdicts

SAMPLE_PDF = Path("data/samples/chapter.pdf")
SAMPLE_QUIZ = Path("data/samples/sample_mcqs.json")

st.set_page_config(page_title="GroundCheck", page_icon="✅", layout="wide")

# ---- look & feel --------------------------------------------------------------------------------------------
# Only neutral, theme-aware colours (rgba of grey) plus the status colours, so light and dark mode both work.
st.markdown("""
<style>
.block-container {padding-top: 2.2rem; max-width: 1200px;}
.gc-hero {padding: 1.1rem 1.4rem; border-radius: 14px; margin-bottom: .6rem;
          background: linear-gradient(120deg, rgba(15,118,110,.16), rgba(15,118,110,.03));
          border: 1px solid rgba(15,118,110,.25);}
.gc-hero h1 {margin: 0; padding: 0; font-size: 2rem;}
.gc-hero p {margin: .25rem 0 0; opacity: .8; font-size: 1.02rem;}
.gc-steps {display: flex; gap: .5rem; margin: .4rem 0 1.2rem; flex-wrap: wrap;}
.gc-step {flex: 1; min-width: 150px; padding: .55rem .8rem; border-radius: 10px; font-size: .92rem;
          border: 1px solid rgba(128,128,128,.25); opacity: .55;}
.gc-step b {display: block; font-size: .78rem; letter-spacing: .04em; text-transform: uppercase; opacity: .8;}
.gc-step.done {opacity: 1; border-color: rgba(10,172,35,.55); background: rgba(10,172,35,.08);}
.gc-step.now {opacity: 1; border: 2px solid #0F766E; background: rgba(15,118,110,.10);}
.gc-quote {border-left: 4px solid rgba(10,172,35,.8); padding: .5rem .8rem; border-radius: 0 8px 8px 0;
           background: rgba(128,128,128,.07); line-height: 1.6; font-size: .95rem;}
.gc-quote mark {background: rgba(10,172,35,.28); color: inherit; padding: 1px 0; border-radius: 2px;}
.gc-opt {padding: .18rem 0; font-size: .97rem;}
.gc-muted {opacity: .65; font-size: .85rem;}
</style>
""", unsafe_allow_html=True)

st.markdown(
    "<div class='gc-hero'><h1>✅ GroundCheck</h1>"
    "<p>Checks every quiz question against the textbook, proves each answer with a sentence from the book, "
    "and repairs the ones that are wrong.</p></div>",
    unsafe_allow_html=True,
)

STEPS = [("1 · Chapter", "Add the textbook PDF"), ("2 · Quiz", "Load or generate questions"),
         ("3 · Check", "Prove every answer"), ("4 · Fix", "Repair what's wrong")]
_stepper = st.empty()


def stepper(current: int) -> None:
    """current = index of the step the user is on (0-3); 4 = all done."""
    cells = []
    for i, (title, sub) in enumerate(STEPS):
        cls = "done" if i < current else "now" if i == current else ""
        mark = "✓ " if i < current else ""
        cells.append(f"<div class='gc-step {cls}'><b>{mark}{title}</b>{sub}</div>")
    _stepper.markdown(f"<div class='gc-steps'>{''.join(cells)}</div>", unsafe_allow_html=True)
    slot = globals().get("_gemini_slot")
    if slot is not None:
        with slot.container():
            st.markdown(":green-badge[● connected]" + (f" `{llm.model_name()}`" if llm.usage.calls else ""))
            st.metric("Gemini tokens used", f"{llm.usage.total:,}", help="Since the app started. Budget: 1,00,000.")
            st.progress(min(llm.usage.total / 100_000, 1.0))


stepper(0)

BADGE = {"PASS": "🟢", "WARN": "🟡", "FAIL": "🔴"}
VERDICT_WORD = {"PASS": ":green-badge[✓ PASS]", "WARN": ":orange-badge[! CHECK]", "FAIL": ":red-badge[✕ FAIL]"}
ICON = {"Verifier": "🔍", "Fixer": "🛠", "Replacer": "🔄", "Orchestrator": "🧭"}


@st.cache_data(show_spinner="Reading the PDFs...")
def load_pdfs(files: tuple[tuple[str, bytes], ...]):
    """Cached by the files' names + bytes: the same set of PDFs is read only once.
    Several PDFs become ONE source: all their pages are searched together."""
    return ingest_many([(name, io.BytesIO(data)) for name, data in files])


@st.cache_resource(show_spinner="Preparing the chapter for checking (the first time also loads the AI models, ~20 s)...")
def build_index(files: tuple[tuple[str, bytes], ...]) -> ChapterIndex:
    pages, passages = load_pdfs(files)
    return ChapterIndex(pages, passages)


def quote(page_text: str, start: int, end: int, context: int = 220) -> str:
    """The proof sentence highlighted inside its surrounding text, as safe HTML."""
    a, b = max(0, start - context), min(len(page_text), end + context)
    before, hit, after = page_text[a:start], page_text[start:end], page_text[end:b]
    return (f"<div class='gc-quote'>{'…' if a > 0 else ''}{html.escape(before)}<mark>{html.escape(hit)}</mark>"
            f"{html.escape(after)}{'…' if b < len(page_text) else ''}</div>")


def flag_text(flag: str) -> str:
    return flag.replace("_", " ").lower()


# ---- sidebar ----------------------------------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### How it works")
    st.markdown(
        "1. **Add the chapter**: one or more PDFs.\n"
        "2. **Load a quiz**: sample, your own JSON, or written by Gemini.\n"
        "3. **Check**: every answer must be proved by a sentence in the book. Every wrong option is checked too.\n"
        "4. **Fix**: Gemini repairs only the flagged questions, and the checker re-checks every fix. "
        "Only verified questions end up in the final quiz."
    )
    st.caption("The checker runs offline on this computer. Gemini only writes; it never decides what passes.")
    st.divider()
    st.markdown("### Gemini")
    if llm.has_key():
        _gemini_slot = st.empty()       # redrawn by stepper() as work happens, so the token count stays current
    else:
        st.markdown(":orange-badge[● no API key]")
        st.caption("Add GEMINI_API_KEY=... to the .env file and restart. Checking still works without it.")
    st.divider()
    if st.button("↺ Start over", width="stretch"):
        for k in list(st.session_state.keys()):
            del st.session_state[k]
        st.rerun()

stepper(0)                              # also fills the sidebar's Gemini box

# ---- 1. Chapter ---------------------------------------------------------------------------------------------------
with st.container(border=True):
    st.subheader("① Chapter")
    left, right = st.columns([3, 2], vertical_alignment="center")
    uploaded = left.file_uploader("Upload textbook PDFs (several files are checked together as one source)",
                                  type="pdf", accept_multiple_files=True)
    use_sample = right.toggle("Use the sample chapter", value=not uploaded,
                              help="NCERT science: 'Exploring Mixtures and their Separation', 22 pages")

    if uploaded and not use_sample:
        files = tuple((f.name, f.getvalue()) for f in uploaded)
    elif use_sample and SAMPLE_PDF.exists():
        files = (("chapter.pdf", SAMPLE_PDF.read_bytes()),)
    else:
        st.info("⬆️ Upload one or more PDFs, or switch on the sample chapter, to begin.")
        st.stop()

    source_key = hash(files)            # changes when any file is added, removed or different
    pages, passages = load_pdfs(files)
    page_by_no = {p.number: p for p in pages}

    def page_label(no: int) -> str:
        """'page 4 of chapter2.pdf' with several PDFs, 'page 4' with one."""
        return page_by_no[no].label if no in page_by_no else f"page {no}"

    empty_pages = [p.label for p in pages if len(p.text) < 40]
    if not passages:
        st.error("No text could be read from these PDFs. Scanned (image-only) PDFs are not supported yet.")
        st.stop()
    names = " · ".join(f"**{name}** ({sum(p.source == name for p in pages)} p.)" for name, _ in files) \
        if len(files) > 1 else f"**{files[0][0]}**"
    st.markdown(f"📄 {names} &nbsp;·&nbsp; {len(pages)} pages &nbsp;·&nbsp; {len(passages)} passages ready")
    if empty_pages:
        st.warning(f"No text found on {', '.join(empty_pages)}. They may be scanned images (not supported yet).")
    index = build_index(files)          # prepared now (cached), so the Check step is fast
    with st.expander("Browse the chapter text"):
        page_no = st.selectbox("Page", sorted({p.page for p in passages}), format_func=page_label)
        for p in (p for p in passages if p.page == page_no):
            st.markdown(f"<span class='gc-muted'>{p.id}</span>", unsafe_allow_html=True)
            st.write(p.text)
stepper(1)

# ---- 2. Quiz -------------------------------------------------------------------------------------------------------
with st.container(border=True):
    st.subheader("② Quiz")
    QUIZ_SOURCES = ["📘 Sample quiz", "📤 Upload a quiz", "✨ Generate with AI"]
    source = st.segmented_control("Where does the quiz come from?", QUIZ_SOURCES, default=QUIZ_SOURCES[0],
                                  key="quiz_source") or QUIZ_SOURCES[0]

    mcqs = None
    if source == QUIZ_SOURCES[0]:
        mcqs = load_quiz(SAMPLE_QUIZ.read_bytes())
        st.caption("13 questions about the sample chapter. Some have deliberate mistakes, to show what the checker finds.")

    elif source == QUIZ_SOURCES[1]:
        quiz_file = st.file_uploader("Quiz file (JSON)", type="json")
        with st.popover("What should the file look like?"):
            st.code('[\n  {"question": "Which process separates camphor from sand?",\n'
                    '   "options": ["Distillation", "Filtration", "Sublimation", "Centrifugation"],\n'
                    '   "answer_index": 2}\n]', language="json")
            st.caption("answer_index counts from 0: here 2 = Sublimation.")
        if quiz_file is None:
            st.stop()
        try:
            mcqs = load_quiz(quiz_file.getvalue())
        except QuizError as e:
            st.error(f"This quiz file can't be read: {e}")
            st.stop()

    else:
        if not llm.has_key():
            st.warning("Gemini needs an API key: add GEMINI_API_KEY=... to the .env file and restart the app.")
            st.stop()
        c1, c2, c3 = st.columns([1, 1, 2], vertical_alignment="bottom")
        n_questions = c1.number_input("How many questions?", min_value=3, max_value=15, value=8)
        seed = c2.number_input("Variation", 0, 999, 0, help="Change it to get different passages and questions.")
        if c3.button("✨ Write a quiz from this chapter", type="primary"):
            try:
                with st.spinner("Gemini is writing the quiz... (usually 5-15 s)"):
                    st.session_state.generated = generate_quiz(passages, int(n_questions), int(seed))
                    st.session_state.generated_for = source_key
                st.toast(f"Gemini wrote {len(st.session_state.generated)} questions", icon="✨")
            except (llm.LLMError, ValueError) as e:
                st.error(f"Gemini could not write the quiz: {e}. Check the internet connection and try again.")
                st.stop()
        if st.session_state.get("generated_for") != source_key:
            st.caption("Gemini picks the best teaching passages, spread over the chapter, and writes one question "
                       "per passage. The checker then verifies them, because AI questions can be wrong.")
            st.stop()
        mcqs = st.session_state.generated

    with st.expander(f"Preview the {len(mcqs)} questions"):
        st.dataframe(
            [{"#": m.id, "Question": m.question, "Answer key": m.answer,
              "Other options": " · ".join(m.distractors)} for m in mcqs],
            hide_index=True, width="stretch",
        )
stepper(2)

# ---- 3. Check ------------------------------------------------------------------------------------------------------
quiz_key = (source_key, tuple((m.id, m.question, tuple(m.options), m.answer_index) for m in mcqs))
with st.container(border=True):
    st.subheader("③ Check")
    if st.session_state.get("checked_for") != quiz_key:
        st.markdown("Every answer must be **proved by a sentence in the chapter**, every option is compared with "
                    "the book, and every wrong option is checked for being a fair trap.")
        if not st.button(f"🔍 Check all {len(mcqs)} questions", type="primary"):
            st.stop()
        st.session_state.checked_for = quiz_key
        st.rerun()                      # redraw without the button: the results take its place

    if st.session_state.get("verified", (None,))[0] != quiz_key:   # clicks elsewhere must not re-check the quiz
        with st.status("Checking the quiz...", expanded=True) as status:
            t0 = time.time()
            status.write(f"🔎 Finding the proof sentence for {len(mcqs)} answers and testing every option")
            results = ground_all(mcqs, index)
            status.write("🎯 Scoring the wrong options")
            reports = verdicts(mcqs, results, analyse_all(mcqs, results, index))
            st.session_state.verified = (quiz_key, results, reports, time.time() - t0)
            status.update(label=f"Checked {len(mcqs)} questions in {time.time() - t0:.1f} s", state="complete",
                          expanded=False)
        st.session_state.pop("fix_run", None)
    _, results, reports, verify_seconds = st.session_state.verified
    passage_by_id = {p.id: p for p in passages}

    n = len(reports)
    n_pass = sum(r.verdict == "PASS" for r in reports)
    n_warn = sum(r.verdict == "WARN" for r in reports)
    n_fail = sum(r.verdict == "FAIL" for r in reports)
    trust = trust_score(reports)

    tab_overview, tab_questions, tab_cov, tab_export = st.tabs(
        ["📊 Overview", f"❓ Questions ({n})", "🗺️ Coverage", "⬇️ Export"])

    # -- overview
    with tab_overview:
        if n_fail == 0 and n_warn == 0:
            st.success("### ✅ GroundCheck Verified\nEvery answer is backed by the chapter. Ready for students.")
        elif n_fail:
            st.error(f"### ❌ Not ready for students\n{n_fail} question(s) are wrong or can't be proved from the "
                     f"chapter. Use **④ Fix** below to repair them automatically.")
        else:
            st.warning("### ⚠️ Usable with care\nNo question fails, but some need a quick look. **④ Fix** can polish them.")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Trust score", f"{trust:.0f}%", help="(PASS + half of CHECK) / all questions")
        c2.metric("🟢 Pass", n_pass)
        c3.metric("🟡 Check", n_warn)
        c4.metric("🔴 Fail", n_fail)
        st.progress(trust / 100)
        all_flags = [f for r in reports for f in r.flags]
        if all_flags:
            counts = {f: all_flags.count(f) for f in dict.fromkeys(all_flags)}
            st.markdown("**Problems found**")
            st.dataframe(
                [{"Problem": flag_text(f).capitalize(), "Questions": c, "Severity": "fail" if f in FAIL_FLAGS else "check",
                  "What it means": FLAG_HELP.get(f, f)}
                 for f, c in sorted(counts.items(), key=lambda kv: (kv[0] not in FAIL_FLAGS, -kv[1]))],
                hide_index=True, width="stretch",
                column_config={"Questions": st.column_config.NumberColumn(width="small"),
                               "Severity": st.column_config.TextColumn(width="small")},
            )
        st.caption(f"Checked in {verify_seconds:.1f} s on this computer, no internet needed.")

    # -- questions
    with tab_questions:
        f1, f2 = st.columns([3, 2], vertical_alignment="bottom")
        FILTERS = {"All": None, "Fail": "FAIL", "Check": "WARN", "Pass": "PASS"}
        FILTER_LABEL = {"All": f"All ({n})", "Fail": f"🔴 Fail ({n_fail})", "Check": f"🟡 Check ({n_warn})",
                        "Pass": f"🟢 Pass ({n_pass})"}
        pick = f1.pills("Show", list(FILTERS), default="All", format_func=FILTER_LABEL.get, key="q_filter") or "All"
        search = f2.text_input("Search", placeholder="word in the question or options", label_visibility="collapsed")
        order = sorted(range(n), key=lambda i: {"FAIL": 0, "WARN": 1, "PASS": 2}[reports[i].verdict])   # problems first
        shown = 0
        for i in order:
            mcq, rep = mcqs[i], reports[i]
            if FILTERS[pick] and rep.verdict != FILTERS[pick]:
                continue
            if search and search.lower() not in (mcq.question + " " + " ".join(mcq.options)).lower():
                continue
            shown += 1
            g = rep.grounding
            with st.container(border=True):
                head, side = st.columns([5, 1], vertical_alignment="center")
                head.markdown(f"{VERDICT_WORD[rep.verdict]} &nbsp; **{mcq.id}** · {html.escape(mcq.question)}")
                side.markdown(f"<div class='gc-muted' style='text-align:right'>quality {rep.quality:.0f}/100</div>",
                              unsafe_allow_html=True)

                bad_opts = {d.index: d.flags for d in rep.distractors if d.flags}
                lines = []
                for j, o in enumerate(mcq.options):
                    tags = []
                    if j == mcq.answer_index:
                        if {"WRONG_KEY", "CONTRADICTED"} & set(rep.flags):
                            tags.append(":red[**✔ answer key: wrong according to the book**]")
                        elif "UNGROUNDED" in rep.flags:
                            tags.append(":red[**✔ answer key: not found in the book**]")
                        else:
                            tags.append(":green[**✔ answer key**]")
                    if g.better_option == j:
                        tags.append(":green[**📗 the book supports this one**]")
                    if j in bad_opts:
                        tags.append(":orange[⚠ " + ", ".join(flag_text(f) for f in bad_opts[j]) + "]")
                    lines.append(f"{'ABCDEFGH'[j]}. {o}" + (" &nbsp; " + " · ".join(tags) if tags else ""))
                st.markdown("  \n".join(lines))

                for flag in rep.flags:
                    msg = FLAG_HELP.get(flag, flag)
                    if flag == "WRONG_KEY" and g.better_option is not None:
                        msg += f" The book says **{mcq.options[g.better_option]}**, not **{mcq.answer}**."
                    icon = "🔴" if flag in FAIL_FLAGS else "🟡"
                    st.markdown(f"{icon} **{flag_text(flag).capitalize()}**: {msg}")

                if g.evidence and "UNGROUNDED" not in g.flags:
                    st.markdown(f"**📖 Proof from the book** · {page_label(g.page)}")
                    st.markdown(quote(index.pages[g.page].text, g.start, g.end), unsafe_allow_html=True)
                elif g.evidence:
                    st.markdown(f"<span class='gc-muted'>Closest text found ({page_label(g.page)}), but it does not "
                                f"prove the answer:</span>", unsafe_allow_html=True)
                    st.markdown(quote(index.pages[g.page].text, g.start, g.end, context=80), unsafe_allow_html=True)

                with st.popover("Technical details"):
                    dist = {d.index: d for d in rep.distractors}
                    st.dataframe(
                        [{"Option": o, "Key": "✔" if j == mcq.answer_index else "",
                          "Book supports it": round(s, 2),
                          "Believable trap (0-100)": None if dist.get(j) is None else dist[j].plausibility}
                         for j, (o, s) in enumerate(zip(mcq.options, g.option_support))],
                        hide_index=True,
                        column_config={
                            "Book supports it": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.2f"),
                            "Believable trap (0-100)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f"),
                        },
                    )
                    st.caption(f"similarity {g.similarity:.2f} · supports {g.entailment:.2f} · contradicts "
                               f"{g.contradiction:.2f} · grounding score {g.score:.2f} (0.4 × similarity + 0.6 × supports)")
                    if mcq.source_passage and mcq.source_passage in passage_by_id:
                        cited = passage_by_id[mcq.source_passage]
                        same = cited.page == g.page and cited.start <= g.end and g.start <= cited.end
                        st.markdown(f"Gemini says it used **{cited.id}** ({page_label(cited.page)}): "
                                    + ("✅ the checker found its proof in that same passage" if same
                                       else f"⚠️ the checker found its proof elsewhere ({page_label(g.page)})"))
                    if mcq.explanation:
                        st.caption(f"Writer's reason: {mcq.explanation}")
        if shown == 0:
            st.info("No questions match this filter.")

    # -- coverage
    with tab_cov:
        TILE = {   # status colours always come with an icon + a word, never colour alone
            "PASS": ("#0aac23", "#ffffff", "✓", "tested, all fine"),
            "WARN": ("#fbb315", "#0b0b0b", "!", "tested, needs a look"),
            "FAIL": ("#dc3c3d", "#ffffff", "✕", "tested, a question failed"),
            "UNTESTED": ("rgba(128,128,128,0.12)", "inherit", "–", "not tested"),
            "EXERCISES": ("transparent", "rgba(128,128,128,0.9)", "·", "exercise page"),
        }
        cov = coverage(index, reports)
        tested, total, untested = cov_summary(cov)
        c1, c2 = st.columns([1, 3])
        c1.metric("Teaching pages tested", f"{tested} / {total}")
        c2.markdown("A quiz can be 100% correct and still skip half the chapter. Each tile is one page; hover for "
                    "details." + (f"\n\n**Never tested:** {', '.join(map(page_label, untested))}." if untested
                                  else "\n\n**Every teaching page is tested.** 🎉"))
        tiles = []
        for p in cov:
            bg, fg, icon, word = TILE[p.status]
            tip = f"{page_label(p.page).capitalize()}: {word}" + (f" ({', '.join(p.questions)})" if p.questions else "") \
                + (f"\n{p.preview}…" if p.preview and p.status != "EXERCISES" else "")
            border = "1px dashed rgba(128,128,128,0.5)" if p.status == "EXERCISES" else "1px solid rgba(128,128,128,0.25)"
            tiles.append(
                f"<div title='{html.escape(tip, quote=True)}' style='width:46px;height:54px;border-radius:6px;"
                f"background:{bg};color:{fg};border:{border};display:flex;flex-direction:column;align-items:center;"
                f"justify-content:center;font:600 13px/1.1 sans-serif;cursor:default'><span>{p.page}</span>"
                f"<span style='font-size:15px'>{icon}</span></div>")
        legend = " ".join(
            f"<span style='display:inline-flex;align-items:center;gap:4px;margin-right:14px'>"
            f"<span style='display:inline-block;width:14px;height:14px;border-radius:3px;background:{bg};"
            f"border:1px solid rgba(128,128,128,0.35);color:{fg};font:700 10px/14px sans-serif;text-align:center'>"
            f"{icon}</span>{word}</span>" for bg, fg, icon, word in TILE.values())
        st.markdown(f"<div style='font-size:13px;margin:6px 0'>{legend}</div>"
                    f"<div style='display:flex;flex-wrap:wrap;gap:3px'>{''.join(tiles)}</div>", unsafe_allow_html=True)
        with st.expander("Coverage as a table"):
            st.dataframe([{"Page": page_label(p.page), "Status": TILE[p.status][3], "Questions": ", ".join(p.questions),
                           "Starts with": p.preview} for p in cov], hide_index=True, width="stretch")

    # -- export
    def report_rows(ms, rs) -> list[dict]:
        return [{"id": m.id, "verdict": r.verdict, "quality": round(r.quality), "question": m.question,
                 "options": " | ".join(m.options), "answer_key": m.answer,
                 "book_supports": m.options[r.grounding.better_option] if r.grounding.better_option is not None else "",
                 "problems": ", ".join(flag_text(f) for f in r.flags),
                 "proof_page": page_label(r.grounding.page) if r.grounding.evidence else "",
                 "proof_sentence": r.grounding.evidence if "UNGROUNDED" not in r.flags else ""}
                for m, r in zip(ms, rs)]

    def to_csv(rows: list[dict]) -> str:
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
        return "﻿" + buf.getvalue()          # BOM: Excel opens Indian-language / ° characters correctly

    with tab_export:
        rows = report_rows(mcqs, reports)
        st.markdown("Download the check results for every question: verdict, problems, and the proof sentence.")
        c1, c2, c3 = st.columns(3)
        c1.download_button("📊 Report (CSV, opens in Excel)", to_csv(rows), "groundcheck_report.csv", "text/csv",
                           width="stretch")
        c2.download_button("🧾 Report (JSON)", json.dumps(rows, indent=2, ensure_ascii=False), "groundcheck_report.json",
                           "application/json", width="stretch")
        c3.download_button("📝 Quiz as checked (JSON)", json.dumps(to_json_list(mcqs), indent=2, ensure_ascii=False),
                           "quiz.json", "application/json", width="stretch")
stepper(3)

# ---- 4. Fix --------------------------------------------------------------------------------------------------------
with st.container(border=True):
    st.subheader("④ Fix with the agent team")
    to_fix = [r for r in reports if r.verdict != "PASS"]
    if not to_fix:
        st.success("Nothing to fix: every question passed. 🎉")
        stepper(4)
        st.stop()

    a1, a2, a3, a4 = st.columns(4)
    a1.markdown("**🔍 Verifier**  \nfinds the problems (offline, no AI guessing)")
    a2.markdown("**🛠 Fixer**  \nGemini rewrites only the flagged questions, from the book's own text")
    a3.markdown(f"**🔁 Re-check**  \nevery fix is checked again, up to {MAX_ROUNDS} rounds")
    a4.markdown("**🔄 Replace**  \nunfixable questions get a new one from an untested page")
    st.caption("Only verified questions end up in the final quiz. Gemini never decides what passes.")

    if not llm.has_key():
        st.info("Add a Gemini API key to .env to let the agent team repair the flagged questions.")
        st.stop()

    include_warn = st.toggle("Also polish 🟡 'check' questions (not only 🔴 failures)", value=True)
    n_target = len(to_fix) if include_warn else n_fail
    run_key = (quiz_key, include_warn)
    if n_target == 0:
        st.info("No 🔴 failures. Switch on the toggle above to polish the 🟡 'check' questions too.")
        st.stop()

    if st.button(f"🛠 Fix {n_target} question(s)", type="primary"):
        with st.status("The agent team is working... (usually 15-60 s)", expanded=True) as status:
            def show(e):
                status.write(f"`{e.seconds:5.1f}s` {ICON.get(e.agent, '•')} **{e.agent}**: {e.message}")
            fix_run = run_fix_loop(mcqs, reports, index, passages, include_warn=include_warn, on_event=show)
            done_trust = trust_score([r for _, r in fix_run.final]) if fix_run.final else 0
            status.update(label=f"Done: trust score {trust:.0f}% → {done_trust:.0f}%", state="complete", expanded=False)
        st.session_state.fix_run = fix_run
        st.session_state.fix_run_key = run_key
        st.session_state.celebrate = True

    fix_run = st.session_state.get("fix_run") if st.session_state.get("fix_run_key") == run_key else None
    if fix_run is None:
        st.stop()

    final = fix_run.final                                     # the safety net left out unverifiable questions
    final_reports = [r for _, r in final]
    new_trust = trust_score(final_reports) if final_reports else 0.0
    n_final_pass = sum(r.verdict == "PASS" for r in final_reports)
    all_pass = bool(final) and n_final_pass == len(final)
    if st.session_state.pop("celebrate", False):
        st.toast(f"Done: trust score {new_trust:.0f}%", icon="✅")
        if all_pass:
            st.balloons()

    if all_pass:
        st.success(f"### ✅ GroundCheck Verified\nAll {len(final)} questions in the final quiz are proved by the chapter.")
    elif final and all(r.verdict != "FAIL" for r in final_reports):
        st.success("### ✅ GroundCheck Verified\nNo question in the final quiz fails. Some 🟡 'check' questions were "
                   "left as they are.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Trust score", f"{new_trust:.0f}%", delta=f"{new_trust - trust:+.0f} points")
    c2.metric("🟢 Pass", n_final_pass, delta=n_final_pass - n_pass)
    c3.metric("Questions in final quiz", f"{len(final)} / {len(mcqs)}")
    c4.metric("Gemini tokens", f"{fix_run.tokens:,}")
    if fix_run.replaced:
        st.info(f"🔄 **Replaced with a new question** (the original couldn't be repaired): {', '.join(fix_run.replaced)}. "
                "The new questions come from pages the quiz didn't test yet.")
    if fix_run.removed:
        st.warning(f"🚫 **Left out** (couldn't be verified after {MAX_ROUNDS} rounds and a replacement): "
                   + ", ".join(f"{m.id} ({', '.join(flag_text(f) for f in r.flags)})" for m, r in fix_run.removed)
                   + ". Nothing unverified reaches students.")

    original = {m.id: (m, r) for m, r in zip(mcqs, reports)}
    changed = [(m, r) for m, r in final if m is not original[m.id][0]]
    tab_final, tab_changes, tab_log = st.tabs(
        [f"✅ Final quiz ({len(final)})", f"🔁 What changed ({len(changed)})", "🧭 Agent timeline"])

    with tab_final:
        c1, c2 = st.columns(2)
        c1.download_button(f"⬇️ Download the verified quiz ({len(final)} questions, JSON)",
                           json.dumps(to_json_list([m for m, _ in final]), indent=2, ensure_ascii=False),
                           "verified_quiz.json", "application/json", type="primary", width="stretch")
        c2.download_button("📊 Download its report (CSV)",
                           to_csv(report_rows([m for m, _ in final], final_reports)),
                           "verified_quiz_report.csv", "text/csv", width="stretch")
        for m, r in final:
            tag = " :violet-badge[new]" if m.id in fix_run.replaced else \
                " :blue-badge[fixed]" if m is not original[m.id][0] else ""
            with st.container(border=True):
                st.markdown(f"{VERDICT_WORD[r.verdict]}{tag} &nbsp; **{m.id}** · {html.escape(m.question)}")
                st.markdown("  \n".join(f"{'ABCD'[j]}. {o}" + (" &nbsp; :green[**✔**]" if j == m.answer_index else "")
                                        for j, o in enumerate(m.options)))

    with tab_changes:
        if not changed:
            st.info("No question was changed.")
        for m_new, r_new in changed:
            m_old, r_old = original[m_new.id]
            kind = "🔄 replaced with a new question" if m_new.id in fix_run.replaced else "🛠 repaired"
            with st.container(border=True):
                st.markdown(f"**{m_new.id}** · {kind} &nbsp; {VERDICT_WORD[r_old.verdict]} → {VERDICT_WORD[r_new.verdict]}")
                left, right = st.columns(2)
                for col, title, m, rep in ((left, "Before", m_old, r_old), (right, "After", m_new, r_new)):
                    col.markdown(f"**{title}**")
                    col.markdown(m.question)
                    col.markdown("  \n".join(f"{'ABCD'[j]}. {o}" + (" &nbsp; :green[**✔**]" if j == m.answer_index else "")
                                             for j, o in enumerate(m.options)))
                    if rep.flags:
                        col.caption("Problems: " + ", ".join(flag_text(f) for f in rep.flags))
                g = r_new.grounding
                if g.evidence:
                    st.markdown(f"**📖 Proof for the new version** · {page_label(g.page)}")
                    st.markdown(quote(index.pages[g.page].text, g.start, g.end, context=120), unsafe_allow_html=True)
                note = m_new.explanation.split("[fix:")[-1].rstrip("]").strip() if "[fix:" in m_new.explanation else ""
                if note:
                    st.caption(f"Fixer's note: {note}")
        rejected = [c for c in fix_run.changes if not c.kept]
        if rejected:
            with st.expander(f"{len(rejected)} attempt(s) rejected by the checker (it doesn't take Gemini's word)"):
                for c in rejected:
                    st.markdown(f"**{c.id}** (round {c.round}): {c.after.question} → {c.after_report.verdict} "
                                f"({', '.join(flag_text(f) for f in c.after_report.flags) or 'not better'})")

    with tab_log:
        for e in fix_run.events:
            st.markdown(f"`{e.seconds:5.1f}s` {ICON.get(e.agent, '•')} **{e.agent}**: {e.message}")
stepper(4)
