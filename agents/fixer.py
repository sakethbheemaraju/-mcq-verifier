"""FIXER AGENT: flagged MCQs + what is wrong + the source text -> repaired MCQs, written by Gemini.

Gemini never decides whether a question is good: it only rewrites. The verifier checks every fix again
(agents/orchestrator.py), and a fix is kept only if it scores better than the original.

All flagged questions go to Gemini in ONE request (faster and cheaper than one request per question).
"""

import numpy as np
from pydantic import BaseModel, Field

from agents.generator import passage_quality
from agents.llm import ask_json
from core.embed import encode
from core.grounding import ChapterIndex
from core.models import MCQ, Passage, QuestionReport
from core.scoring import FLAG_HELP

CONTEXT_CHARS = 450   # text kept before/after the evidence sentence


class FixedMCQ(BaseModel):
    id: str = Field(description="the id of the question being fixed, unchanged")
    question: str
    options: list[str] = Field(description="exactly 4 options")
    answer_index: int = Field(description="index 0-3 of the correct option")
    explanation: str = Field(description="one sentence: why the answer is correct, quoting the source")
    change_note: str = Field(description="one short sentence: what you changed and why")


def source_for(mcq: MCQ, rep: QuestionReport, index: ChapterIndex, passages: list[Passage]) -> tuple[str, int, str | None]:
    """The textbook text the fix must be based on: (text, page, passage id or None)."""
    g = rep.grounding
    if g.evidence and "UNGROUNDED" not in g.flags:
        page = index.pages[g.page].text
        a, b = max(0, g.start - CONTEXT_CHARS), min(len(page), g.end + CONTEXT_CHARS)
        pid = next((p.id for p in passages if p.page == g.page and p.start <= g.start < p.end), None)
        return page[a:b], g.page, pid
    # made-up question: use the best teaching passage on the same topic, so the fix becomes a real question
    by_id = {p.id: p for p in passages}
    if mcq.source_passage in by_id:
        p = by_id[mcq.source_passage]
        return p.text, p.page, p.id
    q = encode([mcq.question + " " + mcq.answer])[0]
    scores = index.passage_vecs @ q
    for i in np.argsort(-scores):
        p = index.passages[int(i)]
        if passage_quality(p) > 0:
            return p.text, p.page, p.id
    p = index.passages[int(np.argmax(scores))]
    return p.text, p.page, p.id


def problems_in_words(mcq: MCQ, rep: QuestionReport) -> list[str]:
    """The verifier's findings as instructions Gemini can act on."""
    out = []
    g = rep.grounding
    for flag in rep.flags:
        text = FLAG_HELP.get(flag, flag)
        opts = [d.option for d in rep.distractors if flag in d.flags]
        if flag == "WRONG_KEY" and g.better_option is not None:
            text += f' The source supports "{mcq.options[g.better_option]}", not "{mcq.answer}". Make the answer key match the source.'
        elif flag == "UNGROUNDED":
            text += " Write a NEW question on the closest topic that IS answered by the source text."
        elif flag == "CONTRADICTED":
            text += " Make the question and the answer agree with the source text."
        elif flag in {"TOO_OBVIOUS", "WEAK_DISTRACTOR", "OFF_TOPIC"} and opts:
            text += f" Replace {', '.join(repr(o) for o in opts)} with believable wrong answers of the same kind, " \
                    "e.g. other terms from the same chapter."
        elif flag == "AMBIGUOUS" and opts:
            text += f" Replace {', '.join(repr(o) for o in opts)} with an option that is clearly wrong according to the source."
        elif flag in {"NEAR_DUPLICATE", "DUPLICATE_OPTIONS"}:
            text += " Replace the repeated option with a different believable wrong answer."
        elif flag == "META_OPTION":
            text += " Replace the 'all/none/both' option with a specific wrong answer."
        elif flag == "VAGUE_QUESTION":
            text += " Name the exact thing being asked about; the student never sees the source text."
        elif flag == "LONGEST_ANSWER_CUE":
            text += " Make all four options about the same length."
        elif flag == "GRAMMAR_CUE" and opts:
            text += f" Rewrite {', '.join(repr(o) for o in opts)} to be the same kind of answer as the correct one (same units/format)."
        out.append(f"- {flag}: {text}")
    return out


def _attempts_in_words(history: list[tuple[MCQ, QuestionReport]]) -> str:
    """Earlier fixes the checker rejected, and why: so Gemini does not repeat the same mistake."""
    if not history:
        return ""
    lines = ["\n\nYour EARLIER fixes for this question were REJECTED by the checker. Do something different:"]
    for n, (m, r) in enumerate(history, 1):
        opts = " | ".join(f"{o}{' (key)' if i == m.answer_index else ''}" for i, o in enumerate(m.options))
        lines.append(f"  Attempt {n}: {m.question}  [{opts}]")
        lines += [f"    {p}" for p in problems_in_words(m, r)] or ["    - not better than the original"]
    return "\n".join(lines)


def build_prompt(items: list[tuple[MCQ, QuestionReport, str, int]],
                 history: dict[str, list[tuple[MCQ, QuestionReport]]] | None = None) -> str:
    history = history or {}
    blocks = []
    for mcq, rep, source, page in items:
        opts = "\n".join(f"  {i}. {o}{'   <- current answer key' if i == mcq.answer_index else ''}"
                         for i, o in enumerate(mcq.options))
        blocks.append(
            f"### Question {mcq.id}\n{mcq.question}\n{opts}\n\nProblems found by the checker:\n"
            + "\n".join(problems_in_words(mcq, rep))
            + _attempts_in_words(history.get(mcq.id, []))
            + f"\n\nSource text (textbook page {page}):\n\"\"\"{source}\"\"\""
        )
    return f"""You repair multiple-choice questions for a school quiz. An automatic checker compared each question
with the textbook and found the problems listed. Fix ONLY those problems; keep everything that is fine.

Rules:
- The correct answer must be stated in the source text given for that question. Use no outside facts.
- The checker proves each question with ONE sentence of the source. Build the question on one clear sentence and
  use that sentence's own words for the correct answer (copy the term exactly as the book writes it).
- If the question cannot be fixed with the source (e.g. it asks about something the source never says), write a NEW
  question about a fact that IS stated in the source.
- Exactly 4 options. One is correct; the other three are believable wrong answers of the same kind, similar length
  and grammar, about the same topic, and clearly wrong according to the source.
- Never use "all of the above", "none of the above", "both ..." or joke options.
- The student never sees the source text: never write "the passage", "the text" or "this method".
- Keep the same id. answer_index is 0-3. change_note: one short sentence saying what you changed.

{chr(10).join(blocks)}
"""


def fix_batch(targets: list[tuple[MCQ, QuestionReport]], index: ChapterIndex, passages: list[Passage],
              history: dict[str, list[tuple[MCQ, QuestionReport]]] | None = None,
              temperature: float = 0.4) -> dict[str, MCQ]:
    """Returns {question id: repaired MCQ}. Broken answers from Gemini are skipped.
    history: earlier rejected fixes per question id (shown to Gemini with the reasons)."""
    items, pids = [], {}
    for mcq, rep in targets:
        source, page, pid = source_for(mcq, rep, index, passages)
        items.append((mcq, rep, source, page))
        pids[mcq.id] = pid
    raw = ask_json(build_prompt(items, history), list[FixedMCQ], temperature=temperature)

    wanted = {m.id for m, _ in targets}
    out = {}
    for f in raw:
        options = [o.strip() for o in f.options if o and o.strip()]
        if f.id not in wanted or len(options) != 4 or len({o.lower() for o in options}) != 4:
            continue
        if not 0 <= f.answer_index < 4 or not f.question.strip():
            continue
        out[f.id] = MCQ(
            id=f.id, question=f.question.strip(), options=options, answer_index=f.answer_index,
            source_passage=pids.get(f.id), explanation=f"{f.explanation.strip()} [fix: {f.change_note.strip()}]",
        )
    return out
