"""GENERATOR AGENT: chapter passages -> MCQs, written by Gemini.

  1 pick   good teaching passages, spread across the chapter (skip activity steps, exercises, figure labels)
  2 ask    Gemini for ONE MCQ per passage, answerable only from that passage, in a fixed JSON shape
  3 clean  drop broken questions, shuffle options so the answer is not always "A"
The questions then go through the same checker as any human-written quiz.
"""

import random
import re

from pydantic import BaseModel, Field

from agents.llm import ask_json
from core.models import MCQ, Passage

MIN_CHARS, MAX_CHARS = 180, 900

# Signs of real teaching text (definitions, facts, numbers)
_GOOD = re.compile(
    r"\b(is called|are called|is known as|known as|is termed|is a |are |used to|used for|because|"
    r"depends on|consists of|example)\b|%|°C|\bnm\b",
    re.I,
)
# Signs of text that makes bad questions
_BAD = re.compile(
    r"\b(Activity|Pause and Ponder|Think as a Scientist|Safety first|Fig\.|Example \d|Answer:|Table \d|"
    r"Mathematically|Massof|Volumeof)\b|^\s*\d+\.\s|×",   # worked examples / broken formulas / tables
    re.I,
)
_STEP = re.compile(r"(?:^|\s)\d{1,2}\.\s+[A-Z]")   # numbered steps: "1. Take ..." "2. Mark ..."


class GeneratedMCQ(BaseModel):
    passage_id: str = Field(description="id of the passage the question is based on, e.g. p12")
    question: str
    options: list[str] = Field(description="exactly 4 options")
    answer_index: int = Field(description="index 0-3 of the correct option")
    explanation: str = Field(description="one sentence: why the answer is correct, quoting the passage")


def passage_quality(p: Passage) -> float:
    """Higher = better teaching text for a question."""
    text = p.text
    if not MIN_CHARS <= len(text) <= MAX_CHARS:
        return -1
    score = len(_GOOD.findall(text)) * 1.0
    score -= len(_BAD.findall(text)) * 2.0
    score -= len(_STEP.findall(text)) * 1.5
    score -= text.count("?") * 1.0           # exercise / "think about it" questions
    score -= text.count("_____") * 3.0       # fill-in-the-blank exercises
    digits = sum(c.isdigit() for c in text) / len(text)
    if digits > 0.08:                        # number tables and calculations, not ideas
        score -= 10
    return score


def pick_passages(passages: list[Passage], n: int, seed: int = 0) -> list[Passage]:
    """The n best passages, at most one per page first (spread), never two overlapping ones."""
    rng = random.Random(seed)
    good = [p for p in passages if passage_quality(p) > 0]
    good.sort(key=lambda p: (-passage_quality(p), rng.random()))

    chosen: list[Passage] = []
    used_pages: set[int] = set()

    def overlaps(p):
        return any(c.page == p.page and c.start < p.end and p.start < c.end for c in chosen)

    for one_per_page in (True, False):           # first pass: spread over pages; second: fill up
        for p in good:
            if len(chosen) >= n:
                break
            if p in chosen or overlaps(p) or (one_per_page and p.page in used_pages):
                continue
            chosen.append(p)
            used_pages.add(p.page)
    return sorted(chosen, key=lambda p: (p.page, p.start))


def build_prompt(passages: list[Passage]) -> str:
    blocks = "\n\n".join(f"[{p.id}] (page {p.page})\n{p.text}" for p in passages)
    return f"""You are writing a multiple-choice practice quiz for school students from their textbook.

Write exactly ONE question for EACH passage below ({len(passages)} questions in total).

Rules:
- The question must be answerable ONLY from its own passage. Do not use outside facts.
- Test understanding of a key fact or idea, not trivia like figure numbers or page numbers.
- The correct answer must be stated in the passage itself (a fact, definition, example or number written there).
  Prefer "what / which / how much" questions. Avoid "why" or "primary purpose" questions whose answer
  the passage does not state in words.
- Students will NOT see the passage: never write "the passage", "according to the text", "this method" or
  "the above". Name the thing you ask about (e.g. "distillation", not "this separation method").
- Exactly 4 options. One is correct; the other three are plausible wrong answers:
  same type, similar length and the same grammar as the correct answer, about the same topic.
  Never use "all of the above" or "none of the above". Never use joke options.
- answer_index is the index (0-3) of the correct option.
- passage_id is the id in square brackets of the passage you used.
- explanation: one sentence saying why the answer is correct, using words from the passage.

Passages:

{blocks}
"""


def generate_quiz(passages: list[Passage], n: int = 8, seed: int = 0) -> list[MCQ]:
    chosen = pick_passages(passages, n, seed)
    if not chosen:
        raise ValueError("No suitable passages found in this chapter to write questions from.")
    raw = ask_json(build_prompt(chosen), list[GeneratedMCQ])

    valid_ids = {p.id for p in chosen}
    rng = random.Random(seed)
    mcqs = []
    for item in raw:
        options = [o.strip() for o in item.options if o and o.strip()]
        if len(options) != 4 or len(set(o.lower() for o in options)) != 4:
            continue                                   # broken: wrong number of / duplicate options
        if not 0 <= item.answer_index < 4 or not item.question.strip():
            continue
        answer = options[item.answer_index]
        rng.shuffle(options)                           # the answer should not always be "A"
        mcqs.append(
            MCQ(
                id=f"g{len(mcqs) + 1}",
                question=item.question.strip(),
                options=options,
                answer_index=options.index(answer),
                source_passage=item.passage_id if item.passage_id in valid_ids else None,
                explanation=item.explanation.strip(),
            )
        )
    if not mcqs:
        raise ValueError("Gemini returned no usable questions. Try again.")
    return mcqs


def to_json_list(mcqs: list[MCQ]) -> list[dict]:
    """Same format as an uploaded quiz file (so a generated quiz can be downloaded and re-uploaded)."""
    return [
        {"id": m.id, "question": m.question, "options": m.options, "answer_index": m.answer_index,
         **({"source_passage": m.source_passage} if m.source_passage else {}),
         **({"explanation": m.explanation} if m.explanation else {})}
        for m in mcqs
    ]
