"""Coverage map: which pages of the chapter does the quiz actually test?

A quiz can be 100% correct and still be bad: if all questions come from pages 3-4, the student is never
tested on distillation or colloids. For each page we record which questions use it as evidence and the
worst verdict among them. Exercise pages (mostly questions for students) are marked separately.
"""

import re
from dataclasses import dataclass, field

from core.grounding import ChapterIndex
from core.models import QuestionReport

RANK = {"PASS": 0, "WARN": 1, "FAIL": 2}


@dataclass
class PageCoverage:
    page: int
    status: str                 # PASS / WARN / FAIL (worst question on this page), UNTESTED, EXERCISES
    questions: list[str] = field(default_factory=list)   # "q3 PASS"
    preview: str = ""           # first words of the page's teaching text


_EXERCISE_HEADING = re.compile(r"\b(exercises|revise,? reflect|let us reflect|end[- ]of[- ]chapter questions)\b", re.I)
# "1. Which of the following..." near the top of the page. Activity steps ("Activity 5.7: Let us explore 1. Take...")
# also start with "1.", so the first word must be a question / instruction word.
_STARTS_WITH_Q1 = re.compile(
    r"^(?:.{0,60}?\s)?1\.\s+(?:Which|What|Why|How|Choose|State|Name|Define|Explain|Fill|Match|Identify|Give|"
    r"Write|Describe|Classify|Distinguish|Differentiate|List|Answer|Read|Select|Tick|Complete)\b")


def exercise_start(index: ChapterIndex, numbers: list[int] | None = None) -> int | None:
    """The page where the end-of-chapter exercises begin: in the second half of the chapter, the first page
    that has an 'Exercises' heading or starts with question '1.' (NCERT sample: page 19)."""
    numbers = sorted(numbers if numbers is not None else index.pages)
    for no in numbers[len(numbers) // 2:]:
        text = index.pages[no].text
        if _EXERCISE_HEADING.search(text[:300]) or _STARTS_WITH_Q1.match(text):
            return no
    return None


def teaching_pages(index: ChapterIndex) -> dict[int, bool]:
    """True for pages with teaching text; False for the exercise section and near-empty pages.
    With several PDFs, each file is its own chapter with its own exercise section."""
    files: dict[str, list[int]] = {}
    for no, page in index.pages.items():
        files.setdefault(page.source, []).append(no)
    out = {}
    for numbers in files.values():
        start = exercise_start(index, numbers)
        for no in numbers:
            out[no] = len(index.pages[no].text) > 200 and (start is None or no < start)
    return out


def coverage(index: ChapterIndex, reports: list[QuestionReport]) -> list[PageCoverage]:
    teaching = teaching_pages(index)
    by_page: dict[int, list[QuestionReport]] = {}
    for r in reports:
        if r.grounding.evidence and "UNGROUNDED" not in r.grounding.flags:   # made-up questions test no page
            by_page.setdefault(r.grounding.page, []).append(r)

    out = []
    for no in sorted(index.pages):
        qs = by_page.get(no, [])
        if qs:
            status = max((q.verdict for q in qs), key=RANK.get)
        else:
            status = "UNTESTED" if teaching[no] else "EXERCISES"
        first = next((s.text for s in index.sentences if s.page == no and s.evidence_ok and len(s.text) > 40), "")
        out.append(PageCoverage(no, status, [f"{q.id} {q.verdict}" for q in qs], first[:90]))
    return out


def summary(pages: list[PageCoverage]) -> tuple[int, int, list[int]]:
    """(teaching pages tested, teaching pages total, untested teaching pages)."""
    teach = [p for p in pages if p.status != "EXERCISES"]
    untested = [p.page for p in teach if p.status == "UNTESTED"]
    return len(teach) - len(untested), len(teach), untested
