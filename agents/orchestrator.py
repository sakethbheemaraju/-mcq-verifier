"""ORCHESTRATOR: runs the agent team and records what each agent did (the "agent timeline").

    Verifier   -> finds the problems (no LLM: retrieval + NLI + rules, so it cannot hallucinate)
    Fixer      -> Gemini rewrites ONLY the flagged questions, from the exact textbook text
    Verifier   -> checks every fix again; a fix is kept only if it is better than the original
                  (up to MAX_ROUNDS rounds; every rejected fix goes back to Gemini WITH the reason,
                   so the next try is different)
    Replacer   -> a question that still is not PASS is replaced by a NEW question written from a chapter
                  passage the quiz does not test yet; kept only if the verifier passes it
    Safety net -> anything still unverified is left OUT of the final quiz (and listed), so the quiz a
                  teacher downloads contains only verified questions

Gemini never decides PASS/FAIL. Only the verifier does.
"""

import time
from dataclasses import dataclass, field
from typing import Callable

from agents import llm
from agents.fixer import fix_batch
from agents.generator import generate_quiz, passage_quality
from core.distractors import analyse
from core.grounding import ChapterIndex, ground
from core.models import MCQ, Passage, QuestionReport
from core.scoring import build_report

MAX_ROUNDS = 4        # fix rounds (each round = ONE Gemini call for all open questions)
REPLACE_TRIES = 2     # new-question attempts for questions that cannot be repaired
RANK = {"FAIL": 0, "WARN": 1, "PASS": 2}


@dataclass
class Event:
    agent: str        # "Verifier" / "Fixer" / "Replacer" / "Orchestrator"
    message: str
    seconds: float    # time since the run started


@dataclass
class Change:
    id: str
    round: int        # fix round; MAX_ROUNDS + n = replacement attempt n
    before: MCQ
    before_report: QuestionReport
    after: MCQ
    after_report: QuestionReport
    kept: bool        # True: the fix was better and replaced the original
    kind: str = "fix"  # "fix" or "replace"


@dataclass
class FixRun:
    mcqs: list[MCQ]
    reports: list[QuestionReport]
    changes: list[Change] = field(default_factory=list)
    events: list[Event] = field(default_factory=list)
    tokens: int = 0
    replaced: list[str] = field(default_factory=list)                         # ids that got a brand-new question
    removed: list[tuple[MCQ, QuestionReport]] = field(default_factory=list)   # could not be verified: left out

    @property
    def final(self) -> list[tuple[MCQ, QuestionReport]]:
        """The quiz to hand out: every question except the ones the safety net left out."""
        gone = {m.id for m, _ in self.removed}
        return [(m, r) for m, r in zip(self.mcqs, self.reports) if m.id not in gone]


def verify_one(mcq: MCQ, index: ChapterIndex) -> QuestionReport:
    g = ground(mcq, index)
    d, q = analyse(mcq, g, index)
    return build_report(mcq, g, d, q)


def better(new: QuestionReport, old: QuestionReport) -> bool:
    if RANK[new.verdict] != RANK[old.verdict]:
        return RANK[new.verdict] > RANK[old.verdict]
    return new.quality > old.quality + 5      # same verdict: only if clearly better


def _summary(reports: list[QuestionReport]) -> str:
    c = {v: sum(r.verdict == v for r in reports) for v in ("PASS", "WARN", "FAIL")}
    return f"🟢 {c['PASS']} pass · 🟡 {c['WARN']} check · 🔴 {c['FAIL']} fail"


def _overlaps(page: int, start: int, end: int, spans: list[tuple[int, int, int]]) -> bool:
    return any(page == p and start < e and s < end for p, s, e in spans)


def _replace(run: FixRun, targets: list[int], index: ChapterIndex, passages: list[Passage], log) -> None:
    """Write brand-new questions for the slots that could not be repaired, from passages no other question
    uses. A new question is kept only if the verifier PASSES it and it does not test the same sentence
    as another question in the quiz."""
    keep_ids = {run.mcqs[i].id for i in range(len(run.mcqs)) if i not in targets}
    used = [(r.grounding.page, r.grounding.start, r.grounding.end)
            for m, r in zip(run.mcqs, run.reports) if m.id in keep_ids and r.grounding.evidence]
    remaining = list(targets)
    for attempt in range(1, REPLACE_TRIES + 1):
        if not remaining:
            break
        free = [p for p in passages if passage_quality(p) > 0 and not _overlaps(p.page, p.start, p.end, used)]
        if not free:
            log("Replacer", "No unused teaching passage left in the chapter to write a new question from.")
            break
        n = min(len(remaining) + 2, len(free))           # a few spare questions in case some fail
        ids = ", ".join(run.mcqs[i].id for i in remaining)
        log("Replacer", f"Attempt {attempt}: {ids} could not be repaired. Asking Gemini for {n} NEW question(s) "
                        f"from chapter passages the quiz does not test yet")
        try:
            new_qs = generate_quiz(free, n=n, seed=attempt)
        except (llm.LLMError, ValueError) as e:
            log("Orchestrator", f"Could not get new questions ({e}).")
            break
        for q in new_qs:
            if not remaining:
                break
            i = remaining[0]
            q.id = run.mcqs[i].id                       # the new question takes over the slot and its id
            rep = verify_one(q, index)
            g = rep.grounding
            if rep.verdict != "PASS":
                log("Verifier", f"New question rejected ({rep.verdict}: {', '.join(rep.flags)}): {q.question[:70]}")
                continue
            if _overlaps(g.page, g.start, g.end, used):
                log("Verifier", f"New question rejected (tests the same sentence as another question): {q.question[:70]}")
                continue
            old_m, old_r = run.mcqs[i], run.reports[i]
            run.changes.append(Change(q.id, MAX_ROUNDS + attempt, old_m, old_r, q, rep, True, kind="replace"))
            run.mcqs[i], run.reports[i] = q, rep
            run.replaced.append(q.id)
            used.append((g.page, g.start, g.end))
            remaining.pop(0)
            log("Verifier", f"{q.id}: replaced by a new question, re-checked {old_r.verdict} → PASS ✅ "
                            f"({index.pages[g.page].label})")


def run_fix_loop(mcqs: list[MCQ], reports: list[QuestionReport], index: ChapterIndex, passages: list[Passage],
                 include_warn: bool = True, on_event: Callable[[Event], None] | None = None) -> FixRun:
    t0 = time.time()
    tokens0 = llm.usage.total
    run = FixRun(mcqs=list(mcqs), reports=list(reports))
    wanted = {"FAIL", "WARN"} if include_warn else {"FAIL"}

    def log(agent: str, message: str):
        e = Event(agent, message, round(time.time() - t0, 1))
        run.events.append(e)
        if on_event:
            on_event(e)

    def open_targets() -> list[int]:
        return [i for i, r in enumerate(run.reports) if r.verdict in wanted]

    log("Verifier", f"Checked {len(mcqs)} questions: {_summary(run.reports)}")
    history: dict[str, list[tuple[MCQ, QuestionReport]]] = {}   # rejected fixes per question, shown to Gemini
    gemini_ok = True
    for rnd in range(1, MAX_ROUNDS + 1):
        targets = open_targets()
        if not targets:
            break
        ids = ", ".join(run.mcqs[i].id for i in targets)
        log("Fixer", f"Round {rnd}: asking Gemini to repair {len(targets)} question(s): {ids}"
                     + (" (told why its earlier fixes were rejected)" if rnd > 1 else ""))
        try:
            fixed = fix_batch([(run.mcqs[i], run.reports[i]) for i in targets], index, passages, history,
                              temperature=min(0.4 + 0.2 * (rnd - 1), 1.0))    # a bit more variety each round
        except llm.LLMError as e:
            log("Orchestrator", f"Gemini is not available ({e}). Stopping; the verified results above still stand.")
            gemini_ok = False
            break
        log("Fixer", f"Gemini returned {len(fixed)} repaired question(s) via {llm.model_name()}"
                     + (f" (tried: {', '.join(llm.trail)})" if len(llm.trail) > 1 else ""))

        for i in targets:
            mcq, old = run.mcqs[i], run.reports[i]
            new_mcq = fixed.get(mcq.id)
            if new_mcq is None:
                log("Verifier", f"{mcq.id}: no usable fix returned, keeping the original")
                continue
            new = verify_one(new_mcq, index)
            keep = better(new, old)
            run.changes.append(Change(mcq.id, rnd, mcq, old, new_mcq, new, keep))
            arrow = f"{old.verdict} → {new.verdict}"
            if keep:
                run.mcqs[i], run.reports[i] = new_mcq, new
                log("Verifier", f"{mcq.id}: re-checked {arrow} (quality {old.quality:.0f} → {new.quality:.0f}) ✅ fix kept")
            else:
                log("Verifier", f"{mcq.id}: re-checked {arrow}, not better ❌ original kept")
            if new.verdict != "PASS":
                history.setdefault(mcq.id, []).append((new_mcq, new))    # next round: Gemini sees why
        log("Verifier", f"After round {rnd}: {_summary(run.reports)}")

    if gemini_ok and open_targets():
        _replace(run, open_targets(), index, passages, log)

    # Safety net: never hand out a question the verifier could not prove
    run.removed = [(run.mcqs[i], run.reports[i]) for i in open_targets()]
    if run.removed:
        log("Orchestrator", f"Left OUT of the final quiz because they could not be verified: "
                            f"{', '.join(m.id for m, _ in run.removed)}.")
    all_pass = all(r.verdict == "PASS" for _, r in run.final)
    log("Orchestrator", f"Final quiz: {len(run.final)} question(s), "
                        + ("every one PASSED the checker." if all_pass else f"none failing ({_summary([r for _, r in run.final])})."))
    run.tokens = llm.usage.total - tokens0
    log("Orchestrator", f"Done in {time.time() - t0:.0f} s, {run.tokens:,} Gemini tokens used.")
    return run
