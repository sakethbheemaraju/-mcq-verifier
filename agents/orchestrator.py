"""ORCHESTRATOR: runs the agent team and records what each agent did (the "agent timeline").

    Verifier  -> finds the problems (no LLM: retrieval + NLI + rules, so it cannot hallucinate)
    Fixer     -> Gemini rewrites ONLY the flagged questions, from the exact textbook text
    Verifier  -> checks every fix again; a fix is kept only if it is better than the original
    (repeat for at most MAX_ROUNDS rounds, then stop)

Gemini never decides PASS/FAIL. Only the verifier does.
"""

import time
from dataclasses import dataclass, field
from typing import Callable

from agents import llm
from agents.fixer import fix_batch
from core.distractors import analyse
from core.grounding import ChapterIndex, ground
from core.models import MCQ, Passage, QuestionReport
from core.scoring import build_report

MAX_ROUNDS = 2
RANK = {"FAIL": 0, "WARN": 1, "PASS": 2}


@dataclass
class Event:
    agent: str        # "Verifier" / "Fixer" / "Orchestrator"
    message: str
    seconds: float    # time since the run started


@dataclass
class Change:
    id: str
    round: int
    before: MCQ
    before_report: QuestionReport
    after: MCQ
    after_report: QuestionReport
    kept: bool        # True: the fix was better and replaced the original


@dataclass
class FixRun:
    mcqs: list[MCQ]
    reports: list[QuestionReport]
    changes: list[Change] = field(default_factory=list)
    events: list[Event] = field(default_factory=list)
    tokens: int = 0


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


def run_fix_loop(mcqs: list[MCQ], reports: list[QuestionReport], index: ChapterIndex, passages: list[Passage],
                 include_warn: bool = True, on_event: Callable[[Event], None] | None = None) -> FixRun:
    t0 = time.time()
    tokens0 = llm.usage.total
    run = FixRun(mcqs=list(mcqs), reports=list(reports))

    def log(agent: str, message: str):
        e = Event(agent, message, round(time.time() - t0, 1))
        run.events.append(e)
        if on_event:
            on_event(e)

    log("Verifier", f"Checked {len(mcqs)} questions: {_summary(run.reports)}")
    for rnd in range(1, MAX_ROUNDS + 1):
        wanted = {"FAIL", "WARN"} if include_warn else {"FAIL"}
        targets = [i for i, r in enumerate(run.reports) if r.verdict in wanted]
        if not targets:
            log("Orchestrator", "Nothing left to fix.")
            break
        ids = ", ".join(run.mcqs[i].id for i in targets)
        log("Fixer", f"Round {rnd}: asking Gemini to repair {len(targets)} question(s): {ids}")
        try:
            fixed = fix_batch([(run.mcqs[i], run.reports[i]) for i in targets], index, passages)
        except llm.LLMError as e:
            log("Orchestrator", f"Gemini is not available ({e}). Stopping; the verified results above still stand.")
            break
        log("Fixer", f"Gemini returned {len(fixed)} repaired question(s) via {llm.model_name()}"
                     + (f" (tried: {', '.join(llm.trail)})" if len(llm.trail) > 1 else ""))

        improved = 0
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
                improved += 1
                log("Verifier", f"{mcq.id}: re-checked {arrow} (quality {old.quality:.0f} → {new.quality:.0f}) ✅ fix kept")
            else:
                log("Verifier", f"{mcq.id}: re-checked {arrow}, not better ❌ original kept")
        log("Verifier", f"After round {rnd}: {_summary(run.reports)}")
        if improved == 0:
            log("Orchestrator", "No question improved in this round, stopping.")
            break
    run.tokens = llm.usage.total - tokens0
    log("Orchestrator", f"Done in {time.time() - t0:.0f} s, {run.tokens:,} Gemini tokens used.")
    return run
