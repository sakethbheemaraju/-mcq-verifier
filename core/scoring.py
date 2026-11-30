"""Step 4b: VERDICT. Combine the grounding check and the distractor check into PASS / WARN / FAIL.

FAIL = the question is wrong or unfair: not in the book, wrong answer key, an option repeated.
WARN = usable, but a teacher should look: weak evidence, possibly two right answers, a weak/obvious wrong option,
       a give-away cue, vague wording.
PASS = nothing found.

Quiz trust score = (PASS + 0.5 x WARN) / questions x 100.
"""

from core.models import MCQ, DistractorReport, GroundingResult, QuestionReport

FAIL_FLAGS = {"UNGROUNDED", "CONTRADICTED", "WRONG_KEY", "DUPLICATE_OPTIONS", "NEAR_DUPLICATE"}

# Plain-English explanations (used by the app, the export, and the Fixer agent's prompt)
FLAG_HELP = {
    "UNGROUNDED": "No supporting text found in the chapter. The fact may be made up.",
    "WEAK_GROUNDING": "Only weak support found in the chapter. Check this question by hand.",
    "CONTRADICTED": "The chapter says something different. The answer key is probably wrong.",
    "WRONG_KEY": "The chapter supports a different option than the answer key.",
    "AMBIGUOUS": "Possibly two right answers: the proof sentence also names this wrong option and seems to support it. Check that it is clearly wrong.",
    "PARTLY_TRUE": "A wrong option is partly supported by the chapter. Make sure it is clearly wrong.",
    "NEAR_DUPLICATE": "A wrong option means the same as the correct answer.",
    "DUPLICATE_OPTIONS": "Two options are the same.",
    "TOO_OBVIOUS": "A wrong option is unrelated to the answer, so nobody would pick it.",
    "OFF_TOPIC": "A wrong option is off topic.",
    "WEAK_DISTRACTOR": "A wrong option is not believable enough to test understanding.",
    "LENGTH_CUE": "A wrong option is much shorter/longer than the answer, which gives the answer away.",
    "GRAMMAR_CUE": "A wrong option is a different kind of answer (number vs word, units, capital letter).",
    "LONGEST_ANSWER_CUE": "The correct answer is much longer than the other options, a classic give-away.",
    "META_OPTION": "Uses 'all/none of the above', which is usually weak.",
    "VAGUE_QUESTION": "The question refers to text the student cannot see ('this method', 'the passage').",
}


def verdict_for(flags: list[str]) -> str:
    if FAIL_FLAGS & set(flags):
        return "FAIL"
    return "WARN" if flags else "PASS"


def build_report(mcq: MCQ, g: GroundingResult, distractors: list[DistractorReport], q_flags: list[str]) -> QuestionReport:
    flags = list(g.flags)
    for d in distractors:
        flags += [f for f in d.flags if f not in flags]
    flags += [f for f in q_flags if f not in flags]
    verdict = verdict_for(flags)

    avg_plaus = sum(d.plausibility for d in distractors) / len(distractors) if distractors else 0.0
    quality = 0.6 * (100 * g.score) + 0.4 * avg_plaus
    if verdict == "FAIL":
        quality = min(quality, 39.0)
    elif verdict == "WARN":
        quality = min(quality, 74.0)
    return QuestionReport(id=mcq.id, verdict=verdict, flags=flags, grounding=g,
                          distractors=distractors, quality=round(quality, 1))


def verdicts(mcqs: list[MCQ], results: list[GroundingResult], analysed) -> list[QuestionReport]:
    return [build_report(m, g, d, q) for m, g, (d, q) in zip(mcqs, results, analysed)]


def trust_score(reports: list[QuestionReport]) -> float:
    if not reports:
        return 0.0
    passed = sum(r.verdict == "PASS" for r in reports)
    warned = sum(r.verdict == "WARN" for r in reports)
    return round(100 * (passed + 0.5 * warned) / len(reports), 1)
