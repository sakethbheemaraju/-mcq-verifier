"""Accuracy test: how often is the checker right?

    python eval/run_eval.py                  # eval/labeled_set.json
    python eval/run_eval.py other_set.json

Every question in the labeled set has a human label ("_label"):
    GOOD           correct question, the checker should NOT fail it
    WRONG_KEY      answer key is wrong, should FAIL with WRONG_KEY / CONTRADICTED
    HALLUCINATION  fact is not in the chapter, should FAIL with UNGROUNDED
    BAD_DISTRACTOR silly / duplicate wrong options, should get TOO_OBVIOUS / DUPLICATE_OPTIONS / NEAR_DUPLICATE

Labels were written from the chapter text BEFORE running the checker on these questions, and none of them were used
while building the checker. Options are shuffled with a fixed seed so the right answer is not always "A".
Writes eval/results_<set>.json and eval/RESULTS_<set>.md.
"""

import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.distractors import analyse_all  # noqa: E402
from core.grounding import ChapterIndex, ground_all  # noqa: E402
from core.ingest import ingest  # noqa: E402
from core.models import MCQ  # noqa: E402
from core.scoring import verdicts  # noqa: E402

DISTRACTOR_FLAGS = {"TOO_OBVIOUS", "DUPLICATE_OPTIONS", "NEAR_DUPLICATE"}
EXPECTED = {
    "WRONG_KEY": {"WRONG_KEY", "CONTRADICTED"},
    "HALLUCINATION": {"UNGROUNDED"},
    "BAD_DISTRACTOR": DISTRACTOR_FLAGS,
}


def shuffled(item: dict, rng: random.Random) -> tuple[MCQ, int | None]:
    order = list(range(len(item["options"])))
    rng.shuffle(order)
    options = [item["options"][i] for i in order]
    key = order.index(item["answer_index"])
    true = order.index(item["_true_answer"]) if "_true_answer" in item else None
    return MCQ(item["id"], item["question"], options, key), true


def judge(label: str, verdict: str, flags: list[str]) -> tuple[bool, bool]:
    """(caught_or_passed_correctly, right_reason)"""
    if label == "GOOD":
        ok = verdict != "FAIL"
        return ok, ok
    want = EXPECTED[label]
    if label == "BAD_DISTRACTOR":
        hit = bool(want & set(flags))
        return hit, hit
    return verdict == "FAIL", bool(want & set(flags))


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "eval/labeled_set.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    rng = random.Random(42)
    pairs = [shuffled(q, rng) for q in raw]
    mcqs = [m for m, _ in pairs]

    pages, passages = ingest(ROOT / "data/samples/chapter.pdf")
    index = ChapterIndex(pages, passages)
    t0 = time.time()
    results = ground_all(mcqs, index)
    reports = verdicts(mcqs, results, analyse_all(mcqs, results, index))
    seconds = time.time() - t0

    rows = []
    for item, (m, true), r in zip(raw, pairs, reports):
        label = item["_label"]
        ok, reason = judge(label, r.verdict, r.flags)
        fixed_key = None
        if label == "WRONG_KEY":
            fixed_key = r.grounding.better_option == true
        rows.append({"id": m.id, "label": label, "verdict": r.verdict, "flags": r.flags, "page": r.grounding.page,
                     "label_page": item.get("_page"), "correct": ok, "right_reason": reason,
                     "suggested_right_answer": fixed_key, "question": m.question})

    # ---- numbers ---------------------------------------------------------------------------------------------
    bad = [x for x in rows if x["label"] != "GOOD"]
    good = [x for x in rows if x["label"] == "GOOD"]
    overall = sum(x["correct"] for x in rows) / len(rows)
    caught = sum(x["correct"] for x in bad)
    false_alarms = sum(not x["correct"] for x in good)
    strict_pass = sum(x["verdict"] == "PASS" for x in good)
    page_ok = [x for x in good if x["label_page"]]
    page_hits = sum(x["page"] == x["label_page"] for x in page_ok)
    by_label = {}
    for lab in ["GOOD", "WRONG_KEY", "HALLUCINATION", "BAD_DISTRACTOR"]:
        xs = [x for x in rows if x["label"] == lab]
        by_label[lab] = {"n": len(xs), "correct": sum(x["correct"] for x in xs),
                         "right_reason": sum(x["right_reason"] for x in xs)}
    wk = [x for x in rows if x["label"] == "WRONG_KEY"]
    suggested = sum(bool(x["suggested_right_answer"]) for x in wk)

    summary = {
        "questions": len(rows), "overall_accuracy": round(overall, 3),
        "bad_questions": len(bad), "bad_caught": caught,
        "good_questions": len(good), "good_not_failed": len(good) - false_alarms, "good_strict_pass": strict_pass,
        "evidence_on_right_page": f"{page_hits}/{len(page_ok)}",
        "wrong_key_suggested_correct_option": f"{suggested}/{len(wk)}",
        "by_label": by_label, "seconds": round(seconds, 1), "seconds_per_question": round(seconds / len(rows), 2),
    }

    # ---- print -----------------------------------------------------------------------------------------------
    print(f"\n{'id':>4} {'label':<15}{'verdict':<8}{'ok':<4}flags")
    for x in rows:
        mark = "OK" if x["correct"] else "XX"
        if x["correct"] and not x["right_reason"]:
            mark = "ok?"
        print(f"{x['id']:>4} {x['label']:<15}{x['verdict']:<8}{mark:<4}{','.join(x['flags']) or '-'}")
    print(f"\nOverall: {sum(x['correct'] for x in rows)}/{len(rows)} = {overall:.0%}")
    print(f"Bad questions caught: {caught}/{len(bad)}   Good questions wrongly failed: {false_alarms}/{len(good)}"
          f"   (clean PASS {strict_pass}/{len(good)})")
    for lab, d in by_label.items():
        print(f"  {lab:<15}{d['correct']}/{d['n']}  (right reason {d['right_reason']}/{d['n']})")
    print(f"Evidence on the right page: {page_hits}/{len(page_ok)}   Wrong keys where it named the right option: "
          f"{suggested}/{len(wk)}")
    print(f"Time: {seconds:.1f} s ({seconds / len(rows):.2f} s/question, index build not counted)")

    out = ROOT / "eval"
    (out / f"results_{path.stem}.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1, ensure_ascii=False),
                                      encoding="utf-8")
    misses = [x for x in rows if not x["correct"] or not x["right_reason"]]
    md = [f"# Accuracy test ({path.name}, {time.strftime('%d %b %Y')})", "",
          f"**Overall: {sum(x['correct'] for x in rows)}/{len(rows)} = {overall:.0%}**", "",
          "| Group | Questions | Handled correctly | For the right reason |", "|---|---|---|---|"]
    for lab, d in by_label.items():
        md.append(f"| {lab} | {d['n']} | {d['correct']} | {d['right_reason']} |")
    md += ["", f"- Bad questions caught: **{caught}/{len(bad)}**",
           f"- Good questions wrongly failed: **{false_alarms}/{len(good)}** (clean PASS: {strict_pass}/{len(good)})",
           f"- Evidence found on the right page: {page_hits}/{len(page_ok)}",
           f"- Wrong answer keys where the checker named the correct option: {suggested}/{len(wk)}",
           f"- Speed: {seconds / len(rows):.2f} s per question on a laptop CPU, no internet", "",
           "## Misses", ""]
    md += [f"- `{x['id']}` ({x['label']}): got {x['verdict']} {','.join(x['flags']) or ''} - {x['question']}"
           for x in misses] or ["None."]
    (out / f"RESULTS_{path.stem}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nWrote eval/results_{path.stem}.json and eval/RESULTS_{path.stem}.md")


if __name__ == "__main__":
    main()
