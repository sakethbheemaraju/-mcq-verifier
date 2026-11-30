"""Quick regression check: run the verifier on one or more quiz files and print one line per question.

    python eval/check_quiz.py                       # the sample quiz
    python eval/check_quiz.py my_quiz.json other.json

If a question has "_expected" (sample quiz), it is printed next to the result so mistakes are easy to spot.
"""

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.grounding import ChapterIndex, ground_all  # noqa: E402
from core.ingest import ingest  # noqa: E402
from core.quiz import load_quiz  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
files = sys.argv[1:] or [str(ROOT / "data/samples/sample_mcqs.json")]

pages, passages = ingest(ROOT / "data/samples/chapter.pdf")
index = ChapterIndex(pages, passages)

try:
    from core.distractors import analyse_all     # step 4 (optional while it is being built)
    from core.scoring import verdicts
except ImportError:
    analyse_all = None

for f in files:
    raw = json.loads(Path(f).read_text(encoding="utf-8"))
    expected = {q.get("id"): q.get("_expected", "") for q in raw}
    mcqs = load_quiz(Path(f).read_bytes())
    results = ground_all(mcqs, index)
    reports = verdicts(mcqs, results, analyse_all(mcqs, results, index)) if analyse_all else None
    print(f"\n=== {Path(f).name}")
    for i, (m, r) in enumerate(zip(mcqs, results)):
        line = f"{m.id:>4} score {r.score:.2f} p{r.page:<2} {','.join(r.flags) or 'grounded':<15}"
        if reports:
            rep = reports[i]
            line += f" | {rep.verdict:<4} {','.join(rep.flags)}"
            line += "  [" + " ".join(f"{d.plausibility:.0f}" for d in rep.distractors) + "]"
        print(line + (f"   expected: {expected.get(m.id)}" if expected.get(m.id) else f"   {m.question[:60]}"))
