# GroundCheck: a trust layer for AI-made quizzes

**NEXTGEN AI Hackathon 2026, Problem #08 (AI for Education)**

AI can write a quiz from a textbook chapter in seconds. But some of its questions have a **wrong answer key**, ask
about **facts that aren't in the chapter**, or have **silly wrong options** that nobody would pick. A teacher has to
check every question by hand, which takes longer than writing the quiz.

GroundCheck checks every question **against the chapter itself**, and then repairs the bad ones:

```
GENERATE  ->  VERIFY  ->  FIX  ->  CERTIFY
 Gemini      offline     Gemini     report card
 writes      checker     rewrites   + "Verified" badge
 the quiz    finds the   only the
             proof       flagged
             sentence    questions
```

The checker is a **separate model from the one that writes**. It must point at a real sentence in the book. No
sentence means no pass. An AI that grades its own work repeats its own mistakes.

---

## What it does

| Step | What you see |
|---|---|
| **1. Chapter** | Upload **one or more** text PDFs, or use the sample chapter. Several PDFs (e.g. 3 chapters for one test) are checked as **one source**, and every proof says which file it came from ("page 4 of chapter2.pdf"). |
| **2. Quiz** | Upload a quiz (JSON), use the sample quiz, or click **Generate with AI** (Gemini). |
| **3. Verify** | Every question gets 🟢 PASS / 🟡 CHECK / 🔴 FAIL, with the **proof sentence highlighted** on its page. Every wrong option is scored 0–100 for how believable it is. You also get a **report card** with a trust score and a **coverage map** of the chapter pages the quiz tests or skips. |
| **4. Fix** | The **agent team** rewrites only the flagged questions. The checker re-checks every fix and keeps it only if it's better. A rejected fix goes back to Gemini **with the reason**, for up to 4 rounds. A question that still can't be repaired is **replaced** by a new question from a part of the chapter the quiz doesn't test yet. Anything still unverified is **left out**, so **the downloaded quiz contains only verified questions**. A live timeline shows each step, then a before → after view. |

**Using the app**
- A step tracker at the top shows where you are (Chapter → Quiz → Check → Fix).
- Results come in tabs: **Overview** (verdict, trust score, problem summary), **Questions** (filter by fail / check / pass
  and search; each card shows what's wrong in plain words and the proof sentence from the book), **Coverage** and
  **Export** (report as CSV for Excel, or JSON).
- After a fix: the **Final quiz** with download buttons, **What changed** (before/after with proof), and the **Agent timeline**.
- **↺ Start over** in the sidebar resets everything.

**Problems it finds**

| Flag | Meaning |
|---|---|
| `WRONG_KEY` | The chapter supports a different option. It names the correct one. |
| `CONTRADICTED` | The chapter says the opposite of the answer key. |
| `UNGROUNDED` | Nothing in the chapter supports it, so the fact may be made up. |
| `NEAR_DUPLICATE` / `DUPLICATE_OPTIONS` | Two options mean the same thing ("Crystallization" / "Crystallisation"). |
| `TOO_OBVIOUS` | A wrong option is unrelated, so nobody would pick it ("Banana"). |
| `AMBIGUOUS` | The proof sentence also seems to support a wrong option, so there may be two right answers. |

---

## How accurate is it?

We wrote **68 test questions** from the chapter and labeled each one by hand **before** running the checker. The set
has good questions, wrong answer keys, made-up facts and bad options.

| Test set | Handled correctly |
|---|---|
| 42 questions, first run (before any fixes) | 79% (33/42) |
| The same 42 after fixing the misses (optimistic, because we tuned on these) | 95% (40/42) |
| **26 new held-out questions, written after the fixes, never tuned on** | **85% (22/26)** (81% on the first run) |

On the held-out set:
- 11 of 12 bad questions caught.
- Every made-up fact was failed.
- Every wrong answer key was caught, with the correct option named.

The checker's typical mistake is being **too strict**: when the book says a fact in different words, it says "can't
find proof". A teacher then looks at it, so no wrong question reaches students. Details and every miss:
[`eval/RESULTS_heldout_set.md`](eval/RESULTS_heldout_set.md).

**Speed:** about 0.7 s per question on a laptop CPU, offline. An 8-question quiz takes about 5 s, as fast as Gemini
writes it. The chapter is indexed once, in about 10–20 s.

---

## Run it

Needs **Python 3.11+** (built on 3.13), on Windows, macOS or Linux.

```bash
git clone https://github.com/sakethbheemaraju/-mcq-verifier.git
cd -mcq-verifier
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python download_models.py      # once, needs internet (about 0.8 GB). After this the checker runs offline.
streamlit run app.py           # opens http://localhost:8501
```

**Sample chapter.** The textbook PDF isn't in the repo (copyright, size). Download the NCERT science chapter
*"Exploring Mixtures and their Separation"* from [ncert.nic.in/textbook.php](https://ncert.nic.in/textbook.php) and
save it as `data/samples/chapter.pdf`. You can also upload any other text PDFs in the app, several at once.

**Gemini (optional).** You only need it for **Generate with AI** and **🛠 Fix**. Checking a quiz works without it.
```bash
cp .env.example .env           # then put your key from Google AI Studio in GEMINI_API_KEY
```
`GEMINI_MODEL` can stay empty. The app picks a fast model and falls back to another version when one is busy.

**Network tip.** Some campus Wi-Fi networks break HTTPS to Hugging Face and Google (certificate errors). If
`download_models.py` or Gemini hangs, use a phone hotspot. Never turn off SSL verification.

### Quiz file format
```json
[
  {"question": "Which process separates camphor from sand?",
   "options": ["Distillation", "Filtration", "Sublimation", "Centrifugation"],
   "answer_index": 2}
]
```

### Reproduce the accuracy numbers
```bash
python eval/run_eval.py eval/labeled_set.json    # 42-question set
python eval/run_eval.py eval/heldout_set.json    # 26-question held-out set
python eval/check_quiz.py                        # sample quiz, one line per question
```

---

## How the checker works

For every question:
1. **Claim.** Turn question + answer into a plain statement: *"Which process separates camphor from sand?" +
   "Sublimation"* → *"Sublimation separates camphor from sand."*
2. **Retrieve.** Find the closest sentences in the chapter (sentence embeddings). It searches with the claim *and* with the
   question alone, so a wrong answer key can't pull the search toward the wrong sentence.
3. **Verify.** An NLI model reads each evidence piece and asks: does it **support** the claim, or **contradict** it?
4. **Compare every option** against the same evidence. If another option is clearly better supported → `WRONG_KEY`.
5. **Distractor critic.** Scores each wrong option: is it on-topic, similar enough to the answer to be a real trap,
   the same kind of answer (a number for a number), and not a duplicate or a second right answer?
6. **Verdict.** FAIL / WARN / PASS, a quality score, and the evidence span to highlight.

Exercise and question sections at the end of the chapter are never used as proof. A true/false exercise line is not a fact.

**Agents** (`agents/`)
- **Generator:** Gemini writes MCQs from chapter passages.
- **Verifier:** the offline checker above. No LLM.
- **Fixer:** Gemini rewrites only the flagged questions, given the problem and the source text.
- **Orchestrator:** runs verify → fix → re-verify for up to 4 rounds, telling Gemini why each rejected fix failed. Then it replaces questions that can't be repaired, and leaves out anything still unverified. It records the timeline.
- **Replacer:** writes a brand-new question from an untested passage when a question can't be repaired. It's kept only if the checker passes it.

Gemini never decides whether a question is good. It only writes.

### Fix results (measured 1 Dec)
46 broken questions (the sample quiz plus every bad question in both test sets) went through the agent team with real
Gemini calls. **46/46 ended as PASS**: 45 were repaired and 1 was replaced by a new question. None had to be left out.
The old loop (2 rounds, no feedback) left 2 of the 46 broken.

## Project layout

```
app.py                 Streamlit app (the 4 steps)
core/
  ingest.py            PDF -> clean pages -> passages (pdfplumber)
  embed.py             the two models: embeddings + NLI (with answer cache)
  grounding.py         claims, retrieval, evidence, WRONG_KEY / UNGROUNDED / CONTRADICTED
  distractors.py       wrong-option scoring, duplicates, too-obvious, ambiguous
  scoring.py           PASS / WARN / FAIL, report card
  coverage.py          which chapter pages the quiz tests
  quiz.py, models.py   quiz loading, data shapes
agents/                generator, fixer, orchestrator, llm (Gemini with fallback)
eval/                  labeled test sets, run_eval.py, results
docs/JUDGE_BRIEF.md    pitch, demo script, likely judge questions
download_models.py     one-time model download
```

## Tech stack (all free)

`pdfplumber` · `sentence-transformers/all-MiniLM-L6-v2` (retrieval) · `cross-encoder/nli-deberta-v3-base`
(support / contradiction) · `rapidfuzz` · **Google Gemini** (`google-genai`; generator + fixer) · `Streamlit` ·
`numpy`, `pandas`, `scikit-learn`.

## Limits (honest list)

- Scanned PDFs with no text layer aren't supported yet. They would need OCR.
- The checker tests **facts, not writing style**. A fixed question can be correct but clumsy.
- It's tuned on one science chapter. Other subjects should work, but they haven't been measured yet.
- "Why" and "explain" questions are hard to check against a single sentence. The generator is told to avoid them.
