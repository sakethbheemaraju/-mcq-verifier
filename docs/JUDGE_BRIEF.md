# GroundCheck: Source-Grounded MCQ & Distractor Verifier
**NEXTGEN AI Hackathon 2026, Problem #08 (AI for Education). Day 1 check-in.**

---

## 1. The problem (say this first, 20 seconds)
AI tools can write a practice quiz in seconds, but they **hallucinate**: questions about facts that aren't in the
textbook, wrong answer keys, and weak wrong options that don't test understanding.
A teacher can't re-check every question by hand.

## 2. Our idea (20 seconds): a trust layer for AI in education
**One AI writes the quiz, a second system checks it against the textbook.**
For every question, GroundCheck shows the **exact page and sentence** that proves the answer. When there is no such
sentence, or the sentence supports a *different* option, it flags the question.

```
Textbook PDF ──► passages (page + character span)
                       │
Quiz ◄── Gemini Generator Agent (writes 1 MCQ per passage, cites its passage)
  │
  ▼
Verifier ── 1. find the best evidence sentence (sentence-transformers retrieval)
         ── 2. test EVERY option against it (NLI model: does the text support it?)
         ── 3. verdict: GROUNDED / UNGROUNDED / WRONG_KEY / CONTRADICTED
         ── 4. cross-check: does the checker's evidence match the passage Gemini cited?
```

## 3. What works today (show it live)
| Feature | Status |
|---|---|
| Upload a textbook chapter PDF → split into passages with page numbers | ✅ Working (NCERT chapter: 301 passages) |
| Find the exact page + highlighted evidence sentence for each question | ✅ Working |
| Detect questions **not in the chapter** (hallucinated) | ✅ Working |
| Detect **wrong answer keys**, and name the option the chapter actually supports | ✅ Working |
| **Gemini writes a quiz** from the chapter (Generative AI part) | ✅ Working: **8 questions in ~4–10 s** |
| Auto-switch to another Gemini model when one is busy or slow | ✅ Working (busy models skipped for 5 min) |
| **Wrong-option scoring**: believability 0–100 per wrong option; flags too-obvious, duplicate, give-away cues, possible second right answer | ✅ Working |
| **PASS / WARN / FAIL verdict** per question + **quiz report card** (trust score, "GroundCheck Verified" badge) | ✅ Working |
| **Chapter coverage map**: which pages the quiz tests and which it skips | ✅ Working |
| **Fixer agent (multi-agent loop)**: Gemini repairs flagged questions → verifier re-checks → keeps only better versions, with a live agent timeline and before/after view | ✅ Working |
| Token counter (budget: 1 lakh) | ✅ ~2,000 tokens per 8-question quiz (about 50 quizzes) |

**Results so far**
- **Hand-made test quiz (13 questions with planted mistakes): 13 / 13 correct verdicts.**
  Caught 2 made-up questions (e.g. "melting point of camphor", not in the chapter) and 2 wrong answer keys.
- **Gemini-written quizzes (8 questions each, several runs):** 7–8 of 8 traced back to a page and sentence, and in
  most cases the checker's evidence matched the passage Gemini said it used.
- In an earlier Gemini run the checker raised flags we are now studying, e.g. it noticed that in
  *"What is brass made of?"* the distractor *"80% copper, 20% tin"* is **also in the chapter** (it's bronze). That's a
  weak or ambiguous distractor, which is exactly what the problem statement asks us to catch.

### Problem we hit today, and how we fixed it: Gemini speed
At first, generating a quiz took **70–100 s**, and sometimes it failed with "model is busy". We measured each model:

| Gemini model | What happened (30 Nov afternoon) |
|---|---|
| gemini-3.8-flash / 3.7-flash (newest) | Mostly **503 "high demand"** or no reply within 45 s |
| gemini-3.6-flash | Worked but slow: **36 s for one question**, because it "thinks" before answering |
| **gemini-3.5-flash-lite** | **2–4 s** |

Fixes in `agents/llm.py`:
1. **Thinking switched off.** Writing a question from a given passage doesn't need long reasoning.
2. **The library's hidden retries switched off, and a 25 s limit per model.** A busy model now costs a few seconds, not a minute.
3. **Automatic fallback order:** flash-lite first, then the newest flash models, then older ones.
   A model that says "busy" is skipped for 5 minutes.
4. **Tighter prompt:** questions must be answerable from words written in the passage ("what / which / how much", not "why"),
   because "why" questions were often not directly stated in the text.

**Result: 70–100 s → about 4–10 s per quiz.** The checker also keeps working with no internet at all.

### The full loop on the sample quiz (measured 30 Nov, 16:40)
| | Before | After the agent team |
|---|---|---|
| Trust score | 62% | **100%** |
| 🟢 Pass / 🟡 Check / 🔴 Fail | 7 / 2 / 4 | **13 / 0 / 0** |
| Time / tokens | | **13 s, ~3,000 tokens** |

Examples: wrong answer keys corrected (q10, q11); "Banana / Football / The colour blue" replaced by
Sublimation / Evaporation / Distillation (q13); made-up questions (q9 inventor, q12 melting point) replaced by
questions the book really answers. In round 1 the verifier **rejected** one Gemini fix (q12, still not grounded) and
sent it back. Round 2 got it right. That's why the checker is separate from the writer.

### How accurate is the checker? (measured 1 Dec)
We wrote **68 test questions** from the chapter and labeled each one by hand *before* running the checker: good
questions, wrong answer keys, made-up facts, and silly or duplicate options. Script: `python eval/run_eval.py <set>`.

| Test set | What it is | Handled correctly |
|---|---|---|
| Baseline, 42 questions | first run, before any fixes | 79% (33/42) |
| Same 42 after fixes | we fixed the misses, so this number is optimistic | 95% (40/42) |
| **Held-out, 26 new questions** | **written after the fixes, never tuned on** | **81% (21/26)** on the first run, **85% (22/26)** after the speed-up |

On the held-out set (current code):
- Bad questions caught: **11/12**. Every made-up fact was failed (4/4), and every wrong key was caught (4/4), each time naming the correct option.
- Good questions wrongly failed: **3/14**. In each case the book says it, but in different words, so the checker says "can't find proof". That's the safe direction: a teacher looks at it, and no wrong question reaches students.
- Speed: about 0.7 s per question, offline (8 questions in about 5 s, as fast as Gemini writes them).

**Honest answer if asked:** "85% on questions it has never seen (81% on the very first run). It rarely lets a bad question through, and its usual
mistake is being too strict. Every verdict shows the sentence it used, so a teacher can check it in seconds."

### The fixer guarantees a verified quiz (measured 1 Dec)
- A rejected fix goes back to Gemini **with the checker's reason**, for up to 4 rounds.
- A question that can't be repaired is **replaced** by a new one from an untested part of the chapter.
- Anything still unverified is **left out**, and the app says so. The downloaded quiz contains **only verified questions**.
- Test: 46 broken questions → **46/46 PASS** (45 repaired, 1 replaced, 0 left out). The old loop left 2 broken.

**If a judge asks "what if the fix is wrong?":** "Gemini never decides. Every fix is checked again by the separate checker,
and a fix that doesn't pass never reaches the final quiz."

## 4. Live demo (2 minutes)
1. Open the app → the sample NCERT chapter loads (page preview shown).
2. **Sample quiz → "Check every answer against the chapter".**
   Point at: green questions with highlighted evidence; **q9/q12 UNGROUNDED**; **q10/q11 WRONG_KEY** with the correct option named.
3. Show the **report card** (trust 62%, "Not ready for students") and the **coverage map** (pages never tested).
4. Click **🛠 Fix flagged questions**: watch the live agent timeline → trust 100%, "GroundCheck Verified ✅", before/after.
5. (If time) **Generate with AI** → Gemini writes a fresh quiz → verify → fix.

## 5. What we build next (Day 1 evening → Day 2)
1. ~~Accuracy measurement~~ **done**: 85% on held-out questions (see above). ~~Speed~~ **done**: 3x faster. ~~README~~ **done**. Next: lower the "too strict" misses.
2. Student practice mode ("show me the proof" on a wrong answer), if time allows.
4. Report export (CSV), UI polish, deck.

## 6. Tech stack (all free, declared)
`pdfplumber` (PDF text) · `sentence-transformers` all-MiniLM-L6-v2 (retrieval) · `cross-encoder/nli-deberta-v3-base`
(does the text support the claim?) · **Google Gemini** (gemini-3.5-flash-lite by default, with automatic fallback; quiz generation now, the fixer next) · `Streamlit` (UI) · Python 3.13.
The verifier runs **offline on a laptop**. Only the generator needs the internet.

## 7. Likely judge questions (short answers)
- **"Why not just ask Gemini to check its own quiz?"** An AI grading its own work repeats its own mistakes. Our checker is a
  separate model that must point at a real sentence in the book. No sentence means no pass.
- **"How do you know the answer key is wrong?"** We test *every* option against the same evidence sentence. If a different option is
  clearly supported, we flag WRONG_KEY and name that option.
- **"Does it work on other chapters?"** Yes, any text PDF. Scanned image PDFs (no text layer) are not supported yet.
- **"How accurate is it?"** 85% on 26 hand-labeled questions it had never seen (81% on the first run). 11 of 12 bad questions were caught, and every made-up fact and every wrong key was caught.
  We also show the number *before* we tuned it (79%), so you can see we didn't just tune on our own test.
- **"Speed?"** About 10–20 s to index a chapter (done once), then about 0.7 s per question: 8 questions in about 5 s, as fast as Gemini writes them. Clicking around after that is instant. Gemini writes 8 questions in about 4–10 s.
- **"Why the lite model and not the newest one?"** We measured it. Today the newest models were overloaded or took 36 s or more.
  The lite model answers in seconds, and our checker catches its weak questions anyway. That's the point of the project.
