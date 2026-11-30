# GroundCheck: Source-Grounded MCQ & Distractor Verifier
**NEXTGEN AI Hackathon 2026, Problem #08 (AI for Education). Day 1 check-in.**

---

## 1. The problem (say this first, 20 seconds)
AI tools can write a practice quiz in seconds, but they **hallucinate**: questions about facts that aren't in the
textbook, wrong answer keys, and weak wrong options that don't test understanding.
A teacher can't re-check every question by hand.

## 2. Our idea (20 seconds)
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
| **Gemini writes a quiz** from the chapter (Generative AI part) | ✅ Working (live tested today) |
| Auto-switch to another Gemini version when one is overloaded | ✅ Working |
| Token counter (budget: 1 lakh) | ✅ ~2,000 tokens per 8-question quiz |

**Results so far**
- **Hand-made test quiz (13 questions with planted mistakes): 13 / 13 correct verdicts.**
  Caught 2 made-up questions (e.g. "melting point of camphor", not in the chapter) and 2 wrong answer keys.
- **Gemini-written quiz (8 questions):** all 8 traced back to a page and sentence. The checker's evidence
  matched the passage Gemini cited in 8/8 cases.
- In an earlier Gemini run the checker raised flags we are now studying, e.g. it noticed that in
  *"What is brass made of?"* the distractor *"80% copper, 20% tin"* is **also in the chapter** (it's bronze). That's a
  weak or ambiguous distractor, which is exactly what the problem statement asks us to catch.

## 4. Live demo (2 minutes)
1. Open the app → the sample NCERT chapter loads (page preview shown).
2. **Sample quiz → "Check every answer against the chapter".**
   Point at: green questions with highlighted evidence; **q9/q12 UNGROUNDED**; **q10/q11 WRONG_KEY** with the correct option named.
3. **Generate with AI → 8 questions → Generate quiz.** Gemini writes a fresh quiz, and the checker verifies it with page citations.

## 5. What we build next (Day 1 evening → Day 2)
1. **Distractor scoring:** how believable each wrong option is (meaning-similar but not identical, length/grammar parity),
   plus an **"ambiguous" flag** when a wrong option is also true per the textbook.
2. **Fixer Agent (multi-agent loop):** Gemini rewrites flagged questions → the verifier re-checks → before/after view.
3. **Accuracy measurement** on a labeled test set, with the numbers in the README.
4. Report export (JSON / CSV), UI polish, README, deck.

## 6. Tech stack (all free, declared)
`pdfplumber` (PDF text) · `sentence-transformers` all-MiniLM-L6-v2 (retrieval) · `cross-encoder/nli-deberta-v3-base`
(does the text support the claim?) · **Google Gemini** (quiz generation; the fixer comes next) · `Streamlit` (UI) · Python 3.13.
The verifier runs **offline on a laptop**. Only the generator needs the internet.

## 7. Likely judge questions (short answers)
- **"Why not just ask Gemini to check its own quiz?"** An AI grading its own work repeats its own mistakes. Our checker is a
  separate model that must point at a real sentence in the book. No sentence means no pass.
- **"How do you know the answer key is wrong?"** We test *every* option against the same evidence sentence. If a different option is
  clearly supported, we flag WRONG_KEY and name that option.
- **"Does it work on other chapters?"** Yes, any text PDF. Scanned image PDFs (no text layer) are not supported yet.
- **"Speed?"** About 40 s to index a chapter (done once), then about 2 s per question.
