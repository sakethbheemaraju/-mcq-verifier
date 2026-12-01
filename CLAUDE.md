# GroundCheck: Source-Grounded MCQ & Distractor Verifier

Project context for Claude Code. Read this whole file before doing any work.

---

## 1. The hackathon (hard facts)

- **Event:** NEXTGEN AI Hackathon 2026, Block 34 (Room 34-413), LPU. **30 Nov – 1 Dec 2026.**
- **Problem statement #08 (theme: AI for Education):** Source-Grounded MCQ & Distractor Verifier.
  - Real-world problem: auto-generated practice quizzes often hallucinate facts or include obviously wrong
    multiple-choice distractors that fail to test real understanding.
  - What to build:
    1. PDF / textbook chapter ingestion.
    2. Map each MCQ back to its exact supporting source passage (**page + span**).
    3. Score distractor plausibility (**semantic similarity without being identical, length/grammar parity**).
    4. Flag ungrounded or weak questions.
  - Suggested free stack: `pdfplumber`, `sentence-transformers`, `scikit-learn`, `Streamlit`.
- **Rule:** every solution must be built on **Generative AI, Agentic AI, or Multi-Agent Systems**.
  So the project is not only a scorer: AI agents generate MCQs, verify them, and fix the weak ones.
- **Rule:** all core development happens during build hours. Pre-built projects = disqualification.
  Write all code fresh during the event. Libraries and pretrained models are fine (declare them in the README).
- **Free resource:** 1 lakh Gemini API tokens per participant. Use Gemini as the LLM.

### Schedule
| When | What |
|---|---|
| Day 1, 10:30 | Build Phase 1 |
| Day 1, 13:00–14:00 | Lunch |
| Day 1, 14:00 | Build Phase 2 |
| Day 1, 15:00 | **Mentor & judge check-in** (show something working) |
| Day 1, 17:00 | **Day 1 progress update** |
| Day 2, 09:00 | Build Phase 3 |
| Day 2, 11:00 | **First Evaluation (20% of score)** |
| Day 2, **13:00** | **SUBMISSION DEADLINE**: GitHub repo + README + deck (max 15 slides) |
| Day 2, afternoon | **Final Evaluation (80%)**: 5 min presentation + live demo, 5 min Q&A |

### Judging criteria (design every decision around these)
| Weight | Criterion | How we win it |
|---|---|---|
| 20% | Technical Implementation | Real pipeline: ingestion → retrieval → NLI entailment → distractor features → agent fix loop. Measured accuracy on a labeled test set. |
| 20% | Demo & Presentation | One clean 5-minute story: upload chapter → bad quiz gets flagged → agent fixes it → re-verified green. |
| 15% | Problem Relevance & Impact | Teachers / ed-tech platforms can trust AI quizzes; every answer has a page citation. |
| 15% | Innovation | Verify-then-fix multi-agent loop; "ambiguous question" detection (a distractor that is ALSO true per the source). |
| 15% | AI-Assisted Dev & Documentation | Good README, this CLAUDE.md, `docs/AI_USAGE.md` log of how AI tools were used. |
| 15% | User Experience | Streamlit app with color badges, highlighted source passage, one-click export. |

---

## 2. Who I am and how to work with me

- I am a beginner. This is my first project of this kind. Explain new words simply (one line each).
- Time is very short (about 26 hours in total). **Working code first, perfect code later.**
- Build in small steps. After each step: run it, show me it works, then commit with Git.
- When you change a file, tell me in 2-3 lines what changed and why.
- Keep the app **runnable at all times**. Never leave it broken before a check-in or an evaluation.
- If a step takes much longer than planned, tell me and suggest what to cut (see the "cut list" in section 9).
- Never commit `.env` or API keys.

---

## 3. The solution in one picture

```
           ┌──────────────────────── Streamlit app (app.py) ───────────────────────┐
           │ 1 Upload PDF   2 Upload MCQs (JSON/CSV)  OR  "Generate MCQs with AI"    │
           └──────────────────────────────────────────────────────────────────────┘
                     │                                   │
                     ▼                                   ▼
   INGEST (pdfplumber)                       GENERATOR AGENT (Gemini)
   pages → text → passages                   writes MCQs from passages
   each passage: page, char start/end        (each with the passage id it used)
                     │                                   │
                     ▼                                   │
   EMBED (sentence-transformers)                         │
   one vector per passage + per sentence                 │
                     └──────────────┬────────────────────┘
                                    ▼
                 GROUNDING VERIFIER AGENT (no LLM needed)
                 question + correct answer → retrieve top passages
                 → best sentence = exact page + span → NLI "is it entailed?"
                 → grounding score + flags (UNGROUNDED / WEAK / AMBIGUOUS)
                                    ▼
                 DISTRACTOR CRITIC AGENT (no LLM needed)
                 per wrong option: similarity to the key (not too far, not identical),
                 on-topic score, length parity, grammar parity, "also true?" check
                 → plausibility score 0-100 + flags
                                    ▼
                 FIXER AGENT (Gemini)  ── only for flagged questions
                 rewrites the question / replaces weak distractors,
                 given the exact source passage and the list of problems
                                    │
                                    └──► back to the GROUNDING + DISTRACTOR agents (max 2 rounds)
                                    ▼
                 REPORT: table with badges, source highlight, before/after, export JSON/CSV
```

**Why this design:**
- The **verifiers are deterministic** (embeddings + NLI + rules). They do not hallucinate, so they can be trusted
  to judge LLM output. Judges will like that the "checker" is not just another LLM.
- **Gemini** is used where creativity is needed: generating and fixing. That covers "Generative AI".
- The **generate → verify → fix → re-verify loop** with separate roles covers "Agentic / Multi-Agent".
- Everything works **offline without Gemini** except generate/fix. This is a safety net if the Wi-Fi or API fails during the demo.

---

## 4. Tech stack

| Part | Tool | Why |
|---|---|---|
| Language | Python 3.13 (already installed) | All suggested libraries are Python |
| PDF reading | `pdfplumber` | Gives text per page (page numbers for citations) |
| Embeddings | `sentence-transformers`, model `all-MiniLM-L6-v2` | Small (~90 MB), fast on CPU, good semantic similarity |
| Entailment (NLI) | `sentence-transformers` `CrossEncoder`, model `cross-encoder/nli-deberta-v3-base` | Says if a passage *supports* a statement; much stronger than similarity alone. Label order (checked in config.json): contradiction / entailment / neutral. **Use base, not small:** small said "camphor sublimes" supports "Distillation separates camphor" (0.99), so it cannot tell options apart. |
| ML utilities | `scikit-learn` | `cosine_similarity`, `TfidfVectorizer` (lexical overlap), `LogisticRegression` + `classification_report` for evaluation |
| Fuzzy text match | `rapidfuzz` | Find exact span offsets of a sentence inside the page text |
| LLM | Gemini via `google-genai` SDK | Free tokens from the hackathon. Model name goes in `.env` (`GEMINI_MODEL`), take the current one from Google AI Studio |
| UI | `streamlit` | Fast web UI in pure Python |
| Config | `python-dotenv` | Reads `GEMINI_API_KEY` from `.env` |

`requirements.txt`:
```
pdfplumber
sentence-transformers
scikit-learn
streamlit
rapidfuzz
google-genai
python-dotenv
pandas
numpy
```

---

## 5. Folder structure

```
mcq-verifier/
  CLAUDE.md               this file
  README.md               for judges (problem, solution, AI tools, libraries, how to run, results)
  requirements.txt
  .env.example            GEMINI_API_KEY=  GEMINI_MODEL=
  .gitignore              .env, .venv/, __pycache__/, *.pyc, .cache/
  app.py                  Streamlit UI (the only entry point: streamlit run app.py)
  core/
    models.py             dataclasses: Passage, MCQ, GroundingResult, DistractorResult, QuestionReport
    ingest.py             PDF → pages → passages (page, start, end, text)
    embed.py              load models once (cached), encode texts
    grounding.py          retrieve + exact span + NLI → GroundingResult
    distractors.py        features + plausibility score → DistractorResult per option
    scoring.py            thresholds, flags, overall verdict per question
  agents/
    llm.py                one Gemini helper: ask_json(prompt, schema) with retry
    generator.py          GeneratorAgent: passages → MCQs (with source passage id)
    fixer.py              FixerAgent: flagged MCQ + problems + passage → improved MCQ
    orchestrator.py       run_pipeline(): verify all → fix flagged → re-verify (max 2 rounds)
  eval/
    labeled_mcqs.json     ~30 hand-labeled MCQs (good + planted bad ones) for the sample chapter
    run_eval.py           runs the verifier, prints precision/recall per flag
  data/samples/
    chapter.pdf           one free textbook chapter (e.g. an NCERT science chapter)
    sample_mcqs.json      demo quiz: some good, some deliberately bad
  docs/
    AI_USAGE.md           how AI tools (Claude Code, Gemini) were used during development
    deck_outline.md       slide plan
```

---

## 6. Data formats

### MCQ input (JSON)
```json
[
  {
    "id": "q1",
    "question": "Which organelle is known as the powerhouse of the cell?",
    "options": ["Mitochondria", "Ribosome", "Golgi apparatus", "Nucleus"],
    "answer_index": 0
  }
]
```
CSV is also accepted: columns `id, question, option_a, option_b, option_c, option_d, answer` (answer = A/B/C/D).

### Passage
```python
Passage(id="p12", page=4, start=1032, end=1488, text="...")   # start/end = character offsets in that page's text
```

### Report per question (also the export format)
```json
{
  "id": "q1",
  "verdict": "PASS | WARN | FAIL",
  "grounding": {
    "score": 0.87, "page": 4, "span": [1210, 1302],
    "evidence": "Mitochondria are known as the powerhouse of the cell ...",
    "entailment": 0.94
  },
  "distractors": [
    {"option": "Ribosome", "plausibility": 72, "similarity_to_key": 0.48, "on_topic": 0.61,
     "length_ratio": 0.9, "grammar_ok": true, "also_true": false, "flags": []}
  ],
  "flags": ["WEAK_DISTRACTOR"],
  "fixed_version": null
}
```

---

## 7. The algorithms (exact rules; thresholds are starting points, tune them on eval/)

### 7.1 Ingestion (`core/ingest.py`)
1. `pdfplumber.open(path)`, for each page `page.extract_text()` (keep page numbers starting at 1).
2. Clean up: join words broken by a hyphen at the end of a line, collapse extra spaces. Keep the cleaned page text,
   because span offsets refer to it.
3. Split each page into sentences (simple regex on `. ! ?` followed by a space and a capital letter is good enough).
4. Passages = windows of **3 sentences with 1 sentence overlap**, never crossing pages. Store page + start/end offsets.
5. Skip pages with almost no text and warn "scanned PDF? no text found" (OCR is out of scope).

### 7.2 Grounding (`core/grounding.py`)
1. **Claim** = question + correct answer turned into one sentence. Simple version: `f"{question} {answer}"`.
   (Optional upgrade: ask Gemini once per question to write it as a statement; cache the result.)
2. **Retrieve:** cosine similarity between the claim embedding and all passage embeddings → top 5 passages.
3. **Exact span:** inside the top passages, score each sentence against the claim; the best sentence (plus a neighbor
   if that raises the score) = evidence. Use its page and character offsets. Use `rapidfuzz` only if offsets drift.
4. **NLI check:** `CrossEncoder.predict([(evidence, claim)])` → softmax → entailment probability.
5. `grounding_score = 0.4 * retrieval_cosine + 0.6 * entailment_prob`
   - `>= 0.60` → grounded
   - `0.40 – 0.60` → flag `WEAK_GROUNDING`
   - `< 0.40` → flag `UNGROUNDED` (likely hallucinated; it is not in the chapter)
   - contradiction prob `> 0.5` → flag `CONTRADICTED` (the source says something else: the answer key is wrong)

### 7.3 Distractor plausibility (`core/distractors.py`)
For each wrong option `d`, with key `k`, question `q`, and evidence passage `e`:

| Feature | How | Good range | Flag if bad |
|---|---|---|---|
| `similarity_to_key` | cosine(emb(d), emb(k)) | 0.30 – 0.85 | `> 0.90` → `NEAR_DUPLICATE`; `< 0.20` → `TOO_OBVIOUS` |
| `lexical_overlap` | sklearn TF-IDF cosine (d, k) | < 0.8 | `>= 0.8` → `NEAR_DUPLICATE` (same words) |
| `on_topic` | cosine(emb(q + " " + d), emb(e)) | > 0.30 | `< 0.20` → `OFF_TOPIC` |
| `length_ratio` | min(words)/max(words) of d vs k | > 0.5 | `< 0.5` → `LENGTH_CUE` |
| `grammar_ok` | same type as key (number vs text), same plural ending, same capitalization style, article fit ("an" + vowel sound) | true | false → `GRAMMAR_CUE` |
| `also_true` | NLI(e, q + " " + d) entailment prob | < 0.5 | `>= 0.5` → `AMBIGUOUS` (two correct answers!) |

`plausibility (0–100)` = weighted sum of the features turned into 0–1 "goodness" values
(start: similarity 35%, on-topic 25%, length 15%, grammar 15%, lexical 10%), minus a big penalty if `also_true`.
A distractor below **40** → `WEAK_DISTRACTOR`.

Question-level checks:
- Key is the **longest option by more than 1.5×** of the others → `LONGEST_ANSWER_CUE`.
- Options contain "all of the above" / "none of the above" → `META_OPTION` (warning only).
- Two options nearly identical to each other → `DUPLICATE_OPTIONS`.

### 7.4 Verdict (`core/scoring.py`)
- **FAIL:** UNGROUNDED, CONTRADICTED, AMBIGUOUS, or DUPLICATE_OPTIONS
- **WARN:** WEAK_GROUNDING, or any distractor flag
- **PASS:** nothing flagged
- Quiz score = % of PASS questions; show a summary bar at the top of the report.

### 7.5 Agents (`agents/`)
- `llm.py`: `ask_json(prompt, schema)` → calls Gemini with JSON output; retries 3 times with 1 s / 2 s waits on
  rate-limit or server errors; raises a clear error otherwise. Count tokens used (we have 1 lakh, so show usage in the sidebar).
- **GeneratorAgent:** for N chosen passages, prompt: "Write 1 MCQ answerable ONLY from this passage, 4 options,
  plausible distractors of the same type and length as the answer. Return JSON." Store `source_passage_id`.
  Mix in 2–3 deliberately weak questions **only in demo mode** if needed. Usually Gemini makes some weak ones by itself.
- **FixerAgent:** input = MCQ + list of flags (in plain words) + the evidence passage. Prompt: fix only the listed problems,
  keep the answer supported by the passage, return JSON. Then the **orchestrator re-verifies**. Stop after 2 rounds;
  keep the best version; show "before → after" in the UI.
- Never let the LLM decide PASS/FAIL. Only the verifiers do that.

### 7.6 Evaluation (`eval/`): this is what makes "Technical Implementation" convincing
1. Pick the sample chapter. Hand-write ~30 MCQs: ~12 good, plus planted bad ones:
   hallucinated fact (not in the chapter), wrong answer key, a distractor that is also true, a silly distractor,
   a near-duplicate option, a much longer correct answer, a grammar mismatch.
2. Label each with the expected flags.
3. `run_eval.py` → per-flag precision/recall + overall accuracy of the PASS/FAIL verdict (`sklearn.metrics`).
4. Use the results to tune the thresholds. Put the final numbers in the README and on one slide.
5. Stretch: train a `LogisticRegression` on the distractor features from the labeled set to learn the weights,
   and compare it against the hand-set weights.

---

## 8. Build plan (timeline)

Mark each item `[x]` when done. Commit after every item.

### Day 1: 30 Nov
**Phase 1 (until 13:00): setup + ingestion**
- [ ] Install Git (`winget install Git.Git`, then restart the terminal), make the GitHub repo (public at submission time).
- [ ] `python -m venv .venv`, activate, `pip install -r requirements.txt` (the first model download takes a few minutes, so start it early).
- [ ] `.gitignore`, `.env.example`, folder skeleton, `streamlit run app.py` shows a title page.
- [ ] Download one sample chapter PDF (a free NCERT chapter works well) into `data/samples/`.
- [ ] `ingest.py`: PDF → passages; show the passage count + a page preview in Streamlit.

**Phase 2 (14:00–17:00): grounding + distractors**
- [ ] `embed.py` with `@st.cache_resource` so models load once.
- [ ] `grounding.py` retrieval + exact span + NLI. **For the 15:00 mentor check-in:** upload PDF + 3 MCQs → page number + highlighted evidence + score.
- [ ] `distractors.py` all features + plausibility + flags.
- [ ] `scoring.py` verdicts; report table with green/amber/red badges.
- [ ] Write `data/samples/sample_mcqs.json` (demo quiz with good + bad questions).
- [ ] **17:00 progress update:** full offline verifier working end to end.

**Evening:**
- [ ] `agents/llm.py` + GeneratorAgent ("Generate quiz from this chapter" button).
- [ ] FixerAgent + orchestrator loop; before/after view.
- [ ] `eval/labeled_mcqs.json` + `run_eval.py`; tune the thresholds.
- [ ] Export report (JSON + CSV download buttons).

### Day 2: 1 Dec
**Phase 3 (09:00–11:00): polish for the First Evaluation**
- [ ] UI polish: summary metrics at the top, expanders per question, highlighted span, sidebar token usage.
- [ ] Error handling: no text in the PDF, bad MCQ file, Gemini down (show a message; the offline verify still works).
- [ ] README draft (see section 10). **App must be demo-ready by 10:45.**

**11:00–13:00: submission**
- [ ] Fix what the first-evaluation judges pointed out.
- [ ] Final eval numbers in the README.
- [ ] Deck (≤ 15 slides), `docs/AI_USAGE.md`.
- [ ] Record a 2-minute backup demo video (in case of live failure).
- [ ] Repo public, final push, **submit before 13:00**.

**Afternoon:** rehearse the 5-minute demo twice; prepare Q&A answers (section 11).

---

## 9. Cut list (if time runs out, drop from the top first)
1. LogisticRegression learned weights (keep the hand-set weights)
2. Gemini "claim as statement" upgrade
3. CSV input (keep JSON only)
4. Generator agent (keep upload + fixer)
5. Fixer re-verify loop (fix once, show it)

**Never cut:** ingestion with page numbers, exact span evidence, distractor scoring, flags, the eval numbers, a working demo.

---

## 10. README must contain (submission requirement)
Problem · solution (diagram from section 3) · features · **AI tools used** (Gemini for generation/fixing,
sentence-transformers MiniLM, DeBERTa NLI cross-encoder, Claude Code for development) · **existing APIs, datasets,
libraries** (all from section 4 + the textbook source and its license) · how to run (3 commands) · evaluation results
table · screenshots · limitations (scanned PDFs, English only, thresholds tuned on one chapter) · future work · team.

## 11. Demo script (5 min) and Q&A prep
1. (30 s) Problem: an AI quiz with a hallucinated question and a silly distractor. Who gets hurt: students learn wrong facts.
2. (60 s) Upload the chapter, upload the quiz → report: 6 PASS, 2 WARN, 2 FAIL.
3. (60 s) Open a FAIL: "UNGROUNDED, not in the chapter". Open an AMBIGUOUS one: two options are true, with both source sentences shown.
4. (60 s) Open a WARN: distractor "Banana" is TOO_OBVIOUS + LENGTH_CUE → click **Fix with AI** → re-verified → PASS, with the page citation.
5. (30 s) Eval numbers on 30 labeled questions. (30 s) Impact + future work.

Likely judge questions: Why not just ask an LLM to check? (it hallucinates too; our checker is grounded and
repeatable) · How did you pick the thresholds? (labeled eval set) · What about scanned PDFs / other languages? (OCR
and a multilingual model are future work) · Cost? (verification is free and offline; only generate/fix uses tokens).

---

## 12. Progress log
(Claude: update this at the end of each work session: what is done, what is next, any known bugs.)

- 2026-11-30: Plan written. No code yet. Next: Phase 1 setup.
- 2026-11-30: **Steps 1-3 DONE.** Setup, PDF ingestion (dedupe_chars + use_text_flow + junk-line filter for NCERT
  footers/headers), grounding (statement claims via grammar rules, retrieval, exact span, NLI, compare ALL options ->
  WRONG_KEY). Sample quiz: 13/13 correct verdicts (8 pass, 2 UNGROUNDED, 2 WRONG_KEY, q13 passes grounding).
  - **Network:** campus Wi-Fi intercepts HTTPS to Hugging Face (self-signed cert in chain). Models were downloaded over a
    phone hotspot; the app runs with HF_HUB_OFFLINE=1. Never disable SSL verification. New machine: `python download_models.py` on a clean network.
  - Known noise for step 4: NLI gives "Distillation" 0.96 support for the camphor question -> AMBIGUOUS needs a margin, not a plain 0.5 cut.
  - Speed: ~40 s index build (cached per PDF), ~1.7 s per question.
  - Next: step 4, distractor scoring (core/distractors.py) + verdicts (core/scoring.py).
- 2026-11-30 14:50: **Generator agent live-tested with Gemini** (key in .env, needs hotspot: campus Wi-Fi breaks SSL to Google too).
  gemini-3.8/3.7-flash often 503 "high demand" -> llm.py now auto-falls back to the next version (3.6 answered). 8-question quiz ~2k tokens, ~75-100 s.
  Run 2: 8/8 grounded, checker evidence matched Gemini's cited passage 8/8. Run 1 found issues to fix:
  - BUG: "what is X called?" question (crystallization) got all-zero NLI support -> false CONTRADICTED. Check claims_for() for "called" questions.
  - Ambiguous distractors seen (brass: "80% copper 20% tin" = bronze also supported 0.96; emulsion: milk/vanishing cream 0.95) -> step 4 needs margin logic.
  - docs/JUDGE_BRIEF.md written for the 15:00 check-in.
  - Next: step 4 distractor scoring + verdicts, fix the "called" bug, then FixerAgent.
- 2026-11-30 15:20: **Gemini speed fix** (was 70-100 s per quiz). Measured: 3.8/3.7-flash mostly 503/hang, 3.6-flash 36 s/question
  (thinking), 3.5-flash-lite 2-4 s. llm.py now: thinking off (not sent to lite models), SDK hidden retries off, 25 s timeout,
  order = flash-lite first -> newest flash -> older flash, busy models skipped 5 min, llm.trail logs each attempt.
  Prompt: answer must be stated in the passage (no "why" questions). Now ~4-10 s per 8-question quiz, 7-8/8 grounded.
  - Checker noise still to fix: "In laboratories, ... called?" -> false CONTRADICTED; exercise true/false lines
    ("Distillation can be used ... same boiling point") get picked as evidence -> exclude exercise text from evidence.
- 2026-11-30 16:20: **Step 4 DONE: distractor critic + verdicts + report card.** core/distractors.py, core/scoring.py,
  QuestionReport/DistractorReport in models.py, app section "3. Verify" with trust score, PASS/WARN/FAIL badges, option table.
  Checker fixes: exercise lines never used as evidence (is_exercise_text), more claim shapes ("what is X called",
  "In labs, ...", "which of the following is", "what is X composed of", drop "according to the passage").
  Measured lessons (see distractors.py docstring): MiniLM similarity is low for single science terms -> TOO_OBVIOUS needs
  not-in-chapter + off-topic; NLI fooled by list sentences -> AMBIGUOUS only when option named in evidence, WARN not FAIL;
  duplicates use rapidfuzz ordered ratio + same content words. Sample quiz: 8 PASS (q1 WARN: "Both..." meta option),
  4 FAIL as planted, q13 WARN TOO_OBVIOUS. Regression: python eval/check_quiz.py [files]; Gemini quizzes in eval/generated/.
  - Next: agent timeline, coverage map, then FixerAgent; then eval labeled set.
- 2026-11-30 16:45: **Coverage map + FixerAgent + orchestrator DONE.** core/coverage.py (exercise section = 2nd-half page
  starting "1. Which/Choose/State..."; sample: pages 19-22), app tiles + table. agents/fixer.py (one Gemini call for all
  flagged questions; source = text around evidence, or best teaching passage for UNGROUNDED), agents/orchestrator.py
  (verify -> fix -> re-verify, keep only if better, max 2 rounds, Event timeline). App section "4. Fix with the agent team":
  live st.status timeline, before/after, download fixed quiz. Sample quiz: trust 62% -> 100%, 13 s, ~3k tokens.
  - Theme: "trust layer for AI in education": GENERATE -> VERIFY -> FIX -> CERTIFY (report card + Verified badge).
  - Next: eval labeled set + run_eval.py (accuracy numbers), export CSV, README, deck. Stretch: student mode.
- 2026-12-01: **Accuracy test DONE.** eval/run_eval.py <set> -> eval/RESULTS_<set>.md + results_<set>.json.
  eval/labeled_set.json (42, tuning set): baseline 79% -> 95% after fixes. eval/heldout_set.json (26, written after the
  fixes, run ONCE): **81%**, the honest headline. DO NOT tune on heldout_set; make a new held-out set if fixes are needed.
  Fixes: claim rules ("which of these", "which N in X is", "which N does S V", "in which year was S V-ed", mid-sentence
  "which N", leading when/while clause + bare claim), retrieval also by question alone, WRONG_KEY when rival >= 0.9 and
  key contradiction >= 0.9 (list sentences), NEAR_DUPLICATE by stems (Crystallisation, "X process").
  Known misses: answer stated in other words -> false UNGROUNDED (h7, h8, h9, g2); NLI says "ethanol boils at 56" is
  supported by "acetone boils at 56" (u1, hh2: caught, wrong reason); w1 retrieval lands on page header junk.
  - Next: README, CSV export, deck. Stretch: student mode.
- 2026-12-01: **Verify speed-up** (user: verifying slower than Gemini generating). 95% of time was NLI. Fixes: NLI answer cache
  (embed._NLI_CACHE), all cores, ground_all = 2 big NLI batches (_prepare/_focus/_finish), distractor NLI pre-batched
  (hits grounding's cache), MAX_SPANS=6 pieces per question (was up to 12), app keeps results in session_state (no
  re-check on every click). 8-question quiz: 15.7 s -> ~5 s; 13-question sample: 10 s in app, reruns 0.1 s.
  Accuracy re-run after the change: labeled 95% (same), held-out 85% (was 81%; hw1 now caught, not tuned for).
  NOTE: timings double if the app is checking a quiz at the same time (CPU shared).
- 2026-12-01: **README.md written** (pitch, flags, accuracy table, setup, PDF download note, eval commands, how it works,
  layout, stack, limits). Judge brief synced to current numbers (held-out 85%, 11/12 caught, 4/4 wrong keys).
  - Next: CSV export of the report, then the deck. Stretch: student mode.
- 2026-12-01: **Several PDFs at once.** ingest_many() joins PDFs into one source: pages numbered on across files,
  Page.source / source_page / .label ("page 4 of chapter2.pdf"); exercise section detected per file (coverage.py);
  app uploader accept_multiple_files, cache keyed by (name, bytes) tuple, page_label() everywhere a page is shown.
  Test: sample split into part1 (1-10) + part2 (11-22) -> 13/13 same verdict + page as the single file.
  AppTest can't upload files: multi-file UI path checked via core only.
- 2026-12-01: **Fixer made reliable** (user: Fix did not reach 100%). Old loop: 2 rounds, stopped when a round did not
  improve, no feedback -> 44/46 broken questions fixed. New (agents/orchestrator.py): MAX_ROUNDS=4, rejected fixes go
  back to Gemini WITH flags (fixer history), temperature rises per round; Replacer writes NEW questions from passages
  no other question uses (kept only if PASS + different evidence sentence); safety net puts anything still
  unverified in run.removed, run.final = the quiz to download. Prompt: build the question on ONE source sentence,
  copy the book's wording. Result: 46/46 PASS (1 replaced, 0 removed). App: metrics + download use run.final,
  info/warning for replaced/removed, before->after = original vs final. Safety net tested with a fake Gemini.
- 2026-12-01: **UI/UX redesign** (app.py rewritten, same logic). Hero header + step tracker (stepper() also refreshes the
  sidebar Gemini box), sidebar how-it-works + Start over, each step in a bordered card, quiz source = segmented
  control, results in tabs (Overview / Questions with pills filter + search + cards + "Technical details" popover /
  Coverage / Export CSV+JSON), fix results in tabs (Final quiz + downloads / What changed / Agent timeline), toast +
  balloons at 100%. .streamlit/config.toml: teal primary #0F766E. Index prepared right after the chapter loads.
  **core/embed._MODEL_LOCK**: one model job at a time; two browser tabs at once made the server 5-10x slower
  (measured live: page ready 94 s -> 24 s cold, check 117 s -> 14 s). Screenshots via Playwright + system Edge
  in a scratch venv (not a project dependency).
