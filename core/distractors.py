"""Step 4a: DISTRACTOR CRITIC. Is each wrong option a good trap?

A good wrong option ("distractor") is believable: same kind of thing as the right answer, from the same topic,
similar length and grammar, and NOT also correct according to the book.
Bad ones give the answer away ("Banana" next to "Centrifugation") or make two answers correct.

For each wrong option d (correct answer k, question q, evidence sentence e):
  similarity_to_key  cosine(emb(d), emb(k))                    meaning-closeness to the answer
  on_topic           best cosine(emb(d), any chapter sentence)  is d about this chapter at all?
  in_chapter         d's words appear in the chapter            textbook terms make good traps
  length_ratio       shorter / longer word count of d vs k
  grammar_ok         same kind as k (a number with the same unit, capital letter)
  lexical_overlap    ordered text similarity d vs k (rapidfuzz)  ~1 = the same option written twice
  also_true          NLI: does the evidence sentence ALSO support d?

Measured on the sample chapter (30 Nov):
  - single science terms ("Sublimation" vs "Centrifugation") have LOW similarity (0.1-0.2) although they are
    good traps -> "too obvious" also needs: not in the chapter AND far from the chapter's topic.
  - the NLI model is fooled when the evidence is a list ("milk and vanishing cream are oil-in-water, butter is
    water-in-oil") -> "also true" is only raised when the option is NAMED in the evidence, and only as a warning.
  - "Oil-in-water" vs "Water-in-oil": same words, opposite meaning -> duplicates use ORDERED text similarity.

plausibility 0-100 = 35 similarity + 25 on-topic + 15 length + 15 grammar + 10 not-a-duplicate.
"""

import re

import numpy as np
from rapidfuzz import fuzz

from core.embed import encode, nli
from core.grounding import ChapterIndex, claims_for
from core.models import MCQ, DistractorReport, GroundingResult

# thresholds (starting points; tune on eval/)
SIM_GOOD = (0.30, 0.85)   # similarity to the key in this range = ideal trap
OBVIOUS_SIM = 0.20        # below this AND not in the chapter AND off-topic -> TOO_OBVIOUS
OBVIOUS_TOPIC = 0.50
TOPIC_RANGE = (0.25, 0.60)  # chapter-topic score mapped to 0..1 goodness
DUPLICATE_RATIO = 92      # rapidfuzz ratio (0-100) at/above this = same option twice
ALSO_TRUE = 0.80          # evidence supports this wrong option too (and names it) -> AMBIGUOUS (warning)
LENGTH_MIN_RATIO = 0.5
WEAK_BELOW = 40           # plausibility below this -> WEAK_DISTRACTOR
WEIGHTS = {"similarity": 0.35, "on_topic": 0.25, "length": 0.15, "grammar": 0.15, "lexical": 0.10}

_NUM = re.compile(r"\d+(?:\.\d+)?")
_UNITS = re.compile(r"°\s?[CF]|\bnm\b|%|\bkg\b|\bg\b|\bml\b|\bL\b|\bkm\b|\bcm\b|\bmm\b|\bK\b", re.I)
_META = re.compile(r"\b(all|none) of the (above|following)\b|^both\b", re.I)
_VAGUE = re.compile(
    r"\b(according to the (passage|text|paragraph|extract)|in the (passage|text|paragraph|extract)|"
    r"the (passage|paragraph|extract) (above|given)|this (method|process|technique|passage|separation method)|"
    r"the above)\b", re.I)
_STOP = {"the", "a", "an", "of", "and", "or", "in", "on", "to", "is", "are", "it", "they", "their", "its",
         "about", "approximately", "at", "least", "than", "more", "less", "by", "with", "from", "for", "as"}


def _words(s: str) -> int:
    return len(s.split())


def _content_words(s: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in _STOP and (len(w) > 2 or w.isdigit())]


_FILLER = {"process", "method", "technique", "the", "called", "known"}


def _stems(s: str) -> list[str]:
    """Word stems in order, filler words dropped: 'The deposition process' -> ['deposi'],
    'Crystallisation' == 'Crystallization' -> ['crysta']. Order kept, so 'oil-in-water' != 'water-in-oil'."""
    return [w[:6] for w in _content_words(s) if w not in _FILLER]


def _named_in(option: str, text: str) -> bool:
    """Every content word of the option appears in the text (stem match: 'creams' ~ 'cream')."""
    words = _content_words(option)
    low = text.lower()
    return bool(words) and all(w[:5] in low for w in words)


def _grammar_ok(d: str, k: str) -> bool:
    """Same kind of answer: a numeric key needs numeric options with the same unit; same capital-letter style."""
    if _NUM.search(k) and not _NUM.search(d):
        return False
    units_d = {u.lower().replace(" ", "") for u in _UNITS.findall(d)}
    units_k = {u.lower().replace(" ", "") for u in _UNITS.findall(k)}
    if units_k and units_d and units_d != units_k:
        return False
    if d[:1].isalpha() and k[:1].isalpha() and d[:1].isupper() != k[:1].isupper():
        return False
    return True


def _goodness_similarity(sim: float) -> float:
    lo, hi = SIM_GOOD
    if sim < lo:
        return max(0.0, sim / lo)
    if sim > hi:
        return max(0.0, (1 - sim) / (1 - hi))
    return 1.0


def is_statement_claim(question: str, option: str) -> bool:
    """True when the grammar rules could turn question+option into a real statement
    (then the NLI check is reliable enough to use)."""
    claims = claims_for(question, option)
    return not (len(claims) == 1 and claims[0] == f"{question.strip()} {option.strip()}")


def _chapter_topic(index: ChapterIndex, vecs: np.ndarray) -> np.ndarray:
    ok = getattr(index, "_evidence_mask", None)
    if ok is None:
        ok = np.array([s.evidence_ok for s in index.sentences])
        index._evidence_mask = ok
    return (index.sentence_vecs[ok] @ vecs.T).max(axis=0)


def analyse(mcq: MCQ, g: GroundingResult, index: ChapterIndex) -> tuple[list[DistractorReport], list[str]]:
    """Returns (one report per wrong option, question-level flags)."""
    key = mcq.answer
    vecs = encode(mcq.options)
    topics = _chapter_topic(index, vecs)
    chapter_text = getattr(index, "_full_text", None)
    if chapter_text is None:
        chapter_text = " ".join(p.text for p in index.pages.values()).lower()
        index._full_text = chapter_text
    key_ok = g.flags in ([], ["WEAK_GROUNDING"])   # "also true" only makes sense if the key itself is supported

    reports = []
    for i, d in enumerate(mcq.options):
        if i == mcq.answer_index:
            continue
        sim = float(vecs[i] @ vecs[mcq.answer_index])
        topic = float(topics[i])
        in_chapter = _named_in(d, chapter_text)
        wd, wk = _words(d), _words(key)
        ratio = min(wd, wk) / max(wd, wk)
        grammar = _grammar_ok(d, key)
        dup = fuzz.ratio(d.lower().strip(), key.lower().strip())
        numbers_differ = _NUM.findall(d) != _NUM.findall(key)
        meta = bool(_META.search(d))

        also = 0.0
        if key_ok and g.evidence and not meta:
            v = nli([(g.evidence, c) for c in claims_for(mcq.question, d)])
            also = max(x["entailment"] for x in v)

        flags = []
        same_words = set(_content_words(d)) == set(_content_words(key))   # "tin" vs "zinc" -> different
        same_stems = bool(_stems(d)) and _stems(d) == _stems(key)    # spelling variant / "X process" vs "X"
        if (dup >= DUPLICATE_RATIO and same_words or same_stems) and not numbers_differ:
            flags.append("NEAR_DUPLICATE")
        if sim < OBVIOUS_SIM and not in_chapter and topic < OBVIOUS_TOPIC:
            flags.append("TOO_OBVIOUS")
        if not grammar:
            flags.append("GRAMMAR_CUE")
        if also >= ALSO_TRUE and _named_in(d, g.evidence) and is_statement_claim(mcq.question, d):
            flags.append("AMBIGUOUS")

        lo, hi = TOPIC_RANGE
        good = {
            "similarity": _goodness_similarity(sim),
            "on_topic": 1.0 if in_chapter else float(np.clip((topic - lo) / (hi - lo), 0, 1)),
            "length": 1.0 if max(wd, wk) < 4 else min(1.0, ratio / LENGTH_MIN_RATIO),
            "grammar": 1.0 if grammar else 0.0,
            "lexical": 0.0 if "NEAR_DUPLICATE" in flags else 1.0,
        }
        score = 100 * sum(WEIGHTS[f] * good[f] for f in WEIGHTS)
        if "TOO_OBVIOUS" in flags:
            score = min(score, 30.0)
        score = float(np.clip(score, 0, 100))
        if score < WEAK_BELOW and not flags:
            flags.append("WEAK_DISTRACTOR")

        reports.append(DistractorReport(
            option=d, index=i, plausibility=round(score, 1), similarity_to_key=round(sim, 3),
            on_topic=round(topic, 3), length_ratio=round(ratio, 2), grammar_ok=grammar,
            lexical_overlap=round(dup / 100, 3), also_true=round(also, 3), flags=flags,
        ))

    # question-level checks
    q_flags = []
    others = [_words(o) for i, o in enumerate(mcq.options) if i != mcq.answer_index]
    if others and _words(key) >= 4 and _words(key) > 1.5 * max(others):
        q_flags.append("LONGEST_ANSWER_CUE")
    if any(_META.search(o) for o in mcq.options):
        q_flags.append("META_OPTION")
    norm = [re.sub(r"\W+", " ", o).strip().lower() for o in mcq.options]
    if len(set(norm)) < len(norm):
        q_flags.append("DUPLICATE_OPTIONS")
    if _VAGUE.search(mcq.question):
        q_flags.append("VAGUE_QUESTION")
    return reports, q_flags


def analyse_all(mcqs: list[MCQ], results: list[GroundingResult], index: ChapterIndex):
    # one big NLI batch for every "is this wrong option also true?" check (the model is faster in bulk);
    # analyse() then reads the answers from the cache
    nli([(g.evidence, c) for m, g in zip(mcqs, results)
         if g.flags in ([], ["WEAK_GROUNDING"]) and g.evidence
         for i, d in enumerate(m.options) if i != m.answer_index and not _META.search(d)
         for c in claims_for(m.question, d)])
    return [analyse(m, g, index) for m, g in zip(mcqs, results)]
