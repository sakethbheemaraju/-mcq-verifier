"""Step 3: GROUNDING. For each MCQ: where in the chapter is the proof that the answer is correct?

  1 claim    = question + correct answer, rewritten as plain statements ("Sublimation separates camphor from sand.")
  2 retrieve = the passages and sentences closest in meaning to the claim (embeddings + cosine)
  3 span     = the best sentence (alone, or joined with a neighbour) = the citation
  4 verify   = NLI: does that evidence SUPPORT the claim, or say the opposite?
  5 compare  = the same check for EVERY option: does the chapter support another option more? -> WRONG_KEY
  score      = 0.4 * similarity + 0.6 * support
"""

import re
from dataclasses import dataclass

import numpy as np

from core.embed import encode, nli
from core.ingest import split_sentences
from core.models import MCQ, GroundingResult, Page, Passage

TOP_PASSAGES = 5
TOP_GLOBAL_SENTENCES = 5  # also the closest single sentences from the whole chapter
TOP_SENTENCES = 3         # best sentences checked with NLI (each alone + with neighbours)
TOP_SPANS_FOR_OPTIONS = 2 # evidence pieces used when comparing all options
MAX_SPANS = 6             # evidence pieces checked with NLI per question (speed: was up to 12)
W_SIMILARITY = 0.4
W_ENTAILMENT = 0.6
GROUNDED_MIN = 0.60       # >= this: grounded
WEAK_MIN = 0.40           # between WEAK_MIN and GROUNDED_MIN: weak; below: ungrounded
CONTRADICTION_MIN = 0.50
WRONG_KEY_MARGIN = 0.25   # another option must be supported this much MORE than the key
STRONG = 0.90             # ...or: rival strongly supported AND key strongly contradicted


@dataclass
class Sentence:
    page: int
    start: int
    end: int
    text: str
    evidence_ok: bool = True   # False for exercise lines: questions, numbered tasks, true/false statements


_EXERCISE_START = re.compile(r"^\s*(\d{1,2}\.\s|assertion\b|reason\b|\(?[A-D]\)\s)", re.I)
_LIST_ITEM = re.compile(r"^\s*\((?:i{1,3}|iv|v|vi{0,3}|ix|x|[a-h])\)\s", re.I)
_TF_CONTEXT = re.compile(r"true or false|assertion|correct the false|choose the correct|which of the following", re.I)


def is_exercise_text(sentence: str, text_before: str) -> bool:
    """Exercise lines must never be used as proof: they are questions for students, and true/false
    statements are often deliberately FALSE ("Distillation can separate liquids with the same boiling point")."""
    if "?" in sentence:
        return True                                   # a question proves nothing
    if _EXERCISE_START.match(sentence):
        return True                                   # "6. State whether ...", "Assertion (A): ..."
    if _LIST_ITEM.match(sentence) and _TF_CONTEXT.search(text_before[-600:]):
        return True                                   # "(ii) ..." right after "True or False" / "Choose the correct option"
    return False


class ChapterIndex:
    """The chapter turned into searchable fingerprints. Built once per PDF."""

    def __init__(self, pages: list[Page], passages: list[Passage]):
        self.pages = {p.number: p for p in pages}
        self.passages = passages
        self.passage_vecs = encode([p.text for p in passages])

        self.sentences: list[Sentence] = []
        for page in pages:
            for s, e in split_sentences(page.text):
                text = page.text[s:e]
                ok = not is_exercise_text(text, page.text[:s])
                self.sentences.append(Sentence(page.number, s, e, text, ok))
        self.sentence_vecs = encode([s.text for s in self.sentences])

    def sentences_in(self, passage: Passage) -> list[int]:
        """Indexes of the sentences that lie inside a passage."""
        return [
            i for i, s in enumerate(self.sentences)
            if s.page == passage.page and s.start >= passage.start and s.end <= passage.end and s.evidence_ok
        ]


# ---------------------------------------------------------------------------
# 1 Claims: question + an option -> plain statements
# ---------------------------------------------------------------------------
_AUX = r"(is|are|was|were|can|could|will|would|should|has|have)"


def claims_for(question: str, option: str) -> list[str]:
    """Several ways to say 'question + option' as a statement. The NLI model reads statements
    much better than questions, so we try a few simple grammar rules and keep the best later."""
    q = question.strip()
    a = option.strip()
    out = []

    # "..., according to the passage?" adds nothing for the checker: drop it
    q = re.sub(r",?\s*(?:according to|as (?:given|stated|described) in) the (?:passage|text|chapter|paragraph)\b",
               "", q, flags=re.I).strip()

    # "In laboratories, what is X called?" -> claims for "what is X called?" + "in laboratories" at the end
    m = re.match(r"^((?:in|for|during|according to|in a|in an|in the|when|while|after|before|if)\s[^,?]{2,80}),\s*(.+)$",
                 q, re.I)
    bare = []   # the same claims WITHOUT the leading clause, tried last: the book often states the fact
    if m:       # without the setting ("mustard oil forms the upper layer", no "when ... in a separating funnel")
        rest = m.group(2)
        for c in claims_for(rest[0].upper() + rest[1:], a):
            if not c.endswith("?") and c.endswith("."):
                out.append(f"{c[:-1]} {m.group(1)[0].lower()}{m.group(1)[1:]}.")
                bare.append(c)

    if re.search(r"_{3,}", q):                                    # fill in the blank
        out.append(re.sub(r"_{3,}", a, q, count=1))
    if q.endswith(":"):                                           # "Alum acts as a:" -> "Alum acts as a Coagulant."
        out.append(f"{q[:-1].strip()} {a}.")

    body = q.rstrip("?").strip()
    # "What is the process of forming crystals called?" -> "The process of forming crystals is called Crystallization."
    # "What are mixtures called in which particles settle?" -> "Mixtures in which particles settle are called Suspensions."
    m = re.match(r"^what\s+(is|are)\s+(.+?)\s+called\b(.*)$", body, re.I)
    if m:
        subject = (m.group(2) + m.group(3)).strip()
        out.append(f"{subject[0].upper()}{subject[1:]} {m.group(1)} called {a}.")
    # "What do you call X?" -> "X is called A."
    m = re.match(r"^what\s+do\s+(?:you|we)\s+call\s+(.+)$", body, re.I)
    if m:
        out.append(f"{m.group(1)[0].upper()}{m.group(1)[1:]} are called {a}.")
    # "Which of the following is an example of X?" -> "Butter is an example of X."
    m = re.match(rf"^which\s+of\s+(?:the\s+following|these|those)\s+(?:\w+\s+)?{_AUX}\s+(.+)$", body, re.I)
    if m:
        out.append(f"{a} {m.group(1)} {m.group(2)}.")
    # "What is brass composed of?" -> "Brass is composed of 80% copper and 20% zinc."
    m = re.match(r"^what\s+(is|are)\s+(.+?)\s+(composed|made|made up|formed)\s+of$", body, re.I)
    if m:
        out.append(f"{m.group(2)[0].upper()}{m.group(2)[1:]} {m.group(1)} {m.group(3)} of {a}.")
    # "Which method is used to separate X?" -> "Centrifugation is used to separate X."
    # "Which town in Uttar Pradesh is known as X?" -> "Kannauj is known as X."  (up to 5 words before the verb)
    m = re.match(rf"^(?:which|what)\s+(?:[\w-]+\s+){{0,5}}?{_AUX}\s+(.+)$", body, re.I)
    if m and not re.match(r"^which\s+of\s", body, re.I):
        out.append(f"{a} {m.group(1)} {m.group(2)}.")
    # "Which process separates camphor from sand?" -> "Sublimation separates camphor from sand."
    m = re.match(r"^(?:which|what)\s+(?:\w+\s+)?(\w+(?:s|ed))\s+(.+)$", body, re.I)
    if m and not re.fullmatch(_AUX + r"|does|was|has", m.group(1), re.I):
        out.append(f"{a} {m.group(1)} {m.group(2)}.")
    # "Which layer does water form in X?" -> "Water forms the upper layer in X."
    # "At what temperature does ethanol boil?" -> "Ethanol boils at 78 °C."
    m = re.match(r"^(?:(at|in|on|by|for|from)\s+)?(?:which|what)\s+[\w-]+\s+(?:does|do|did)\s+"
                 r"((?:the\s+|a\s+|an\s+)?[\w-]+)\s+([a-z]+)\b(.*)$", body, re.I)
    if m:
        prep, subj, verb, rest = m.groups()
        verb_s = verb + ("es" if re.search(r"(s|sh|ch|x|o)$", verb) else "s")
        subj = subj[0].upper() + subj[1:]
        out.append(f"{subj} {verb_s} {prep.lower()} {a}{rest}." if prep else f"{subj} {verb_s} {a}{rest}.")
    # "In which year was the paperfuge invented?" -> "The paperfuge was invented in 2017."
    m = re.match(r"^(?:(at|in|on|by|for|from|during)\s+)?(?:which|what)\s+[\w-]+\s+(was|were|is|are)\s+"
                 r"(.+?)\s+(\w+(?:ed|en|wn|lt))\b(.*)$", body, re.I)
    if m:
        prep, aux, subj, part, rest = m.groups()
        subj = subj[0].upper() + subj[1:]
        out.append(f"{subj} {aux} {part}{rest} {prep.lower() if prep else 'by'} {a}.")
    # "What is the size range of particles in a colloid?" -> "The size range of particles in a colloid is 1 – 1000 nm."
    m = re.match(r"^what\s+(is|are)\s+(.+)$", body, re.I)
    if m and not re.search(r"\bcalled\b", body, re.I):
        subject = m.group(2)
        out.append(f"{subject[0].upper()}{subject[1:]} {m.group(1)} {a}.")
    # "Milk is an example of which type of emulsion?" -> "Milk is an example of Oil-in-water emulsion."
    m = re.match(r"^(.+?)\bwhich\s+(?:type|kind|form)\s+of\s+(.+)$", body, re.I)
    if m:
        out.append(f"{m.group(1)}{a} {m.group(2)}.")
    elif re.match(r"^(?!which\b|what\b).+\bwhich\s+\w+", body, re.I):
        # "... 20% of which metal?" -> "... 20% of zinc."
        # "The paperfuge can help detect which diseases in remote areas?" -> "... detect malaria and anaemia in ..."
        out.append(re.sub(r"\bwhich\s+\w+", a, body, count=1, flags=re.I) + ".")

    if not out:
        # no rule fits: plain question + answer. Only as a last resort: the NLI model reads
        # "Which...? Banana" badly and may call it supported.
        out.append(f"{q} {a}")
    out += bare
    return list(dict.fromkeys(out))                               # remove duplicates, keep order


def make_claim(mcq: MCQ) -> str:
    """The main claim for the correct answer (first, most statement-like version)."""
    return claims_for(mcq.question, mcq.answer)[0]


# ---------------------------------------------------------------------------
# 2-5 Retrieve, span, verify, compare
# ---------------------------------------------------------------------------
def _evidence_options(index: ChapterIndex, i: int) -> list[tuple[int, int]]:
    """Sentence i alone, and joined with the sentence before / after it (same page only)."""
    S = index.sentences
    options = [(i, i)]
    if i > 0 and S[i - 1].page == S[i].page and S[i - 1].evidence_ok:
        options.append((i - 1, i))
    if i + 1 < len(S) and S[i + 1].page == S[i].page and S[i + 1].evidence_ok:
        options.append((i, i + 1))
    return options


def _support(evidence: list[str], claims: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """For each evidence text: best support (entailment) and the matching contradiction over all claims."""
    pairs = [(e, c) for e in evidence for c in claims]
    v = nli(pairs)
    ent = np.array([x["entailment"] for x in v]).reshape(len(evidence), len(claims))
    con = np.array([x["contradiction"] for x in v]).reshape(len(evidence), len(claims))
    best = ent.argmax(axis=1)
    rows = np.arange(len(evidence))
    return ent[rows, best], con.max(axis=1)


def ground(mcq: MCQ, index: ChapterIndex) -> GroundingResult:
    return _finish(mcq, index, _prepare(mcq, index))


def _prepare(mcq: MCQ, index: ChapterIndex):
    """Steps 1-3 (claims, retrieval, spans). Cheap: no NLI yet. None = nothing to check against."""
    key_claims = claims_for(mcq.question, mcq.answer)
    claim_vec = encode([" ".join(key_claims[:2])])[0]

    # 2 retrieve: sentences inside the closest passages + the closest sentences overall
    passage_scores = index.passage_vecs @ claim_vec
    top_passages = np.argsort(-passage_scores)[:TOP_PASSAGES]
    candidate_ids = {i for p in top_passages for i in index.sentences_in(index.passages[p])}
    global_order = np.argsort(-(index.sentence_vecs @ claim_vec)).tolist()
    candidate_ids |= set([i for i in global_order if index.sentences[i].evidence_ok][:TOP_GLOBAL_SENTENCES])
    # also search with the QUESTION alone: a wrong answer key must not steer the search away from the right sentence
    question_vec = encode([mcq.question])[0]
    q_order = np.argsort(-(index.sentence_vecs @ question_vec)).tolist()
    candidate_ids |= set([i for i in q_order if index.sentences[i].evidence_ok][:TOP_GLOBAL_SENTENCES])
    candidate_ids = sorted(candidate_ids)
    if not candidate_ids:
        return None

    # 3 span: best sentences, each alone and with a neighbour
    sims = index.sentence_vecs[candidate_ids] @ claim_vec
    best = [candidate_ids[j] for j in np.argsort(-sims)[:TOP_SENTENCES]]
    q_sims = index.sentence_vecs[candidate_ids] @ question_vec
    best += [candidate_ids[j] for j in np.argsort(-q_sims)[:2] if candidate_ids[j] not in best]
    spans =list(dict.fromkeys(s for i in best for s in _evidence_options(index, i)))

    def span_text(a, b):
        page = index.pages[index.sentences[a].page]
        return page.text[index.sentences[a].start : index.sentences[b].end]

    texts = [span_text(a, b) for a, b in spans]
    text_vecs = encode(texts)
    span_sims = np.clip(text_vecs @ claim_vec, 0, 1)
    # speed: only the most relevant pieces go to the (slow) NLI model. Ranked by the better of claim / question
    # similarity, so the question-only search (wrong-key protection) still gets its pieces in.
    q_span = np.clip(text_vecs @ question_vec, 0, 1)
    keep = sorted(np.argsort(-np.maximum(span_sims, q_span))[:MAX_SPANS])
    spans, texts, span_sims = [spans[j] for j in keep], [texts[j] for j in keep], span_sims[keep]
    return key_claims, spans, texts, span_sims


def _key_pairs(prep) -> list[tuple[str, str]]:
    key_claims, _, texts, _ = prep
    return [(e, c) for e in texts for c in key_claims]


def _focus(prep):
    """Step 4: support for the key on every span; the best spans are used to compare all options."""
    key_claims, _, texts, span_sims = prep
    key_ent, key_con = _support(texts, key_claims)
    scores = W_SIMILARITY * span_sims + W_ENTAILMENT * key_ent
    order = list(np.argsort(-scores)[:TOP_SPANS_FOR_OPTIONS])
    return key_ent, key_con, scores, order, [texts[j] for j in order]


def _option_pairs(mcq: MCQ, focus: list[str]) -> list[tuple[str, str]]:
    return [(e, c) for i, o in enumerate(mcq.options) if i != mcq.answer_index
            for e in focus for c in claims_for(mcq.question, o)]


def _finish(mcq: MCQ, index: ChapterIndex, prep) -> GroundingResult:
    if prep is None:
        return GroundingResult(0, 0, 0, 0, 0, 0, 0, "", ["UNGROUNDED"])
    _, spans, texts, span_sims = prep

    # 4 verify: support for the key; the evidence with the best combined score wins
    key_ent, key_con, scores, order, focus = _focus(prep)
    k = int(np.argmax(scores))
    a, b = spans[k]

    # 5 compare: support for EVERY option, on the most relevant evidence pieces
    option_support = []
    for i, option in enumerate(mcq.options):
        if i == mcq.answer_index:
            option_support.append(float(key_ent[order].max()))
        else:
            ent, _ = _support(focus, claims_for(mcq.question, option))
            option_support.append(float(ent.max()))

    key_support = option_support[mcq.answer_index]
    rivals = [(s, i) for i, s in enumerate(option_support) if i != mcq.answer_index]
    rival_support, rival = max(rivals) if rivals else (0.0, None)
    contradiction = float(key_con[order].max())

    score = float(scores[k])
    flags, better = [], None
    if (rival_support >= 0.5 and rival_support > key_support + WRONG_KEY_MARGIN) or \
            (rival_support >= STRONG and contradiction >= STRONG and rival_support > key_support):
        # the chapter supports a different option. Second case: a list sentence ("solutions < 1 nm, colloids 1-1000 nm")
        # makes the NLI model half-support the key too, but it also clearly contradicts it.
        flags.append("WRONG_KEY")
        better = rival
    elif key_ent[k] < 0.5 and contradiction >= CONTRADICTION_MIN:
        flags.append("CONTRADICTED")           # the chapter says the opposite of the key
    elif score < WEAK_MIN:
        flags.append("UNGROUNDED")             # nothing in the chapter supports it
    elif score < GROUNDED_MIN:
        flags.append("WEAK_GROUNDING")

    return GroundingResult(
        score=round(score, 3),
        similarity=round(float(span_sims[k]), 3),
        entailment=round(float(key_ent[k]), 3),
        contradiction=round(contradiction, 3),
        page=index.sentences[a].page,
        start=index.sentences[a].start,
        end=index.sentences[b].end,
        evidence=texts[k],
        flags=flags,
        option_support=[round(s, 3) for s in option_support],
        better_option=better,
    )


def ground_all(mcqs: list[MCQ], index: ChapterIndex) -> list[GroundingResult]:
    """Same result as ground() per question, but the NLI model gets ALL questions' pairs in two big batches
    (key support, then the other options) instead of many small calls: measured ~2x faster on CPU."""
    preps = [_prepare(m, index) for m in mcqs]
    nli([p for prep in preps if prep for p in _key_pairs(prep)])
    nli([p for m, prep in zip(mcqs, preps) if prep for p in _option_pairs(m, _focus(prep)[4])])
    return [_finish(m, index, prep) for m, prep in zip(mcqs, preps)]
