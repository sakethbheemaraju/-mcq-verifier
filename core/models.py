"""Data shapes used across the project. Small labelled boxes, no logic."""

from dataclasses import dataclass, field


@dataclass
class Passage:
    id: str      # "p12"
    page: int    # page number in the PDF, starting at 1
    start: int   # character offset where the passage starts in that page's cleaned text
    end: int     # character offset where it ends (exclusive)
    text: str    # the passage itself


@dataclass
class Page:
    number: int  # starting at 1; with several PDFs the pages are numbered on across all files
    text: str    # cleaned text; Passage.start/end refer to this string
    source: str = ""       # file name this page came from
    source_page: int = 0   # page number inside that file

    @property
    def label(self) -> str:
        """'page 4 of chapter2.pdf' when the page came from a named file, else 'page 4'."""
        return f"page {self.source_page} of {self.source}" if self.source else f"page {self.number}"


@dataclass
class MCQ:
    id: str
    question: str
    options: list[str]
    answer_index: int
    source_passage: str | None = None   # set by the AI generator: the passage it wrote the question from
    explanation: str = ""               # the generator's reason why the answer is correct

    @property
    def answer(self) -> str:
        return self.options[self.answer_index]

    @property
    def distractors(self) -> list[str]:
        return [o for i, o in enumerate(self.options) if i != self.answer_index]


@dataclass
class GroundingResult:
    score: float          # 0-1, final grounding score
    similarity: float     # cosine(claim, evidence)
    entailment: float     # NLI: evidence supports the claim
    contradiction: float  # NLI: evidence says the opposite
    page: int             # where the evidence is
    start: int            # character span of the evidence in that page's text
    end: int
    evidence: str
    flags: list[str] = field(default_factory=list)   # UNGROUNDED / WEAK_GROUNDING / CONTRADICTED / WRONG_KEY
    option_support: list[float] = field(default_factory=list)  # NLI support for EVERY option (same evidence)
    better_option: int | None = None   # WRONG_KEY: the option the chapter supports instead


@dataclass
class DistractorReport:
    """How good ONE wrong option is as a trap (step 4, core/distractors.py)."""
    option: str
    index: int                 # position in mcq.options
    plausibility: float        # 0-100: how believable this wrong option is (40+ is fine)
    similarity_to_key: float   # meaning-similarity to the correct answer (good: 0.30-0.85)
    on_topic: float            # meaning-similarity to the question + evidence
    length_ratio: float        # shorter / longer word count vs the correct answer (good: > 0.5)
    grammar_ok: bool           # same kind of answer as the key (number/unit, capital letter)
    lexical_overlap: float     # word overlap with the key (0-1)
    also_true: float           # NLI: does the chapter ALSO support this option? (high = two right answers)
    flags: list[str] = field(default_factory=list)


@dataclass
class QuestionReport:
    """The final result for one question (step 4, core/scoring.py)."""
    id: str
    verdict: str               # PASS / WARN / FAIL
    flags: list[str]           # every problem found (grounding + distractors + question wording)
    grounding: GroundingResult
    distractors: list[DistractorReport] = field(default_factory=list)
    quality: float = 0.0       # 0-100 overall quality of the question
