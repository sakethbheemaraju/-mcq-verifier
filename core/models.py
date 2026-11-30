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
    number: int  # starting at 1
    text: str    # cleaned text; Passage.start/end refer to this string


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
