"""Data shapes used across the project. Small labelled boxes, no logic."""

from dataclasses import dataclass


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
