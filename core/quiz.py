"""Load a quiz file (JSON) into MCQ objects, with clear errors for bad input."""

import json

from core.models import MCQ


class QuizError(ValueError):
    pass


def load_quiz(data: bytes | str) -> list[MCQ]:
    try:
        items = json.loads(data)
    except json.JSONDecodeError as e:
        raise QuizError(f"The quiz file is not valid JSON: {e}") from e
    if not isinstance(items, list) or not items:
        raise QuizError("The quiz file must be a JSON list of questions.")

    mcqs = []
    for n, item in enumerate(items, start=1):
        where = f"Question {n}"
        if not isinstance(item, dict):
            raise QuizError(f"{where} is not an object.")
        question = str(item.get("question", "")).strip()
        options = item.get("options")
        answer_index = item.get("answer_index")
        if not question:
            raise QuizError(f"{where}: 'question' is missing or empty.")
        if not isinstance(options, list) or len(options) < 2 or not all(str(o).strip() for o in options):
            raise QuizError(f"{where}: 'options' must be a list of at least 2 non-empty answers.")
        if not isinstance(answer_index, int) or not 0 <= answer_index < len(options):
            raise QuizError(f"{where}: 'answer_index' must be a number from 0 to {len(options) - 1}.")
        mcqs.append(MCQ(str(item.get("id") or f"q{n}"), question, [str(o).strip() for o in options], answer_index))
    return mcqs
