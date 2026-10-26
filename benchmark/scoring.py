import re
import unicodedata

import jiwer
from num2words import num2words

NUMBER = re.compile(r"\b\d+(?:\.\d+)?\b")


def normalize(text: str, expand_numbers: bool = True) -> str:
    if expand_numbers:
        text = NUMBER.sub(lambda match: num2words(match.group()), text)
    text = "".join(" " if unicodedata.category(char).startswith("P") else char for char in text)
    return " ".join(text.lower().split())


def score(reference: str, hypothesis: str, expand_numbers: bool = True) -> dict[str, int | float]:
    result = jiwer.process_words(
        normalize(reference, expand_numbers), normalize(hypothesis, expand_numbers)
    )
    return {
        "wer": result.wer,
        "substitutions": result.substitutions,
        "deletions": result.deletions,
        "insertions": result.insertions,
        "reference_words": result.hits + result.substitutions + result.deletions,
    }
