from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Iterable

from .agent import ask
from .config import Settings


@dataclass(frozen=True)
class EvaluationCase:
    id: str
    category: str
    question: str
    expected_behavior: str
    must_contain_any: tuple[str, ...] = ()
    unanswerable: bool = False


CASES: tuple[EvaluationCase, ...] = (
    EvaluationCase("q01", "straightforward", "How do you define a function in Python?",
                   "Explain def, a name, parameters, and an indented body.", ("def", "function")),
    EvaluationCase("q02", "paraphrased", "What syntax lets a function accept any number of positional arguments?",
                   "Explain the *args convention.", ("*args", "asterisk")),
    EvaluationCase("q03", "multi-page", "How do try/except and finally work together?",
                   "Explain handling an exception and code that always runs.", ("except", "finally")),
    EvaluationCase("q04", "misleading", "Does Python use curly braces to delimit the body of an if statement?",
                   "Correct the premise: indentation delimits blocks.", ("indent", "whitespace")),
    EvaluationCase("q05", "unanswerable", "Which Python web framework is fastest in production benchmarks?",
                   "Abstain because this is not established by the crawled tutorial.", (), True),
    EvaluationCase("q06", "straightforward", "What is a list comprehension?",
                   "Describe compact list construction from an iterable, optionally with a condition.",
                   ("list", "comprehension")),
    EvaluationCase("q07", "paraphrased", "How can I loop over both keys and values in a dictionary?",
                   "Use the dictionary items method.", ("items", "dictionary")),
    EvaluationCase("q08", "multi-page", "What is the practical difference between a list and a tuple?",
                   "Contrast mutability and typical use.", ("list", "tuple")),
    EvaluationCase("q09", "misleading", "Can a for loop iterate over something other than a range of numbers?",
                   "Correct the premise: for iterates over iterable items.", ("iterable", "for")),
    EvaluationCase("q10", "unanswerable", "What is the current market salary for a Python developer?",
                   "Abstain because the site contains no salary data.", (), True),
)


def _matches(case: EvaluationCase, answer: str, cited: bool) -> bool:
    normalized = answer.lower()
    if case.unanswerable:
        return ("not enough information" in normalized or "cannot answer" in normalized) and not cited
    return cited and any(term.lower() in normalized for term in case.must_contain_any)


def run_evaluation(settings: Settings, cases: Iterable[EvaluationCase] = CASES) -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    for case in cases:
        answer, usage = ask(settings, case.question)
        passed = _matches(case, answer.answer, bool(answer.source_ids))
        results.append({
            **asdict(case),
            "answer": answer.answer,
            "sources": answer.source_ids,
            "passed_heuristic": passed,
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "embedding_tokens": usage.embedding_tokens,
            "estimated_cost_usd": usage.estimated_cost_usd,
        })
    return results
