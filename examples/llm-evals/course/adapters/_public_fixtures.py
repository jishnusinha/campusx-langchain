"""Adapter-only toy data. No course datasets, logs, or caller payloads cross the boundary."""

from dataclasses import dataclass
from types import MappingProxyType


@dataclass(frozen=True)
class PublicCase:
    question: str
    response: str
    reference: str
    contexts: tuple[str, ...]


_CASES = MappingProxyType({
    "correct": PublicCase(
        "How many fictional Moon Library books may a visitor borrow?",
        "A visitor may borrow three books.",
        "A visitor may borrow three books.",
        ("Moon Library policy: Each visitor may borrow three books.",
         "Moon Library policy: The library closes at dusk."),
    ),
    "incorrect": PublicCase(
        "How long is a fictional Moon Library loan?",
        "The loan lasts ten days.",
        "The loan lasts seven days.",
        ("Moon Library policy: The loan period is seven days.",),
    ),
})

PUBLIC_CASE_IDS = tuple(_CASES)


def public_case(fixture_id: str) -> PublicCase:
    if type(fixture_id) is not str or fixture_id not in _CASES:
        raise PermissionError("Optional workflows accept only the bundled public fixture IDs.")
    return _CASES[fixture_id]
