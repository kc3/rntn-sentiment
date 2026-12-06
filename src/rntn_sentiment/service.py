"""Text in, annotated sentiment tree out. Shared by the API and the CLI."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

from rntn_sentiment.model.numpy_rntn import NumpyRNTN
from rntn_sentiment.parsing import Parser, default_parser
from rntn_sentiment.tree import LABEL_NAMES

DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "models" / "rntn.npz"


def model_path() -> Path:
    return Path(os.environ.get("RNTN_MODEL", DEFAULT_MODEL))


@dataclass
class SentimentService:
    model: NumpyRNTN
    parser: Parser

    @classmethod
    def from_env(cls) -> SentimentService:
        return cls(NumpyRNTN.load(model_path()), default_parser())

    @cached_property
    def vocab(self) -> set[str]:
        return set(self.model.w.vocab)

    def predict(self, text: str) -> dict[str, Any]:
        tree = self.model.annotate(self.parser.parse(text))
        words = tree.words()
        unknown = sorted({w for w in words if w not in self.vocab})
        assert tree.probabilities is not None
        return {
            "label": tree.label,
            "label_name": LABEL_NAMES[tree.label],
            "probabilities": tree.probabilities,
            "tree": tree.to_json(),
            "tokens": words,
            "unknown_tokens": unknown,
            "parser": self.parser.name,
        }
