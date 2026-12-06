"""Dependency-free fallback parser: regex tokenizer + right-branching binarization.

It gives the RNTN a valid tree without a constituency parser. Phrase-level predictions
are less meaningful than with Stanza, but the sentence-level label is usually close.
Used in unit tests and when Stanza is not installed.
"""

from __future__ import annotations

import re

from rntn_sentiment.parsing.tokens import tokenize
from rntn_sentiment.tree import Node, leaf, right_branching

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


class SimpleParser:
    name = "simple"

    def parse(self, text: str) -> Node:
        sentences = []
        for chunk in _SENTENCE_END.split(text.strip()):
            tokens = tokenize(chunk)
            if tokens:
                sentences.append(right_branching([leaf(t) for t in tokens]))
        if not sentences:
            raise ValueError("no tokens found in input")
        return right_branching(sentences)
