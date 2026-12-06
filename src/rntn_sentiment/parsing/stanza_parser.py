"""Constituency parsing with Stanza, binarized the way the SST trees are.

Replaces the 2019 setup that needed a Java Stanford CoreNLP server on port 9000.
Models are looked up in ``$STANZA_RESOURCES_DIR`` and never downloaded at request time;
fetch them ahead of time with ``rntn download-parser``.
"""

from __future__ import annotations

import os
from typing import Any

from rntn_sentiment.parsing.tokens import normalize
from rntn_sentiment.tree import Node, leaf, right_branching

PROCESSORS = "tokenize,pos,constituency"


def download_models(resources_dir: str | None = None) -> None:
    import stanza

    stanza.download("en", processors=PROCESSORS, model_dir=resources_dir or _resources_dir())


def _resources_dir() -> str:
    return os.environ.get("STANZA_RESOURCES_DIR", os.path.expanduser("~/stanza_resources"))


def binarize(tree: Any) -> Node:
    """Convert a Stanza constituency tree into a binary :class:`Node` tree.

    Unary chains (ROOT -> S, NP -> NN -> word) collapse; nodes with more than two
    children fold to the right, as in the original 2019 conversion.
    """
    if not tree.children:
        return leaf(normalize(str(tree.label)))
    children = [binarize(c) for c in tree.children]
    return right_branching(children)


class StanzaParser:
    name = "stanza"

    def __init__(self, resources_dir: str | None = None, use_gpu: bool = False) -> None:
        import stanza

        self._nlp = stanza.Pipeline(
            "en",
            processors=PROCESSORS,
            dir=resources_dir or _resources_dir(),
            download_method=None,
            use_gpu=use_gpu,
            logging_level="WARN",
        )

    def parse(self, text: str) -> Node:
        doc = self._nlp(text)
        sentences = [binarize(s.constituency) for s in doc.sentences]
        if not sentences:
            raise ValueError("no tokens found in input")
        return right_branching(sentences)
