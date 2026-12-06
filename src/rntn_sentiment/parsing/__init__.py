"""Turn free text into binary trees the RNTN can score."""

from __future__ import annotations

import logging
import os
from typing import Protocol

from rntn_sentiment.tree import Node

log = logging.getLogger(__name__)


class Parser(Protocol):
    name: str

    def parse(self, text: str) -> Node: ...


def default_parser() -> Parser:
    """Stanza if installed and its models are present, else the simple fallback.

    Set ``RNTN_PARSER=simple`` to force the fallback, or ``RNTN_PARSER=stanza`` to fail
    loudly when Stanza can't load.
    """
    choice = os.environ.get("RNTN_PARSER", "auto")
    if choice in ("auto", "stanza"):
        try:
            from rntn_sentiment.parsing.stanza_parser import StanzaParser

            return StanzaParser()
        except Exception:
            if choice == "stanza":
                raise
            log.warning("Stanza unavailable, falling back to the simple parser", exc_info=True)
    from rntn_sentiment.parsing.simple import SimpleParser

    return SimpleParser()
