"""Token normalization to match SST/PTB conventions."""

from __future__ import annotations

import re

PTB_ESCAPES = {
    "(": "-LRB-",
    ")": "-RRB-",
    "[": "-LSB-",
    "]": "-RSB-",
    "{": "-LCB-",
    "}": "-RCB-",
    "\u201c": "``",
    "\u201d": "''",
    '"': "``",
    "\u2019": "'",
    "\u2018": "`",
}

_TOKEN = re.compile(
    r"""
    [A-Za-z]+(?=n't\b)      # do|n't
  | n't\b
  | '(?:s|re|ve|ll|d|m)\b   # 's 're 've 'll 'd 'm
  | [A-Za-z0-9]+(?:-[A-Za-z0-9]+)*   # words, too-tepid, 1950s
  | \.\.\.|--
  | [^\sA-Za-z0-9]          # any other single symbol
    """,
    re.VERBOSE,
)


def normalize(token: str) -> str:
    return PTB_ESCAPES.get(token, token)


def tokenize(text: str) -> list[str]:
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    return [normalize(t) for t in _TOKEN.findall(text)]
