"""Stanford Sentiment Treebank (SST-5) loading.

The PTB-format trees ship with the repository in ``data/sst`` (they are small, and the
Stanford download site is often unreachable from CI). ``download()`` refetches them from
Stanford into ``$RNTN_DATA_DIR`` if they are missing.
"""

from __future__ import annotations

import io
import os
import urllib.request
import zipfile
from pathlib import Path
from typing import Literal

from rntn_sentiment.tree import Node, parse_ptb

SST_URL = "https://nlp.stanford.edu/sentiment/trainDevTestTrees_PTB.zip"
SPLITS = ("train", "dev", "test")
Split = Literal["train", "dev", "test"]


def data_dir() -> Path:
    return Path(os.environ.get("RNTN_DATA_DIR", "data/sst"))


def download(dest: Path | None = None, url: str = SST_URL) -> Path:
    """Download and unpack ``{train,dev,test}.txt`` into ``dest``. No-op if already present."""
    dest = dest or data_dir()
    if all((dest / f"{s}.txt").exists() for s in SPLITS):
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=60) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    for split in SPLITS:
        member = f"trees/{split}.txt"
        (dest / f"{split}.txt").write_bytes(archive.read(member))
    return dest


def load(split: Split, root: Path | None = None, limit: int | None = None) -> list[Node]:
    path = (root or data_dir()) / f"{split}.txt"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `rntn download-data` first")
    trees: list[Node] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                trees.append(parse_ptb(line.strip()))
            if limit is not None and len(trees) >= limit:
                break
    return trees
