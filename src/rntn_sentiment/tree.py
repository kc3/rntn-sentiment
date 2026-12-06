"""Binary sentiment trees in Stanford Sentiment Treebank (PTB) format.

Example: ``(2 (3 (3 Effective) (2 but)) (1 (1 too-tepid) (2 biopic)))``
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

LABEL_NAMES = ("very negative", "negative", "neutral", "positive", "very positive")
NUM_LABELS = len(LABEL_NAMES)
NEUTRAL = 2


@dataclass(eq=False)
class Node:
    """A node in a binary sentiment tree. Leaves carry a word, inner nodes two children."""

    label: int = NEUTRAL
    word: str | None = None
    left: Node | None = None
    right: Node | None = None
    probabilities: list[float] | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if not 0 <= self.label < NUM_LABELS:
            raise ValueError(f"label must be in [0, {NUM_LABELS}), got {self.label}")
        if self.is_leaf == (self.left is not None or self.right is not None):
            raise ValueError("a node is either a leaf with a word or has two children")
        if not self.is_leaf and (self.left is None or self.right is None):
            raise ValueError("inner nodes need both children")

    @property
    def is_leaf(self) -> bool:
        return self.word is not None

    def children(self) -> tuple[Node, Node]:
        assert self.left is not None and self.right is not None
        return self.left, self.right

    def postorder(self) -> list[Node]:
        """All nodes, children before parents; the root is last."""
        out: list[Node] = []
        stack: list[tuple[Node, bool]] = [(self, False)]
        while stack:
            node, expanded = stack.pop()
            if node.is_leaf or expanded:
                out.append(node)
            else:
                left, right = node.children()
                stack.append((node, True))
                stack.append((right, False))
                stack.append((left, False))
        return out

    def leaves(self) -> Iterator[Node]:
        return (n for n in self.postorder() if n.is_leaf)

    def words(self) -> list[str]:
        return [n.word for n in self.leaves() if n.word is not None]

    def text(self) -> str:
        return " ".join(self.words())

    def to_ptb(self) -> str:
        if self.is_leaf:
            return f"({self.label} {self.word})"
        left, right = self.children()
        return f"({self.label} {left.to_ptb()} {right.to_ptb()})"

    def to_json(self) -> dict[str, Any]:
        """Nested dict for the D3 front end."""
        out: dict[str, Any] = {
            "label": self.label,
            "probabilities": self.probabilities,
            "text": self.text(),
        }
        if self.is_leaf:
            out["word"] = self.word
        else:
            out["children"] = [c.to_json() for c in self.children()]
        return out

    def __str__(self) -> str:
        return self.to_ptb()


def parse_ptb(tree_string: str) -> Node:
    """Parse one SST tree string into a :class:`Node`."""
    # Split on ASCII whitespace only: SST has tokens like "8\xa01\/2" with a non-breaking space.
    spaced = tree_string.replace("(", " ( ").replace(")", " ) ")
    tokens = [t for t in re.split(r"[ \t\r\n]+", spaced) if t]
    pos = 0

    def parse() -> Node:
        nonlocal pos
        if tokens[pos] != "(":
            raise ValueError(f"expected '(' at token {pos}: {tree_string!r}")
        pos += 1
        label = int(tokens[pos])
        pos += 1
        if tokens[pos] == "(":
            left = parse()
            right = parse()
            node = Node(label, left=left, right=right)
        else:
            node = Node(label, word=tokens[pos])
            pos += 1
        if tokens[pos] != ")":
            raise ValueError(f"expected ')' at token {pos}: {tree_string!r}")
        pos += 1
        return node

    root = parse()
    if pos != len(tokens):
        raise ValueError(f"trailing tokens in tree: {tree_string!r}")
    return root


def leaf(word: str, label: int = NEUTRAL) -> Node:
    return Node(label, word=word)


def join(left: Node, right: Node, label: int = NEUTRAL) -> Node:
    return Node(label, left=left, right=right)


def right_branching(nodes: list[Node]) -> Node:
    """Fold a list of subtrees into ``(n0 (n1 (n2 ...)))``."""
    if not nodes:
        raise ValueError("cannot build a tree from zero nodes")
    acc = nodes[-1]
    for node in reversed(nodes[:-1]):
        acc = join(node, acc)
    return acc


@dataclass
class FlatTrees:
    """A batch of trees flattened into post-order arrays (children always precede parents).

    ``level`` is the height above the leaves (leaves are 0), so every node at level k
    depends only on nodes at levels < k. That lets the model process a whole batch one
    level at a time instead of one node at a time.
    """

    word: npt.NDArray[np.int64]  # vocabulary index for leaves, -1 for inner nodes
    left: npt.NDArray[np.int64]  # child indices, -1 for leaves
    right: npt.NDArray[np.int64]
    label: npt.NDArray[np.int64]
    level: npt.NDArray[np.int64]
    is_root: npt.NDArray[np.bool_]

    def __len__(self) -> int:
        return len(self.label)


def flatten(trees: list[Node], word_index: dict[str, int], unk: int) -> FlatTrees:
    words: list[int] = []
    lefts: list[int] = []
    rights: list[int] = []
    labels: list[int] = []
    levels: list[int] = []
    roots: list[bool] = []
    for tree in trees:
        nodes = tree.postorder()
        offset = len(labels)
        index = {id(n): offset + i for i, n in enumerate(nodes)}
        level: dict[int, int] = {}
        for n in nodes:
            if n.is_leaf:
                assert n.word is not None
                words.append(word_index.get(n.word, unk))
                lefts.append(-1)
                rights.append(-1)
                level[id(n)] = 0
            else:
                left, right = n.children()
                words.append(-1)
                lefts.append(index[id(left)])
                rights.append(index[id(right)])
                level[id(n)] = 1 + max(level[id(left)], level[id(right)])
            labels.append(n.label)
            levels.append(level[id(n)])
            roots.append(n is tree)
    return FlatTrees(
        word=np.asarray(words, dtype=np.int64),
        left=np.asarray(lefts, dtype=np.int64),
        right=np.asarray(rights, dtype=np.int64),
        label=np.asarray(labels, dtype=np.int64),
        level=np.asarray(levels, dtype=np.int64),
        is_root=np.asarray(roots, dtype=np.bool_),
    )
