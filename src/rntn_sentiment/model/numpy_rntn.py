"""Dependency-light RNTN inference in NumPy, used for serving.

Composition for an inner node with children vectors ``a`` and ``b`` (Socher et al., 2013)::

    x = [a; b]                                  # shape (2d,)
    h = tanh(W x + b_c + x^T T^[1:d] x)         # shape (d,)
    p = softmax(U^T h + b_s)                    # shape (C,)

Weights are stored in a single ``.npz`` file:

=========  =================  ==========================================
key        shape              meaning
=========  =================  ==========================================
L          (V + 1, d)         word embeddings; last row is the UNK vector
W          (d, 2d)            composition weights
b          (d,)               composition bias
T          (2d, 2d, d)        composition tensor
U          (d, C)             projection to class logits
bs         (C,)               projection bias
vocab      (V,)               vocabulary, row i of L is vocab[i]
=========  =================  ==========================================
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from rntn_sentiment.tree import FlatTrees, Node, flatten

Array = npt.NDArray[np.float64]


def softmax(z: Array) -> Array:
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    out: Array = e / e.sum(axis=-1, keepdims=True)
    return out


@dataclass
class RNTNWeights:
    L: Array
    W: Array
    b: Array
    T: Array
    U: Array
    bs: Array
    vocab: list[str]

    @property
    def dim(self) -> int:
        return int(self.W.shape[0])

    @property
    def num_labels(self) -> int:
        return int(self.U.shape[1])

    @property
    def unk(self) -> int:
        return len(self.vocab)

    def validate(self) -> None:
        d, c, v = self.dim, self.num_labels, len(self.vocab)
        expected = {
            "L": (v + 1, d),
            "W": (d, 2 * d),
            "b": (d,),
            "T": (2 * d, 2 * d, d),
            "U": (d, c),
            "bs": (c,),
        }
        for name, shape in expected.items():
            actual = getattr(self, name).shape
            if actual != shape:
                raise ValueError(f"{name} has shape {actual}, expected {shape}")

    def save(self, path: str | Path) -> None:
        self.validate()
        np.savez_compressed(
            path,
            L=self.L.astype(np.float32),
            W=self.W.astype(np.float32),
            b=self.b.astype(np.float32),
            T=self.T.astype(np.float32),
            U=self.U.astype(np.float32),
            bs=self.bs.astype(np.float32),
            vocab=np.asarray(self.vocab, dtype=np.str_),
        )

    @classmethod
    def load(cls, path: str | Path) -> RNTNWeights:
        with np.load(path, allow_pickle=False) as f:
            weights = cls(
                **{k: f[k].astype(np.float64) for k in ("L", "W", "b", "T", "U", "bs")},
                vocab=[str(w) for w in f["vocab"]],
            )
        weights.validate()
        return weights


class NumpyRNTN:
    """Batched, level-by-level forward pass. No Python loop over nodes."""

    def __init__(self, weights: RNTNWeights) -> None:
        self.w = weights
        self.word_index = {word: i for i, word in enumerate(weights.vocab)}

    @classmethod
    def load(cls, path: str | Path) -> NumpyRNTN:
        return cls(RNTNWeights.load(path))

    def flatten(self, trees: list[Node]) -> FlatTrees:
        return flatten(trees, self.word_index, self.w.unk)

    def node_vectors(self, flat: FlatTrees) -> Array:
        w = self.w
        h = np.zeros((len(flat), w.dim))
        leaves = flat.level == 0
        h[leaves] = w.L[flat.word[leaves]]
        for level in range(1, int(flat.level.max(initial=0)) + 1):
            idx = np.flatnonzero(flat.level == level)
            x = np.concatenate([h[flat.left[idx]], h[flat.right[idx]]], axis=1)
            standard = x @ w.W.T + w.b
            tensor = np.einsum("ni,ijk,nj->nk", x, w.T, x, optimize=True)
            h[idx] = np.tanh(standard + tensor)
        return h

    def predict_proba_flat(self, flat: FlatTrees) -> Array:
        """Class probabilities for every node in the batch, shape (num_nodes, C)."""
        h = self.node_vectors(flat)
        return softmax(h @ self.w.U + self.w.bs)

    def predict_proba(self, trees: list[Node]) -> Array:
        return self.predict_proba_flat(self.flatten(trees))

    def annotate(self, tree: Node) -> Node:
        """Set ``label`` and ``probabilities`` on every node of ``tree`` from model output."""
        probs = self.predict_proba([tree])
        for node, p in zip(tree.postorder(), probs, strict=True):
            node.label = int(np.argmax(p))
            node.probabilities = [round(float(v), 4) for v in p]
        return tree
