"""The vectorized model must match a literal per-node port of the 2019 implementation."""

from pathlib import Path

import numpy as np
import pytest

from rntn_sentiment.data import sst
from rntn_sentiment.evaluate import split_metrics
from rntn_sentiment.model.numpy_rntn import NumpyRNTN, RNTNWeights
from rntn_sentiment.tree import Node, parse_ptb

from .conftest import MODEL_2019, SST_DIR


def reference_2019(w: RNTNWeights, tree: Node) -> np.ndarray:
    """Per-node loop, as in ``RNTN.predict_proba_full_tree_notf`` (2019), with UNK = zeros."""
    index = {word: i for i, word in enumerate(w.vocab)}
    vec: dict[int, np.ndarray] = {}
    out = []
    for node in tree.postorder():
        if node.is_leaf:
            i = index.get(node.word or "", -1)
            vec[id(node)] = w.L[i] if i >= 0 else np.zeros(w.dim)
        else:
            left, right = node.children()
            x = np.concatenate([vec[id(left)], vec[id(right)]])
            zs = w.W @ x + w.b
            zd = np.array([x @ w.T[:, :, k] @ x for k in range(w.dim)])
            vec[id(node)] = np.tanh(zs + zd)
        logit = w.U.T @ vec[id(node)] + w.bs
        out.append(np.exp(logit) / np.exp(logit).sum())
    return np.asarray(out)


TREES = [
    "(2 (3 (3 good) (2 movie)) (2 a))",
    "(1 (2 not) (3 (3 good) (2 (2 a) (2 movie))))",
    "(2 unseen-word)",
]


def test_matches_reference(tiny_weights: RNTNWeights) -> None:
    model = NumpyRNTN(tiny_weights)
    trees = [parse_ptb(s) for s in TREES]
    batched = model.predict_proba(trees)
    expected = np.concatenate([reference_2019(tiny_weights, t) for t in trees])
    np.testing.assert_allclose(batched, expected, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(batched.sum(axis=1), 1.0)


def test_save_load_round_trip(tiny_weights: RNTNWeights, tmp_path: Path) -> None:
    path = tmp_path / "m.npz"
    tiny_weights.save(path)
    loaded = RNTNWeights.load(path)
    assert loaded.vocab == tiny_weights.vocab
    np.testing.assert_allclose(loaded.T, tiny_weights.T, rtol=1e-6)


def test_shape_validation(tiny_weights: RNTNWeights) -> None:
    tiny_weights.U = tiny_weights.U[:, :3].T
    with pytest.raises(ValueError, match="U has shape"):
        tiny_weights.validate()


def test_annotate_sets_every_node(tiny_weights: RNTNWeights) -> None:
    tree = NumpyRNTN(tiny_weights).annotate(parse_ptb(TREES[1]))
    for node in tree.postorder():
        assert node.probabilities is not None and len(node.probabilities) == 5
        assert node.label == int(np.argmax(node.probabilities))


@pytest.mark.usefixtures("requires_sst")
def test_2019_model_reproduces_published_numbers() -> None:
    """The 2019 capstone reported 0.6647 all-node and 0.3738 root accuracy on test."""
    model = NumpyRNTN.load(MODEL_2019)
    flat = model.flatten(sst.load("test", root=SST_DIR))
    probs = model.predict_proba_flat(flat)
    assert split_metrics(flat.label, probs).accuracy == pytest.approx(0.6647, abs=5e-4)
    root = flat.is_root
    assert split_metrics(flat.label[root], probs[root]).accuracy == pytest.approx(0.3738, abs=5e-4)


@pytest.mark.usefixtures("requires_sst")
def test_2019_model_matches_reference_on_real_trees() -> None:
    model = NumpyRNTN.load(MODEL_2019)
    trees = sst.load("test", root=SST_DIR, limit=20)
    np.testing.assert_allclose(
        model.predict_proba(trees),
        np.concatenate([reference_2019(model.w, t) for t in trees]),
        rtol=1e-9,
    )
