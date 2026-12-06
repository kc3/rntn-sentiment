from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from rntn_sentiment.model.numpy_rntn import NumpyRNTN, RNTNWeights  # noqa: E402
from rntn_sentiment.model.torch_rntn import TorchRNTN  # noqa: E402
from rntn_sentiment.tree import parse_ptb  # noqa: E402

TREES = ["(2 (3 (3 good) (2 movie)) (2 a))", "(1 (2 not) (3 (3 good) (2 (2 a) (2 movie))))"]


def test_torch_and_numpy_agree(tiny_weights: RNTNWeights) -> None:
    trees = [parse_ptb(s) for s in TREES]
    np_model = NumpyRNTN(tiny_weights)
    t_model = TorchRNTN.from_weights(tiny_weights).double()
    with torch.no_grad():
        logits = t_model(np_model.flatten(trees))
    np.testing.assert_allclose(
        torch.softmax(logits, dim=1).numpy(), np_model.predict_proba(trees), rtol=1e-6
    )


def test_export_round_trip(tmp_path: Path) -> None:
    model = TorchRNTN(["a", "b"], dim=3)
    path = tmp_path / "m.npz"
    model.to_weights().save(path)
    w = RNTNWeights.load(path)
    assert w.dim == 3 and w.vocab == ["a", "b"]
    assert np.all(w.L[w.unk] == 0)


def test_one_step_reduces_loss() -> None:
    torch.manual_seed(0)
    trees = [parse_ptb(s) for s in TREES]
    model = TorchRNTN(["a", "good", "movie", "not"], dim=6)
    flat = NumpyRNTN(model.to_weights()).flatten(trees)
    labels = torch.as_tensor(flat.label)
    opt = torch.optim.Adagrad(model.parameters(), lr=0.1)
    losses = []
    for _ in range(20):
        loss = torch.nn.functional.cross_entropy(model(flat), labels)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0] * 0.7


@pytest.mark.slow
@pytest.mark.usefixtures("requires_sst")
def test_short_training_run(tmp_path: Path) -> None:
    from rntn_sentiment.train import TrainConfig, train

    out = tmp_path / "m.npz"
    train(TrainConfig(epochs=2, train_limit=400, dim=10), out)
    assert RNTNWeights.load(out).dim == 10
