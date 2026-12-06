from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from rntn_sentiment.model.numpy_rntn import RNTNWeights

ROOT = Path(__file__).resolve().parents[1]
SST_DIR = Path(os.environ.get("RNTN_DATA_DIR", ROOT / "data" / "sst"))
MODEL_2019 = ROOT / "models" / "rntn-2019.npz"


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--runslow", action="store_true", help="run slow tests")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--runslow"):
        return
    skip = pytest.mark.skip(reason="needs --runslow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def sst_available() -> bool:
    return (SST_DIR / "test.txt").exists()


@pytest.fixture
def requires_sst(sst_available: bool) -> None:
    if not sst_available:
        pytest.skip("SST trees not downloaded (run `rntn download-data`)")


@pytest.fixture
def tiny_weights() -> RNTNWeights:
    rng = np.random.default_rng(0)
    d, c = 4, 5
    vocab = ["a", "good", "bad", "movie", "not"]
    return RNTNWeights(
        L=np.vstack([rng.normal(size=(len(vocab), d)), np.zeros((1, d))]),
        W=rng.normal(size=(d, 2 * d)) * 0.5,
        b=rng.normal(size=d) * 0.1,
        T=rng.normal(size=(2 * d, 2 * d, d)) * 0.1,
        U=rng.normal(size=(d, c)),
        bs=rng.normal(size=c) * 0.1,
        vocab=vocab,
    )
