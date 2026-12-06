"""One-off: convert the 2019 TensorFlow-era RNTN artifacts into the new ``.npz`` format.

Usage (from a checkout of kc3/Springboard at tag v0-springboard-2019)::

    uv run --with joblib scripts/convert_2019_weights.py \
        ../Springboard/capstone_1/models/RNTN_30_tanh_35_5_None_50_0.001_0.01_9645 \
        models/rntn-2019.npz

The 2019 model stored L as (d, V) and biases as column vectors. Unknown words were
given index -1, and in TensorFlow mapped to a random vector in [-1e-4, 1e-4]; the new
format makes that an explicit all-zero UNK row.
"""

import sys
from pathlib import Path

import joblib
import numpy as np

from rntn_sentiment.model.numpy_rntn import RNTNWeights


def main(src: Path, dst: Path) -> None:
    vocabulary: dict[str, int] = joblib.load(src / "vocabulary.pkl")
    L = np.load(src / "L.npy")  # (d, V)
    d, v = L.shape
    assert v == len(vocabulary), (v, len(vocabulary))
    vocab = [""] * v
    for word, i in vocabulary.items():
        vocab[i] = word
    weights = RNTNWeights(
        L=np.vstack([L.T, np.zeros((1, d))]),
        W=np.load(src / "W.npy"),
        b=np.load(src / "b.npy").reshape(-1),
        T=np.load(src / "T.npy").reshape(2 * d, 2 * d, d),
        U=np.load(src / "U.npy"),
        bs=np.load(src / "bs.npy").reshape(-1),
        vocab=vocab,
    )
    weights.save(dst)
    print(f"wrote {dst}: d={d}, vocab={v}, labels={weights.num_labels}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
