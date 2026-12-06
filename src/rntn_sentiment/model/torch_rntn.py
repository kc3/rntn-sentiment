"""PyTorch RNTN used for training. Exports to the NumPy format used for serving."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from rntn_sentiment.model.numpy_rntn import RNTNWeights
from rntn_sentiment.tree import NUM_LABELS, FlatTrees


class TorchRNTN(nn.Module):
    def __init__(self, vocab: list[str], dim: int = 30, num_labels: int = NUM_LABELS) -> None:
        super().__init__()
        self.vocab = list(vocab)
        self.dim = dim
        v = len(vocab)
        # Row v is UNK. It stays zero (padding_idx) to match the serving model's convention.
        self.L = nn.Embedding(v + 1, dim, padding_idx=v)
        self.W = nn.Parameter(torch.empty(dim, 2 * dim))
        self.b = nn.Parameter(torch.zeros(dim))
        self.T = nn.Parameter(torch.empty(2 * dim, 2 * dim, dim))
        self.U = nn.Parameter(torch.empty(dim, num_labels))
        self.bs = nn.Parameter(torch.zeros(num_labels))
        self.reset_parameters()

    @property
    def unk(self) -> int:
        return len(self.vocab)

    def reset_parameters(self) -> None:
        r = 0.1
        nn.init.uniform_(self.L.weight, -r, r)
        with torch.no_grad():
            self.L.weight[self.unk].zero_()
        # Identity-like init on W (average of the two children) keeps early compositions stable.
        eye = torch.eye(self.dim)
        with torch.no_grad():
            self.W.copy_(
                0.5 * torch.cat([eye, eye], dim=1) + 0.01 * torch.randn(self.dim, 2 * self.dim)
            )
        nn.init.normal_(self.T, std=1e-3)
        nn.init.xavier_uniform_(self.U)

    def forward(self, flat: FlatTrees) -> Tensor:
        """Logits for every node, shape (num_nodes, C)."""
        word = torch.as_tensor(flat.word)
        left = torch.as_tensor(flat.left)
        right = torch.as_tensor(flat.right)
        level = torch.as_tensor(flat.level)
        n = len(flat)

        h = torch.zeros(n, self.dim, dtype=self.W.dtype)
        leaves = torch.nonzero(level == 0).squeeze(1)
        h = h.index_put((leaves,), self.L(word[leaves]))
        for k in range(1, int(level.max().item()) + 1):
            idx = torch.nonzero(level == k).squeeze(1)
            x = torch.cat([h[left[idx]], h[right[idx]]], dim=1)
            standard = x @ self.W.T + self.b
            tensor = torch.einsum("ni,ijk,nj->nk", x, self.T, x)
            h = h.index_put((idx,), torch.tanh(standard + tensor))
        logits: Tensor = h @ self.U + self.bs
        return logits

    def l2(self) -> Tensor:
        """Squared norm of the non-bias weights."""
        return (
            self.L.weight.pow(2).sum()
            + self.W.pow(2).sum()
            + self.T.pow(2).sum()
            + self.U.pow(2).sum()
        )

    def to_weights(self) -> RNTNWeights:
        def np64(t: Tensor):  # type: ignore[no-untyped-def]
            return t.detach().cpu().double().numpy()

        return RNTNWeights(
            L=np64(self.L.weight),
            W=np64(self.W),
            b=np64(self.b),
            T=np64(self.T),
            U=np64(self.U),
            bs=np64(self.bs),
            vocab=self.vocab,
        )

    @classmethod
    def from_weights(cls, w: RNTNWeights) -> TorchRNTN:
        model = cls(w.vocab, dim=w.dim, num_labels=w.num_labels)
        with torch.no_grad():
            model.L.weight.copy_(torch.as_tensor(w.L))
            for name in ("W", "b", "T", "U", "bs"):
                getattr(model, name).copy_(torch.as_tensor(getattr(w, name)))
        return model
