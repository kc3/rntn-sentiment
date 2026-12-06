"""Train the RNTN on SST-5 with AdaGrad and early stopping on dev root accuracy."""

from __future__ import annotations

import copy
import logging
import random
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from rntn_sentiment.data import sst
from rntn_sentiment.model.torch_rntn import TorchRNTN
from rntn_sentiment.tree import NUM_LABELS, Node, flatten

log = logging.getLogger(__name__)


@dataclass
class TrainConfig:
    dim: int = 30
    epochs: int = 30
    batch_size: int = 32
    lr: float = 0.01
    l2: float = 1e-4
    patience: int = 5
    class_weight_power: float = 0.0  # 0 = unweighted, 0.5 = inverse sqrt frequency
    seed: int = 13
    train_limit: int | None = None
    num_threads: int | None = None


def build_vocab(trees: list[Node]) -> list[str]:
    counts = Counter(w for t in trees for w in t.words())
    return sorted(counts)


def class_weights(trees: list[Node], power: float) -> torch.Tensor:
    counts = np.bincount([n.label for t in trees for n in t.postorder()], minlength=NUM_LABELS)
    w = (counts.sum() / np.maximum(counts, 1)) ** power
    return torch.as_tensor(w / w.mean(), dtype=torch.float32)


@torch.no_grad()
def root_accuracy(model: TorchRNTN, trees: list[Node]) -> tuple[float, float]:
    model.eval()
    flat = flatten(trees, {w: i for i, w in enumerate(model.vocab)}, model.unk)
    pred = model(flat).argmax(dim=1).numpy()
    root = flat.is_root
    return float((pred[root] == flat.label[root]).mean()), float((pred == flat.label).mean())


def train(cfg: TrainConfig, out: Path) -> TorchRNTN:
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)  # noqa: NPY002
    torch.manual_seed(cfg.seed)
    if cfg.num_threads:
        torch.set_num_threads(cfg.num_threads)

    train_trees = sst.load("train", limit=cfg.train_limit)
    dev_trees = sst.load("dev", limit=None if cfg.train_limit is None else cfg.train_limit // 4)
    model = TorchRNTN(build_vocab(train_trees), dim=cfg.dim)
    word_index = {w: i for i, w in enumerate(model.vocab)}
    loss_fn = nn.CrossEntropyLoss(
        weight=class_weights(train_trees, cfg.class_weight_power), reduction="sum"
    )
    opt = torch.optim.Adagrad(model.parameters(), lr=cfg.lr)
    log.info("vocab=%d train=%d dev=%d", len(model.vocab), len(train_trees), len(dev_trees))

    best_acc, best_state, bad_epochs = -1.0, copy.deepcopy(model.state_dict()), 0
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        random.shuffle(train_trees)
        start, total, nodes = time.time(), 0.0, 0
        for i in range(0, len(train_trees), cfg.batch_size):
            flat = flatten(train_trees[i : i + cfg.batch_size], word_index, model.unk)
            logits = model(flat)
            loss = loss_fn(logits, torch.as_tensor(flat.label)) / len(flat)
            loss = loss + cfg.l2 * model.l2() / 2
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(flat)
            nodes += len(flat)
        dev_root, dev_all = root_accuracy(model, dev_trees)
        log.info(
            "epoch %d loss=%.4f dev_root=%.4f dev_all=%.4f (%.0fs)",
            epoch,
            total / nodes,
            dev_root,
            dev_all,
            time.time() - start,
        )
        if dev_root > best_acc:
            best_acc, best_state, bad_epochs = dev_root, copy.deepcopy(model.state_dict()), 0
            model.to_weights().save(out)
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.patience:
                log.info("early stop after epoch %d", epoch)
                break

    model.load_state_dict(best_state)
    log.info("best dev root accuracy %.4f, saved to %s", best_acc, out)
    return model
