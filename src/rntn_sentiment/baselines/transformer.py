"""Fine-tuned transformer reference point on SST-5.

Trained on every labeled phrase of the train trees (as the RNTN is), evaluated on the
same test phrases and roots. Too slow for a laptop CPU at full size; it runs in GitHub
Actions via ``.github/workflows/transformer-baseline.yml``.
"""

from __future__ import annotations

import logging
import random

import numpy as np
import torch

from rntn_sentiment.baselines.naive_bayes import phrases
from rntn_sentiment.data import sst
from rntn_sentiment.evaluate import ModelMetrics, split_metrics

log = logging.getLogger(__name__)


def _batches(texts: list[str], labels: np.ndarray, tokenizer, batch_size: int, shuffle: bool):  # type: ignore[no-untyped-def]
    order = list(range(len(texts)))
    if shuffle:
        random.shuffle(order)
    for i in range(0, len(order), batch_size):
        idx = order[i : i + batch_size]
        enc = tokenizer(
            [texts[j] for j in idx],
            padding=True,
            truncation=True,
            max_length=64,
            return_tensors="pt",
        )
        enc["labels"] = torch.as_tensor(labels[idx])
        yield enc


def run(
    model_name: str = "distilbert-base-uncased",
    epochs: int = 2,
    batch_size: int = 64,
    lr: float = 5e-5,
    max_train_phrases: int | None = 60_000,
    seed: int = 13,
) -> ModelMetrics:
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002
    torch.manual_seed(seed)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=5)

    texts, labels, is_root = phrases(sst.load("train"))
    # Always keep the full sentences; subsample shorter phrases to bound CPU time.
    keep = np.flatnonzero(is_root).tolist()
    rest = np.flatnonzero(~is_root).tolist()
    random.shuffle(rest)
    if max_train_phrases is not None:
        rest = rest[: max(0, max_train_phrases - len(keep))]
    idx = keep + rest
    train_texts = [texts[i] for i in idx]
    train_labels = labels[idx]
    log.info("training on %d phrases (%d sentences)", len(idx), len(keep))

    steps = epochs * ((len(idx) + batch_size - 1) // batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    model.train()
    step = 0
    for epoch in range(epochs):
        for batch in _batches(train_texts, train_labels, tokenizer, batch_size, shuffle=True):
            loss = model(**batch).loss
            loss.backward()
            opt.step()
            sched.step()
            opt.zero_grad()
            step += 1
            if step % 100 == 0:
                log.info("epoch %d step %d/%d loss %.4f", epoch + 1, step, steps, loss.item())

    model.eval()
    test_texts, test_labels, test_root = phrases(sst.load("test"))
    probs = []
    with torch.no_grad():
        for batch in _batches(test_texts, test_labels, tokenizer, 256, shuffle=False):
            batch.pop("labels")
            probs.append(torch.softmax(model(**batch).logits, dim=-1).numpy())
    p = np.concatenate(probs)
    return ModelMetrics(
        model=f"transformer-{model_name.split('/')[-1]}",
        all_nodes=split_metrics(test_labels, p.astype(np.float64)),
        root=split_metrics(test_labels[test_root], p[test_root].astype(np.float64)),
        notes=f"{epochs} epochs on {len(idx):,} train phrases, CPU",
    )
