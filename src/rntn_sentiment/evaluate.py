"""Metrics shared by every model so the results table compares like with like.

* **all nodes**: every phrase in every test tree (about 82.6k), the SST "fine-grained, all" setting.
* **root**: one prediction per test sentence (2,210), the SST "fine-grained, root" setting.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from rntn_sentiment.tree import NUM_LABELS


@dataclass
class SplitMetrics:
    n: int
    accuracy: float
    macro_f1: float
    weighted_f1: float
    log_loss: float | None
    confusion: list[list[int]]


@dataclass
class ModelMetrics:
    model: str
    all_nodes: SplitMetrics
    root: SplitMetrics
    notes: str = ""

    def save(self, results_dir: Path = Path("results")) -> Path:
        results_dir.mkdir(parents=True, exist_ok=True)
        path = results_dir / f"{self.model}.json"
        path.write_text(json.dumps(asdict(self), indent=2) + "\n")
        return path


def split_metrics(
    y_true: npt.NDArray[np.int64],
    y_prob: npt.NDArray[np.float64] | None = None,
    y_pred: npt.NDArray[np.int64] | None = None,
) -> SplitMetrics:
    if y_pred is None:
        assert y_prob is not None
        y_pred = np.argmax(y_prob, axis=1)
    confusion = np.zeros((NUM_LABELS, NUM_LABELS), dtype=np.int64)
    np.add.at(confusion, (y_true, y_pred), 1)
    tp = np.diag(confusion).astype(float)
    support = confusion.sum(axis=1).astype(float)
    predicted = confusion.sum(axis=0).astype(float)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    loss = None
    if y_prob is not None:
        p = np.clip(y_prob[np.arange(len(y_true)), y_true], 1e-15, 1.0)
        loss = round(float(-np.mean(np.log(p))), 4)
    return SplitMetrics(
        n=len(y_true),
        accuracy=round(float(tp.sum() / len(y_true)), 4),
        macro_f1=round(float(f1.mean()), 4),
        weighted_f1=round(float((f1 * support).sum() / support.sum()), 4),
        log_loss=loss,
        confusion=confusion.tolist(),
    )


def load_all(results_dir: Path = Path("results")) -> list[dict[str, object]]:
    return [json.loads(p.read_text()) for p in sorted(results_dir.glob("*.json"))]


def markdown_table(results: list[dict[str, object]]) -> str:
    rows = [
        "| Model | Root acc. | Root macro-F1 | All-nodes acc. | All-nodes weighted-F1 | Notes |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for r in sorted(results, key=lambda r: -float(r["root"]["accuracy"])):  # type: ignore[index]
        root, alln = r["root"], r["all_nodes"]
        rows.append(
            f"| {r['model']} | {root['accuracy']:.3f} | {root['macro_f1']:.3f} | "  # type: ignore[index]
            f"{alln['accuracy']:.3f} | {alln['weighted_f1']:.3f} | {r.get('notes', '')} |"  # type: ignore[index]
        )
    return "\n".join(rows)


def update_readme(readme: Path, table: str) -> None:
    start, end = "<!-- results:start -->", "<!-- results:end -->"
    text = readme.read_text()
    if start not in text or end not in text:
        raise ValueError(f"{readme} is missing the {start} / {end} markers")
    before, rest = text.split(start, 1)
    _, after = rest.split(end, 1)
    readme.write_text(f"{before}{start}\n{table}\n{end}{after}")
