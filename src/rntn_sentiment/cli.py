"""Command line: ``rntn --help``."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)

ModelOpt = Annotated[Path, typer.Option("--model", "-m", help="Path to an .npz model")]


@app.callback()
def main(verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


@app.command("download-data")
def download_data(dest: Path | None = None) -> None:
    """Download the SST PTB trees (train/dev/test)."""
    from rntn_sentiment.data import sst

    typer.echo(f"SST trees in {sst.download(dest)}")


@app.command("download-parser")
def download_parser(dest: str | None = None) -> None:
    """Download the Stanza English tokenizer, POS tagger and constituency parser."""
    from rntn_sentiment.parsing.stanza_parser import download_models

    download_models(dest)


@app.command()
def train(
    out: Annotated[Path, typer.Option("--out", "-o")] = Path("models/rntn-retrained.npz"),
    dim: int = 30,
    epochs: int = 40,
    batch_size: int = 32,
    lr: float = 0.01,
    l2: float = 1e-4,
    class_weight_power: float = 0.0,
    patience: int = 6,
    seed: int = 13,
    train_limit: int | None = None,
) -> None:
    """Train the RNTN (PyTorch) and export the best dev-root checkpoint to .npz."""
    from rntn_sentiment.train import TrainConfig
    from rntn_sentiment.train import train as run

    out.parent.mkdir(parents=True, exist_ok=True)
    run(
        TrainConfig(
            dim=dim,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            l2=l2,
            class_weight_power=class_weight_power,
            patience=patience,
            seed=seed,
            train_limit=train_limit,
        ),
        out,
    )


@app.command()
def evaluate(
    model: ModelOpt = Path("models/rntn.npz"),
    name: Annotated[str, typer.Option(help="Name used in results/<name>.json")] = "rntn",
    notes: str = "",
    save: bool = True,
) -> None:
    """Score an RNTN on the SST test set (all phrases and sentence roots)."""
    from rntn_sentiment.data import sst
    from rntn_sentiment.evaluate import ModelMetrics, split_metrics
    from rntn_sentiment.model.numpy_rntn import NumpyRNTN

    rntn = NumpyRNTN.load(model)
    flat = rntn.flatten(sst.load("test"))
    probs = rntn.predict_proba_flat(flat)
    metrics = ModelMetrics(
        model=name,
        all_nodes=split_metrics(flat.label, probs),
        root=split_metrics(flat.label[flat.is_root], probs[flat.is_root]),
        notes=notes,
    )
    _report(metrics, save)


@app.command("baseline-nb")
def baseline_nb(save: bool = True) -> None:
    """Train and score the bag-of-words Naive Bayes baseline."""
    from rntn_sentiment.baselines import naive_bayes

    _report(naive_bayes.evaluate(), save)


@app.command("baseline-transformer")
def baseline_transformer(
    model_name: str = "distilbert-base-uncased",
    epochs: int = 2,
    max_train_phrases: int = 60_000,
    save: bool = True,
) -> None:
    """Fine-tune and score a transformer (slow on CPU; see the GitHub workflow)."""
    from rntn_sentiment.baselines import transformer

    _report(
        transformer.run(model_name=model_name, epochs=epochs, max_train_phrases=max_train_phrases),
        save,
    )


@app.command()
def report(readme: Path = Path("README.md"), results: Path = Path("results")) -> None:
    """Rebuild the README results table from results/*.json."""
    from rntn_sentiment.evaluate import load_all, markdown_table, update_readme

    table = markdown_table(load_all(results))
    update_readme(readme, table)
    typer.echo(table)


@app.command()
def predict(text: str, model: ModelOpt = Path("models/rntn.npz"), tree: bool = False) -> None:
    """Score one piece of text."""
    import os

    os.environ.setdefault("RNTN_MODEL", str(model))
    from rntn_sentiment.service import SentimentService

    out = SentimentService.from_env().predict(text)
    if not tree:
        out.pop("tree")
    typer.echo(json.dumps(out, indent=2))


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000, reload: bool = False) -> None:
    """Run the API and demo page locally."""
    import uvicorn

    uvicorn.run(
        "rntn_sentiment.api.app:create_app", factory=True, host=host, port=port, reload=reload
    )


def _report(metrics, save: bool) -> None:  # type: ignore[no-untyped-def]
    r, a = metrics.root, metrics.all_nodes
    typer.echo(
        f"{metrics.model}: root acc {r.accuracy:.4f} (macro-F1 {r.macro_f1:.4f}) | "
        f"all-nodes acc {a.accuracy:.4f} (weighted-F1 {a.weighted_f1:.4f})"
    )
    if save:
        typer.echo(f"saved {metrics.save()}")
