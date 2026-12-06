"""Bag-of-words Multinomial Naive Bayes, trained on every labeled phrase (the 2019 baseline)."""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline, make_pipeline

from rntn_sentiment.data import sst
from rntn_sentiment.evaluate import ModelMetrics, split_metrics
from rntn_sentiment.tree import Node


def phrases(trees: list[Node]) -> tuple[list[str], np.ndarray, np.ndarray]:
    texts, labels, is_root = [], [], []
    for t in trees:
        for n in t.postorder():
            texts.append(n.text())
            labels.append(n.label)
            is_root.append(n is t)
    return texts, np.asarray(labels), np.asarray(is_root)


def fit() -> Pipeline:
    texts, labels, _ = phrases(sst.load("train"))
    model = make_pipeline(
        CountVectorizer(lowercase=True, token_pattern=r"[^ ]+", ngram_range=(1, 2)),
        MultinomialNB(alpha=0.5),
    )
    model.fit(texts, labels)
    return model


def evaluate() -> ModelMetrics:
    model = fit()
    texts, labels, is_root = phrases(sst.load("test"))
    probs = model.predict_proba(texts)
    return ModelMetrics(
        model="naive-bayes",
        all_nodes=split_metrics(labels, probs),
        root=split_metrics(labels[is_root], probs[is_root]),
        notes="Unigram+bigram counts, trained on all train phrases",
    )
