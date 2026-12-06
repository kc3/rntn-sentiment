from types import SimpleNamespace

import pytest

from rntn_sentiment.parsing.simple import SimpleParser
from rntn_sentiment.parsing.stanza_parser import binarize
from rntn_sentiment.parsing.tokens import tokenize


@pytest.mark.parametrize(
    ("text", "tokens"),
    [
        ("I didn't like it.", ["I", "did", "n't", "like", "it", "."]),
        (
            "It's a too-tepid biopic (sort of)!",
            ["It", "'s", "a", "too-tepid", "biopic", "-LRB-", "sort", "of", "-RRB-", "!"],
        ),
        ("Wait... what?", ["Wait", "...", "what", "?"]),
        ("“Great”", ["``", "Great", "''"]),
    ],
)
def test_tokenize_matches_sst_conventions(text: str, tokens: list[str]) -> None:
    assert tokenize(text) == tokens


def test_simple_parser_multi_sentence() -> None:
    tree = SimpleParser().parse("Great acting. Bad plot!")
    assert tree.words() == ["Great", "acting", ".", "Bad", "plot", "!"]
    left, right = tree.children()
    assert left.text() == "Great acting ."
    assert right.text() == "Bad plot !"


def test_simple_parser_rejects_empty() -> None:
    with pytest.raises(ValueError):
        SimpleParser().parse("   ")


def t(label: str, *children: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(label=label, children=list(children))


def test_binarize_collapses_unary_and_folds_right() -> None:
    # (ROOT (S (NP (DT The) (NN film)) (VP (VBZ is) (ADJP (RB not) (JJ good))) (. .)))
    tree = t(
        "ROOT",
        t(
            "S",
            t("NP", t("DT", t("The")), t("NN", t("film"))),
            t("VP", t("VBZ", t("is")), t("ADJP", t("RB", t("not")), t("JJ", t("good")))),
            t(".", t(".")),
        ),
    )
    node = binarize(tree)
    assert node.to_ptb() == "(2 (2 (2 The) (2 film)) (2 (2 (2 is) (2 (2 not) (2 good))) (2 .)))"


def test_binarize_escapes_parentheses() -> None:
    assert binarize(t("X", t("-LRB-", t("(")), t("NN", t("x")))).words() == ["-LRB-", "x"]


@pytest.mark.stanza
def test_stanza_end_to_end() -> None:
    pytest.importorskip("stanza")
    from rntn_sentiment.parsing.stanza_parser import StanzaParser

    try:
        parser = StanzaParser()
    except Exception as e:  # models not downloaded
        pytest.skip(f"Stanza models unavailable: {e}")
    tree = parser.parse("The film is not good. I loved the music!")
    assert tree.words() == [
        "The",
        "film",
        "is",
        "not",
        "good",
        ".",
        "I",
        "loved",
        "the",
        "music",
        "!",
    ]
    assert tree.left is not None and tree.left.text() == "The film is not good ."
