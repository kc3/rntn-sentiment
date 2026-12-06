import pytest

from rntn_sentiment.tree import Node, flatten, leaf, parse_ptb, right_branching

EXAMPLE = "(2 (3 (3 Effective) (2 but)) (1 (1 too-tepid) (2 biopic)))"


def test_round_trip() -> None:
    assert parse_ptb(EXAMPLE).to_ptb() == EXAMPLE


def test_text_and_labels() -> None:
    root = parse_ptb(EXAMPLE)
    assert root.text() == "Effective but too-tepid biopic"
    assert root.label == 2
    assert [n.label for n in root.postorder()] == [3, 2, 3, 1, 2, 1, 2]


def test_postorder_children_before_parents() -> None:
    nodes = parse_ptb(EXAMPLE).postorder()
    seen: set[int] = set()
    for n in nodes:
        if not n.is_leaf:
            left, right = n.children()
            assert id(left) in seen and id(right) in seen
        seen.add(id(n))
    assert nodes[-1].text() == "Effective but too-tepid biopic"


def test_non_breaking_space_inside_token() -> None:
    # Real SST line: "8\xa01\/2" is a single token.
    root = parse_ptb("(2 (2 like) (2 8\xa01\\/2))")
    assert root.words() == ["like", "8\xa01\\/2"]


@pytest.mark.parametrize("bad", ["(2 a", "(9 a)", "(2 a) extra", "2 a)"])
def test_parse_errors(bad: str) -> None:
    with pytest.raises((ValueError, IndexError)):
        parse_ptb(bad)


def test_node_validation() -> None:
    with pytest.raises(ValueError):
        Node(2)  # neither word nor children
    with pytest.raises(ValueError):
        Node(2, word="x", left=leaf("a"), right=leaf("b"))


def test_right_branching() -> None:
    t = right_branching([leaf("a"), leaf("b"), leaf("c")])
    assert t.to_ptb() == "(2 (2 a) (2 (2 b) (2 c)))"


def test_flatten_levels_and_indices() -> None:
    trees = [parse_ptb(EXAMPLE), parse_ptb("(4 great)")]
    flat = flatten(trees, {"but": 0, "biopic": 1}, unk=2)
    assert len(flat) == 8
    assert flat.is_root.tolist() == [False] * 6 + [True, True]
    assert flat.level.tolist() == [0, 0, 1, 0, 0, 1, 2, 0]
    assert flat.word.tolist() == [2, 0, -1, 2, 1, -1, -1, 2]
    for i in range(len(flat)):
        if flat.left[i] >= 0:
            assert flat.left[i] < i and flat.right[i] < i


def test_to_json_shape() -> None:
    j = parse_ptb(EXAMPLE).to_json()
    assert j["text"] == "Effective but too-tepid biopic"
    assert [c["text"] for c in j["children"]] == ["Effective but", "too-tepid biopic"]
    assert j["children"][0]["children"][0]["word"] == "Effective"
