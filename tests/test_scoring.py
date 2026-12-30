import pytest

from indicbench.scoring import extract_answer, score_text


@pytest.mark.parametrize(
    "text",
    [
        '{"chain": [7, -2]}',
        '```json\n{"chain": [7, -2]}\n```',
        'First {"chain": [1]} but finally {"chain": ["7", -2.0]}.',
        '{"chain": [७, -२]}',
        '{"chain": [৭, −২]}',
        '<think>maybe {"chain": [0, 0]}</think>{"chain": [7, -2]}',
        'set {a} then {"note": 1} {"chain": [7, -2]}',
    ],
)
def test_accepted_forms(text):
    assert score_text("slt", text, [7, -2]).outcome == "correct"


@pytest.mark.parametrize(
    "text",
    ["", "7, -2", '{"chain": 7}', '{"chain": [7, -2', '{"chain": [7.5]}', '{"chain": [null]}',
     '{"chain": [Infinity]}', '{"answer": [7, -2]}', '<think>{"chain": [7, -2]}'],
)  # fmt: skip
def test_unparsed_is_kept_apart_from_wrong(text):
    assert score_text("slt", text, [7, -2]).outcome == "unparsed"


def test_wrong_answers_and_partial_credit():
    score = score_text("slt", '{"chain": [7, 3]}', [7, -2])
    assert (score.outcome, score.partial) == ("wrong", 0.5)
    padded = score_text("slt", '{"chain": [7, -2, 1, 1]}', [7, -2])
    assert (padded.outcome, padded.partial) == ("wrong", 0.5)


def test_order_matters_only_where_it_should():
    assert score_text("prdsa", '{"states": ["B2222", "a1111"]}', ["A1111", "B2222"]).correct
    assert not score_text("prdsa", '{"states": ["A1111", "A1111"]}', ["A1111", "B2222"]).correct
    assert not score_text("trank", '{"ranking": ["B2222", "A1111"]}', ["A1111", "B2222"]).correct


def test_refusal_and_missing_key():
    assert score_text("dsa", "", "A1111", finish="refusal").outcome == "refusal"
    with pytest.raises(ValueError):
        extract_answer("{}", "state")
