import random

import pytest

from indicbench.dataset import DatasetSpec, build_items, load_dataset, validate_items, write_dataset
from indicbench.render import LANGUAGES, flat_templates, render, template_problems
from indicbench.tasks import TASKS, Puzzle, get_task
from indicbench.tasks.tournament import solved_by_shortcut

LEVELS = {"slt": (5, 9, 30), "dsa": (4, 6, 40), "prdsa": (6, 9, 20), "graph_sp": (15, 17, 60, 160),
          "trank": (9, 10, 16, 60)}  # fmt: skip


@pytest.mark.parametrize("name", sorted(TASKS))
def test_independent_solver_agrees_with_generator(name):
    task = get_task(name)
    for complexity in LEVELS[name]:
        for seed in range(25):
            puzzle = task.generate(complexity, random.Random(seed))
            assert task.solve(puzzle) == puzzle.answer
            assert task.is_correct(task.normalize(puzzle.answer), puzzle.answer)


def test_complexity_is_the_advertised_quantity():
    rng = random.Random(0)
    assert len(get_task("slt").generate(7, rng).records) == 7
    assert len(get_task("graph_sp").generate(23, rng).records) == 23
    assert len(get_task("trank").generate(12, rng).records) == 12
    assert len(get_task("dsa").generate(6, rng).entities) == 6


def test_graph_solver_rejects_a_second_shortest_path():
    def puzzle(*edges):
        records = [{"template": "record_friend", "u": u, "v": v} for u, v in edges]
        params = {"source": "A", "target": "D"}
        return Puzzle("graph_sp", len(edges), params, records, [], [])

    solve = get_task("graph_sp").solve
    assert solve(puzzle("AB", "BD", "AC")) == ["A", "B", "D"]
    with pytest.raises(ValueError, match="unique"):
        solve(puzzle("AB", "BD", "AC", "CD"))
    with pytest.raises(ValueError, match="unreachable"):
        solve(puzzle("AB"))


@pytest.mark.parametrize("rooms", [4, 6, 8])
def test_lazy_answers_score_no_better_than_chance(rooms):
    dsa, n = get_task("dsa"), 1500
    hits = [0, 0]
    for seed in range(n):
        puzzle = dsa.generate(rooms, random.Random(seed))
        for i, guess in enumerate(dsa.lazy_answers(puzzle)):
            hits[i] += guess == puzzle.answer
    assert [h / n for h in hits] == pytest.approx([1 / rooms] * 2, abs=0.04)


def test_pilot_v1_flaw_is_reproduced_only_on_request():
    dsa = get_task("dsa")
    old = [dsa.generate(2, random.Random(s), balanced=False) for s in range(30)]
    assert all(p.answer == p.params["start"] for p in old)
    with pytest.raises(ValueError, match=">= 4"):
        dsa.generate(3, random.Random(0))


def test_tournament_shortcuts_are_recognised():
    def check(*matches):
        records = [{"winner": w, "loser": l} for w, l in matches]
        return solved_by_shortcut(["A", "B", "C", "D", "E", "F"], records)

    path = ["AB", "BC", "CD", "DE", "EF"]
    assert check(*path)  # reading order
    assert check("EF", "CD", "AB", "DE", "BC")  # counts allow the right order once ties are broken
    # C has the most wins, D the most losses, and reading order starts in the wrong place.
    assert not check("EF", "CD", "AB", "DE", "BC", "CE", "CF", "BD", "AD")


def test_screened_puzzles_defeat_the_shortcuts():
    trank, prdsa = get_task("trank"), get_task("prdsa")
    for seed in range(100):
        p = trank.generate(9, random.Random(seed))
        assert not solved_by_shortcut(p.answer, p.records)
        p = prdsa.generate(6, random.Random(seed))
        assert not prdsa.solved_by_shortcut(p.params, p.records, p.answer)


@pytest.mark.parametrize(
    "task, level, options",
    [
        ("slt", 4, {"allow_short": True}),
        ("graph_sp", 14, {"allow_short": True}),
        ("trank", 8, {"screened": False}),
        ("prdsa", 5, {"screened": False}),
    ],
)
def test_guessable_levels_exist_only_on_request(task, level, options):
    with pytest.raises(ValueError, match=">="):
        get_task(task).generate(level, random.Random(0))
    puzzle = get_task(task).generate(level, random.Random(0), **options)
    assert get_task(task).solve(puzzle) == puzzle.answer


def test_shortest_paths_grow_with_the_level():
    lengths = [len(get_task("graph_sp").generate(n, random.Random(0)).answer) for n in (15, 20, 25)]
    assert lengths == [4, 5, 6]


def test_options_for_an_absent_task_are_refused():
    with pytest.raises(ValueError, match="task_options"):
        DatasetSpec.from_dict({**SPEC, "task_options": {"dsa": {"balanced": False}}})


def test_slt_values_stay_in_range():
    for seed in range(50):
        puzzle = get_task("slt").generate(20, random.Random(seed))
        assert all(abs(w) <= 9 for w in puzzle.answer)


@pytest.mark.parametrize("lang", sorted(LANGUAGES))
def test_templates_match_reference_structure(lang):
    assert template_problems(lang) == []


@pytest.mark.parametrize("lang, block", [("hi", range(0x900, 0x980)), ("bn", range(0x980, 0xA00))])
def test_translations_use_only_their_own_script(lang, block):
    danda = {0x964, 0x965}  # shared by both scripts
    for key, text in flat_templates(lang).items():
        for ch in text:
            assert ord(ch) < 0x900 or ord(ch) in block or ord(ch) in danda, (key, ch)
        if not key.startswith("instructions"):
            assert any(ord(ch) in block for ch in text), key


def test_native_and_english_instructions():
    puzzle = get_task("dsa").generate(4, random.Random(0))
    assert "ONLY the final answer" in render(puzzle, "hi", instruction_lang="en")
    assert "ONLY the final answer" not in render(puzzle, "hi", instruction_lang="native")


SPEC = {"name": "t", "seed": 5, "languages": ["en", "hi", "bn"], "items_per_cell": 3,
        "tasks": {"slt": {"easy": 5, "hard": 7}, "graph_sp": {"easy": 15}}}  # fmt: skip


def test_dataset_is_reproducible_and_items_do_not_depend_on_each_other(tmp_path):
    first = write_dataset(DatasetSpec.from_dict(SPEC), tmp_path / "a")
    again = write_dataset(DatasetSpec.from_dict(SPEC), tmp_path / "b")
    assert first["items_sha256"] == again["items_sha256"]
    fewer = DatasetSpec.from_dict({**SPEC, "tasks": {"graph_sp": {"easy": 15}}})
    full = {i["item_id"]: i for i in load_dataset(tmp_path / "a")[0]}
    assert all(full[i["item_id"]] == i for i in build_items(fewer))


def test_validation_and_hash_catch_tampering(tmp_path):
    spec = DatasetSpec.from_dict(SPEC)
    items = list(build_items(spec))
    items[0]["answer"] = [0, 0]
    items[1]["prompts"]["hi"] = items[1]["prompts"]["hi"].replace(
        items[1]["puzzle"]["entities"][0], "X0000", 1
    )
    assert len(validate_items(items, spec.languages)) == 2
    write_dataset(spec, tmp_path)
    with (tmp_path / "items.jsonl").open("a") as f:
        f.write("{}\n")
    with pytest.raises(ValueError, match="hash"):
        load_dataset(tmp_path)
