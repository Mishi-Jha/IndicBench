"""End to end on simulated models, plus the HTTP clients against stubbed transports."""

import json
from types import SimpleNamespace

import httpx
import pytest

from indicbench import runner
from indicbench.analysis import analyze, score_run
from indicbench.dataset import DatasetSpec, write_audit_sheet, write_dataset
from indicbench.models import ModelError, build_model
from indicbench.report import fill_markers, update_report
from indicbench.runner import run_experiment
from indicbench.viz import make_figures


@pytest.fixture
def config(tmp_path):
    spec = {
        "name": "d",
        "seed": 1,
        "languages": ["en", "hi", "bn"],
        "items_per_cell": 40,
        "task_options": {"slt": {"allow_short": True}},
        "tasks": {"slt": {"easy": 2, "medium": 4, "hard": 7, "expert": 11}},
    }
    write_dataset(DatasetSpec.from_dict(spec), tmp_path / "d")
    model = {"provider": "simulated", "name": "sim", "model": "sim"}
    return {
        "name": "r",
        "dataset": str(tmp_path / "d"),
        "concurrency": 4,
        "models": [{**model, "r": {"en": 0.01, "hi": 0.06, "bn": 0.01}}],
    }


def test_known_gap_is_recovered_end_to_end(config, tmp_path):
    run = tmp_path / "r"
    assert run_experiment(config, run) == {"new": 480, "errors": 0}
    tables = analyze(run)
    gap = tables["gap_overall"].set_index("lang")
    assert gap.gap["hi"] > 0.15 and gap.p_holm["hi"] < 0.01
    assert abs(gap.gap["bn"]) < 0.1
    smd = tables["smd"].set_index("lang")
    assert smd.smd["hi"] > 0.25 and smd.smd_p["hi"] < 0.05
    assert make_figures(tables, tmp_path / "fig")
    with pytest.raises(ValueError, match="simulated"):
        update_report(run, tmp_path / "REPORT.md")


def test_resume_retries_errors_and_ignores_a_torn_line(config, tmp_path, monkeypatch):
    run = tmp_path / "r"
    run_experiment(config, run, limit=2)
    log = run / "responses.jsonl"
    lines = log.read_text(encoding="utf-8").splitlines()
    broken = json.loads(lines[-1]) | {"error": "boom", "text": ""}
    log.write_text("\n".join([*lines[:-1], json.dumps(broken)]) + "\n", encoding="utf-8")
    scores = score_run(run)
    assert (scores.outcome == "error").sum() == 1 and scores.correct.isna().sum() == 1
    assert run_experiment(config, run, limit=2)["new"] == 1
    assert (score_run(run).outcome != "error").all()
    with log.open("a", encoding="utf-8") as f:
        f.write('{"model": "si')
    assert len(runner.read_jsonl(log)) == 7


def test_resume_after_torn_line_keeps_new_records(config, tmp_path):
    run = tmp_path / "r"
    run_experiment(config, run, limit=1)
    with (run / "responses.jsonl").open("a", encoding="utf-8") as f:
        f.write('{"model": "si')
    run_experiment(config, run, limit=2)
    assert len(score_run(run)) == 6


def test_changed_config_is_refused(config, tmp_path):
    run_experiment(config, tmp_path / "r", limit=1)
    with pytest.raises(ValueError, match="another config"):
        run_experiment({**config, "concurrency": 1}, tmp_path / "r")


def _reply(status, body):
    return httpx.Response(status, json=body, request=httpx.Request("POST", "http://x"))


def test_openai_compatible_client(monkeypatch):
    sent = []
    replies = [
        _reply(503, {}),
        _reply(
            200,
            {
                "choices": [{"message": {"content": "hi"}, "finish_reason": "length"}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1},
            },
        ),
    ]

    def post(url, json, headers, timeout):
        sent.append((url, json, headers))
        return replies.pop(0)

    monkeypatch.setattr("indicbench.models.base.httpx.post", post)
    monkeypatch.setattr("indicbench.models.base.time.sleep", lambda s: None)
    monkeypatch.setenv("K", "secret")
    client = build_model(
        {"provider": "openai_compatible", "model": "m", "base_url": "http://x/v1/",
         "api_key_env": "K", "extra_body": {"reasoning_effort": "low"}}
    )  # fmt: skip
    result = client.generate("p")
    assert (result.text, result.finish, result.prompt_tokens) == ("hi", "length", 3)
    url, body, headers = sent[-1]
    assert url == "http://x/v1/chat/completions" and headers["Authorization"] == "Bearer secret"
    assert body["reasoning_effort"] == "low" and "temperature" not in body


def test_missing_key_and_client_errors_are_model_errors(monkeypatch):
    client = build_model(
        {"provider": "openai_compatible", "model": "m", "base_url": "http://x", "api_key_env": "NO"}
    )
    monkeypatch.delenv("NO", raising=False)
    with pytest.raises(ModelError, match="NO"):
        client.generate("p")
    monkeypatch.setenv("NO", "k")
    monkeypatch.setattr("indicbench.models.base.httpx.post", lambda *a, **k: _reply(401, {}))
    with pytest.raises(ModelError, match="401"):
        client.generate("p")


def test_ollama_overflow_is_an_error_not_a_wrong_answer(monkeypatch):
    body = {"message": {"content": "{}"}, "prompt_eval_count": 990, "done_reason": "stop"}
    monkeypatch.setattr("indicbench.models.base.httpx.post", lambda *a, **k: _reply(200, body))
    client = build_model({"provider": "ollama", "model": "m", "num_ctx": 1000, "max_tokens": 100})
    with pytest.raises(ModelError, match="over the limit"):
        client.generate("p")


def test_anthropic_client_request_and_refusal(monkeypatch):
    pytest.importorskip("anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    client = build_model({"provider": "anthropic", "model": "claude-opus-5-6", "effort": "low"})
    sent = {}
    message = SimpleNamespace(
        content=[SimpleNamespace(type="thinking"), SimpleNamespace(type="text", text="x")],
        stop_reason="refusal",
        usage=SimpleNamespace(input_tokens=5, output_tokens=2),
    )

    class Stream:
        def __enter__(self):
            return SimpleNamespace(get_final_message=lambda: message)

        def __exit__(self, *exc):
            return False

    def stream(**kwargs):
        sent.update(kwargs)
        return Stream()

    monkeypatch.setattr(client._client.messages, "stream", stream)
    result = client.generate("p")
    assert (result.text, result.finish) == ("x", "refusal")
    assert sent["output_config"] == {"effort": "low"} and "temperature" not in sent


def test_unknown_provider():
    with pytest.raises(ValueError, match="unknown provider"):
        build_model({"provider": "nope", "model": "m"})


def test_report_markers():
    text = "a <!-- AUTO:x -->\nold\n<!-- /AUTO:x --> b"
    assert "new" in fill_markers(text, {"x": "new"}) and "old" not in fill_markers(text, {"x": "n"})
    with pytest.raises(ValueError, match="closed"):
        fill_markers("<!-- AUTO:x -->", {"x": "new"})


def test_audit_sheet(tmp_path):
    assert write_audit_sheet("bn", tmp_path / "bn.csv") > 20
    assert "ব্যবসায়ী" in (tmp_path / "bn.csv").read_text(encoding="utf-8-sig")
