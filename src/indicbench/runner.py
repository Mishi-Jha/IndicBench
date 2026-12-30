"""Run models over a dataset, with resumable logs and a full provenance record.

Layout of a run directory:
    config.yaml       the resolved experiment configuration
    manifest.json     dataset hash, model fingerprints, environment, git state, timings
    responses.jsonl   one raw response per (model, item, language); append only
Scores are not stored here. `analysis.py` derives them, so scoring can change later
without calling any model again.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import yaml

from . import __version__
from .dataset import load_dataset
from .models import ModelError, build_model


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _git_state(root: Path) -> dict:
    def git(*args: str) -> str | None:
        try:
            done = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)
        except OSError:
            return None
        return done.stdout.strip() if done.returncode == 0 else None

    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def _environment() -> dict:
    packages = {}
    for name in ("numpy", "scipy", "pandas", "matplotlib", "httpx", "anthropic"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            pass
    return {
        "indicbench": __version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": packages,
    }


def read_jsonl(path: Path) -> list[dict]:
    """Read a log. A half-written last line, left by a killed run, is ignored."""
    if not path.exists():
        return []
    records = []
    lines = path.read_text(encoding="utf-8").splitlines()
    for number, line in enumerate(lines, 1):
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            if number != len(lines):
                raise ValueError(f"{path}:{number} is corrupt") from None
    return records


def drop_torn_line(path: Path) -> None:
    """Cut a half-written last line, so that new records are not appended to it."""
    if path.exists():
        data = path.read_bytes()
        if data and not data.endswith(b"\n"):
            path.write_bytes(data[: data.rfind(b"\n") + 1])


def latest_responses(run_dir: Path) -> dict[tuple[str, str, str], dict]:
    """Last record for each (model, item, language), so a retried error is superseded."""
    return {
        (r["model"], r["item_id"], r["lang"]): r for r in read_jsonl(run_dir / "responses.jsonl")
    }


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run_experiment(config: dict, run_dir: Path, limit: int | None = None) -> dict:
    """Evaluate every model. Running again on the same directory resumes it."""
    dataset_dir = Path(config["dataset"])
    items, dataset_manifest = load_dataset(dataset_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    config_path, manifest_path = run_dir / "config.yaml", run_dir / "manifest.json"

    if config_path.exists():
        if yaml.safe_load(config_path.read_text(encoding="utf-8")) != config:
            raise ValueError(f"{run_dir} was started with another config; use a new run name")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["dataset"]["items_sha256"] != dataset_manifest["items_sha256"]:
            raise ValueError(f"the dataset changed since {run_dir} started; use a new run name")
    else:
        config_path.write_text(
            yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
        manifest = {
            "started": _now(),
            "dataset": {"path": dataset_dir.as_posix(), **dataset_manifest},
            "environment": _environment(),
            "git": _git_state(Path.cwd()),
            "models": {},
            "sessions": [],
        }

    # Round-robin over cells, with the languages of an item side by side. An interrupted
    # run then still holds balanced, paired data.
    items.sort(key=lambda item: item["item_id"].rsplit("-", 1)[1])
    if limit is not None:
        items = items[:limit]
    drop_torn_line(run_dir / "responses.jsonl")
    done = {k for k, r in latest_responses(run_dir).items() if not r["error"]}
    lock, session_start = threading.Lock(), time.time()
    counts = {"new": 0, "errors": 0}

    with (run_dir / "responses.jsonl").open("a", encoding="utf-8", newline="\n") as log:
        for model_config in config["models"]:
            client = build_model(model_config)
            fingerprint = client.fingerprint()
            known = manifest["models"].setdefault(client.name, fingerprint)
            if known != fingerprint:
                raise ValueError(f"{client.name} changed since this run started: {fingerprint}")
            _write_json(manifest_path, manifest)
            jobs = [
                (item, lang)
                for item in items
                for lang in item["prompts"]
                if (client.name, item["item_id"], lang) not in done
            ]
            print(f"{client.name}: {len(jobs)} prompts to run", flush=True)

            def work(job: tuple[dict, str], client=client, total=len(jobs)) -> None:
                item, lang = job
                started = time.perf_counter()
                record = {"model": client.name, "item_id": item["item_id"], "lang": lang}
                try:
                    result = client.generate(item["prompts"][lang], item, lang)
                    record |= {
                        "text": result.text,
                        "finish": result.finish,
                        "prompt_tokens": result.prompt_tokens,
                        "output_tokens": result.output_tokens,
                        "error": None,
                    }
                except ModelError as error:
                    record |= {"text": "", "finish": "error", "error": str(error)}
                record |= {"latency_s": round(time.perf_counter() - started, 3), "at": _now()}
                with lock:
                    log.write(json.dumps(record, ensure_ascii=False) + "\n")
                    log.flush()
                    counts["new"] += 1
                    counts["errors"] += record["error"] is not None
                    if counts["new"] % 50 == 0:
                        elapsed = time.time() - session_start
                        print(
                            f"  {counts['new']} done, {counts['errors']} errors, "
                            f"{elapsed / counts['new']:.1f}s per prompt",
                            flush=True,
                        )

            with ThreadPoolExecutor(config.get("concurrency", 1)) as pool:
                list(pool.map(work, jobs))

    seconds = round(time.time() - session_start, 1)
    manifest["sessions"].append({"finished": _now(), "seconds": seconds, **counts})
    _write_json(manifest_path, manifest)
    return counts
