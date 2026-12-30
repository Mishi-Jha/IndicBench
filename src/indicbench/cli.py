"""Command line entry point: `indicbench <command>`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml


def _yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _generate(args: argparse.Namespace) -> None:
    from .dataset import DatasetSpec, write_dataset

    spec = DatasetSpec.from_dict(_yaml(args.config))
    manifest = write_dataset(spec, args.out / spec.name)
    print(f"{args.out / spec.name}: {manifest['n_items']} items, {manifest['n_prompts']} prompts")
    print(f"sha256 {manifest['items_sha256']}")


def _validate(args: argparse.Namespace) -> int:
    from .dataset import load_dataset, validate_items

    items, manifest = load_dataset(args.dataset)
    problems = validate_items(items, manifest["spec"]["languages"])
    print("\n".join(problems) or f"ok: {len(items)} items re-solved and aligned across languages")
    for lang, info in manifest["templates"].items():
        print(f"  {lang}: translation status = {info['validation_status']}")
    return 1 if problems else 0


def _run(args: argparse.Namespace) -> int:
    from .runner import run_experiment

    config = _yaml(args.config)
    counts = run_experiment(config, args.runs / (args.name or config["name"]), args.limit)
    print(f"finished: {counts['new']} new responses, {counts['errors']} errors")
    return 1 if counts["errors"] else 0


def _analyze(args: argparse.Namespace) -> None:
    from .analysis import analyze
    from .viz import make_figures

    tables = analyze(args.run)
    make_figures(tables, args.run / "figures")
    for name in ("accuracy_overall", "gap_overall"):
        print(f"\n{name}\n{tables[name].round(3).to_string(index=False)}")
    print(f"\nwrote {args.run / 'metrics'} and {args.run / 'figures'}")


def _report(args: argparse.Namespace) -> None:
    from .report import update_report

    update_report(args.run, args.report)
    print(f"updated {args.report}")


def _list(args: argparse.Namespace) -> None:
    import json

    for path in sorted(args.runs.glob("*/manifest.json")):
        m = json.loads(path.read_text(encoding="utf-8"))
        done = sum(s["new"] - s["errors"] for s in m["sessions"])
        total = m["dataset"]["n_prompts"] * len(m["models"])
        print(f"{path.parent.name}  {m['started']}  {done}/{total}  {', '.join(m['models'])}")


def _audit(args: argparse.Namespace) -> None:
    from .dataset import write_audit_sheet

    count = write_audit_sheet(args.lang, args.out)
    print(f"wrote {count} templates to {args.out}")


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")  # Indic text on Windows consoles
    parser = argparse.ArgumentParser(prog="indicbench", description=__doc__)
    commands = parser.add_subparsers(required=True, metavar="command")

    def add(name, function, text):
        command = commands.add_parser(name, help=text)
        command.set_defaults(function=function)
        return command

    c = add("generate", _generate, "build a dataset from a YAML specification")
    c.add_argument("config", type=Path)
    c.add_argument("--out", type=Path, default=Path("data"))
    c = add("validate", _validate, "re-solve a dataset and check that languages align")
    c.add_argument("dataset", type=Path)
    c = add("run", _run, "evaluate models; run again with the same name to resume")
    c.add_argument("config", type=Path)
    c.add_argument("--name")
    c.add_argument("--limit", type=int, help="only the first N items")
    c.add_argument("--runs", type=Path, default=Path("runs"))
    c = add("analyze", _analyze, "compute metrics and figures for a run")
    c.add_argument("run", type=Path)
    c = add("report", _report, "refresh the measured tables in the research report")
    c.add_argument("run", type=Path)
    c.add_argument("--report", type=Path, default=Path("report/REPORT.md"))
    c = add("list", _list, "list tracked runs")
    c.add_argument("--runs", type=Path, default=Path("runs"))
    c = add("audit-sheet", _audit, "export a translation review sheet for native speakers")
    c.add_argument("lang")
    c.add_argument("--out", type=Path, required=True)

    args = parser.parse_args(argv)
    return args.function(args) or 0


if __name__ == "__main__":
    sys.exit(main())
