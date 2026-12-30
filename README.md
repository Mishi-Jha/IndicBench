# IndicBench

**Evaluating algorithmic reasoning gaps across Indian languages.**

IndicBench gives a language model the *same* algorithmic puzzle in English, Hindi and Bengali
and measures how accuracy changes with language and difficulty. It is inspired by
[XLGoBench](https://aclanthology.org/2026.findings-emnlp.2139/) (Jain et al., Findings of
EMNLP 2026), which covers Hindi, Tamil and Telugu among Indian languages. IndicBench adds
Bengali and is an independent implementation; it uses no XLGoBench code or templates.

The methodology, pilot results and limitations are in **[report/REPORT.md](report/REPORT.md)**.
Decisions and problems are logged by date in [report/LOG.md](report/LOG.md).

> **Translation status:** the Hindi and Bengali templates were drafted by an LLM and have not
> yet been checked by native speakers. Treat any measured gap as provisional until they are.
> The review sheets are in [report/audit/](report/audit/).

**Pilot result:** with two 3B models and 36 puzzles each, no gap to English was statistically
significant. The pilot could only have detected gaps of about 30 points, and one of its three
tasks turned out to reward guessing. See the report before citing any number. That task is
fixed in the `pilot-v2` dataset, which has not been run yet. The other two can also be partly
guessed at these low levels, so `pilot-v2` needs further changes before use.

## Tasks

| Task | The model must | Complexity |
|---|---|---|
| `slt` | order shuffled ledger entries and track a merchant's wealth | transactions |
| `dsa` | follow a key sequence through rooms | rooms |
| `prdsa` | find the most probable final rooms | rooms |
| `graph_sp` | find the unique shortest chain of acquaintances | edges |
| `trank` | rank players from match results | matches |

Every puzzle is generated once, independently of language, and then rendered through
templates. Answers are JSON and are scored by exact match, without an LLM judge.

## Quick start

Python 3.10 or later.

```bash
pip install -e ".[dev]"
pytest

indicbench generate configs/dataset_pilot_v2.yaml   # -> data/pilot-v2/
indicbench validate data/pilot-v2                # re-solves every puzzle
indicbench run configs/run_pilot_v2.yaml --name my-run --limit 36   # needs Ollama and both models
indicbench analyze runs/my-run                   # -> metrics/*.csv, figures/*.png
indicbench report runs/my-run                    # puts this run's tables in the report
```

`run` can be interrupted and repeated: it skips what is done and retries request errors.
`--limit N` runs only the first N items, balanced over tasks, levels and languages.

## Models

Models are entries in a YAML file; [configs/run_full.example.yaml](configs/run_full.example.yaml)
shows each kind.

| `provider` | Use for |
|---|---|
| `ollama` | local models |
| `openai_compatible` | OpenAI, Gemini, OpenRouter, Groq, Sarvam, vLLM, llama.cpp, ... |
| `anthropic` | Claude, through the official SDK (`pip install -e ".[anthropic]"`) |
| `simulated` | testing the pipeline with a known gap; barred from the report |

API keys are read from environment variables and are never written to a run directory.
Only the `ollama` client has been used against a live server so far. The other two are tested
with stubbed responses. To add a provider, subclass `ModelClient` and decorate it with
`@provider("name")`.

## Metrics

- Accuracy with Wilson intervals, by language, task and difficulty
- Paired gap to English with a bootstrap interval, exact McNemar test and Holm correction
- XLGoBench's signed max divergence (SMD) and reciprocal divergence, plus a permutation
  p-value, for tasks tested at four or more levels
- Partial credit, and the rates of unparsed, truncated and refused answers

## Experiment tracking

Each run directory holds the resolved configuration, every raw response, and a manifest with
the dataset hash, model digests, package versions and git commit. Scores are derived from the
raw responses, so a scoring change never needs new inference. `indicbench list` shows all runs.

## Layout

```
configs/            dataset and run specifications
data/pilot-v1/      the dataset behind the reported pilot; one task is flawed
data/pilot-v2/      fixes one task; the others still have shortcuts (see the log)
report/             research report, log, figures, translation review sheets
scripts/            shortcut audit
runs/pilot-v1/      raw responses, metrics and figures behind the reported results
src/indicbench/     tasks/, templates/, models/, and the pipeline modules
tests/
```

## Adding a language

1. Copy `src/indicbench/templates/en.yaml` to `<code>.yaml` and translate the text, keeping
   every `$placeholder`.
2. Add the code to `LANGUAGES` in `render.py`, and a colour and marker in `viz.py`.
3. Run `pytest`, then `indicbench audit-sheet <code> --out report/audit/<code>.csv` and have
   native speakers complete the sheet.

## Citation

If you use the method, cite the paper that introduced it:

```bibtex
@inproceedings{jain-etal-2026-xlgobench,
  title     = "{XLG}o{B}ench: Detecting cross-lingual skill gaps with algorithmic tasks",
  author    = "Jain, Purvam and Piratla, Vihari and Jyothi, Preethi and Raju, Suvrat",
  booktitle = "Findings of the Association for Computational Linguistics: EMNLP 2026",
  year      = "2026",
  pages     = "45660--45710",
  doi       = "10.18653/2026.findings-emnlp.2139"
}
```
