# IndicBench: Evaluating Algorithmic Reasoning Gaps Across Indian Languages

*Working report. Tables between `AUTO` markers are written by `indicbench report` from the
run directory; everything else is written by hand.*

## Summary

IndicBench gives a language model the same algorithmic puzzle in English, Hindi and Bengali and
compares accuracy across languages and difficulty levels. This report describes the framework
and a first pilot with two small local models, Qwen2.5-3B and Llama-3.2-3B.

**The pilot found no statistically significant gap between English and either language.** It is
too small to rule one out: 36 puzzles per model can reliably detect only gaps of about 30
points. One of its three tasks, the state automaton, was answered at chance level and says
nothing about reasoning, and the other two could be partly guessed. A new dataset version,
`pilot-v3`, removes the shortcuts we found but has not been evaluated yet. The Hindi and Bengali templates have not yet been checked by native
speakers. The pilot shows that the framework works and what a larger run must change; it is not
evidence that these models reason equally well in all three languages.

## 1. Motivation and prior work

If a model solves a puzzle in English but fails on the same puzzle in Hindi, the cause is
language, not reasoning difficulty. Measuring that cleanly is hard when test items are
translated one by one, because translation errors and capability gaps look alike.

XLGoBench (Jain et al., 2026) avoids this with synthetic algorithmic puzzles built from a few
templates. The templates can be checked by hand, the difficulty can be scaled, and answers can
be verified exactly. The authors tested six large models on five puzzles in English and six
other languages: Arabic, Hindi, Japanese, Chinese, Tamil and Telugu. They found gaps that
appear mainly at intermediate difficulty and differ between tasks and models. For Hindi, their
signed max divergence for Gemini-3-Flash ranged from 3.5 ± 4.7 points (sequential linear
transforms) to 53.5 ± 5.3 points (state automaton).

IndicBench asks the same question with a focus on Indian languages:

1. Do models answer the same algorithmic puzzle less accurately in Hindi and Bengali than in
   English?
2. Does the gap depend on difficulty and on the type of puzzle?
3. Do Hindi and Bengali, two related languages in different scripts, behave alike?

### What is the same and what differs

| | XLGoBench | IndicBench |
|---|---|---|
| Languages | English + 6, including Hindi, Tamil, Telugu | English, Hindi, **Bengali** |
| Tasks | 5 | The same 5 ideas, implemented independently |
| Template checks | Native speakers, two per translation | **LLM draft, native review pending** |
| Items | 20 levels × 50 items | Configurable; the pilot is far smaller |
| Gap measure | SMD and RD from fitted curves | The same, plus paired gap, McNemar and permutation tests |
| Instructions | English | English by default; native as an option |
| Models tested | Six large open and proprietary models | Pilot: two local models of about 3B parameters |

## 2. Methodology

### 2.1 Tasks

| Task | Puzzle | Complexity | Scored as correct when |
|---|---|---|---|
| Sequential linear transforms (`slt`) | Reorder shuffled ledger entries, then apply *w ← a·w + b* | Transactions | Every wealth value matches |
| Discrete state automaton (`dsa`) | Follow a key sequence through rooms | Rooms, equal to the sequence length | The final room matches |
| Probabilistic automaton (`prdsa`) | Find the 2 most probable final rooms | Rooms | The set matches |
| Graph shortest path (`graph_sp`) | Find the shortest chain of acquaintances | Edges | The whole path matches |
| Tournament ranking (`trank`) | Rank players from match results | Matches | The whole ranking matches |

Every puzzle has exactly one correct answer by construction. All names are identifiers such as
`K5552`, so no language benefits from familiar names. Compared with the paper, the automata are
scaled down: two keys per room, and for `prdsa` four steps and the top 2 rooms instead of 8.

Puzzles are generated so that known shortcuts do not solve them:

- **State automaton:** answers are balanced, so the starting room and the room behind the first
  key are each right exactly as often as a random guess.
- **Tournament:** at most half of all pairs have met, and a puzzle is redrawn if reading order,
  wins, losses, or wins minus losses could give the ranking under any way of breaking ties.
- **Probabilistic automaton:** a puzzle is redrawn if any of four incomplete strategies could
  name the right rooms, such as following only the likeliest path. The probabilities of
  several paths into the same room must be added up.
- **Shortest path:** at least 15 edges, so that at least two people stand between source and
  target. The path grows by one step for every 5 further edges.
- **Linear transforms:** at least 5 transactions.

The pilot in section 4 used `pilot-v1`, which had none of these protections (section 5).

### 2.2 Equivalence across languages

A puzzle is generated once as language-independent data, including the order in which its facts
are shown. Rendering only fills in templates, so the three versions of an item share the same
facts, order, names, digits and answer. The pipeline checks this in four ways:

- each translation has the same templates and placeholders as the English file;
- each translated template contains no other Indic script;
- a second solver, written separately from the generator, reproduces every answer and confirms
  that shortest paths and rankings are unique;
- each name occurs the same number of times in every language version.

These checks cover structure. They do **not** show that a translation is natural or carries
exactly the intended meaning. That needs native speakers (section 6).

The output instructions stay in English, as in XLGoBench, so that the test does not also
measure instruction following in Hindi or Bengali. The option `instruction_lang: native`
translates them too.

### 2.3 Scoring

The last JSON object with the expected key is taken as the answer. Devanagari and Bengali
digits are accepted. An answer that cannot be parsed counts as incorrect and is also reported
separately, since a formatting failure is a different problem from a reasoning failure. Failed
requests are excluded and counted. Partial credit (share of positions that match) is secondary.

### 2.4 Statistics

- **Accuracy** has 95% Wilson intervals.
- **Gap** is English accuracy minus the other language's accuracy on the same items, so a
  positive gap means English does better. Its 95% interval comes from a bootstrap over items
  within each task and level. The exact McNemar test gives the p-value, and Holm's correction
  is applied within each table.
- **SMD** follows the paper. Accuracy is fitted by *f(c) = P(q/2, q/(2rc²))*, where *P* is the
  regularised lower incomplete gamma function, and SMD is the signed difference between the
  English and other-language curves where they are furthest apart. RD checks whether the gap
  reverses elsewhere. We add a permutation p-value, because a maximum is non-zero even without
  a real gap. These need at least four levels per task.

On simulated models with a known gap, the pipeline recovers the gap and finds none where none
was built in (`tests/test_pipeline.py`).

## 3. Architecture

```
configs/*.yaml ─► dataset.py ──► items.jsonl + manifest (seed, SHA-256, template hashes)
                   │  tasks/      generators and independent solvers
                   │  render.py   templates/{en,hi,bn}.yaml
                   ▼
                  runner.py ───► responses.jsonl + manifest (model digests, environment, git)
                   │  models/     ollama, openai_compatible, anthropic, simulated
                   ▼
                  analysis.py ─► metrics/*.csv      (scoring.py, stats.py)
                   ▼
                  viz.py, report.py ─► figures, and the tables in this report
```

- **Each item has its own seed**, derived from the master seed, task, level and index. Adding a
  task or level leaves existing items unchanged.
- **Raw responses are stored and scores are derived**, so scoring can change without inference.
- **Runs resume.** A run refuses to continue if its configuration, dataset or model weights
  have changed.
- **Items run in balanced rounds**, so a run that stops early still holds paired data.

## 4. Pilot experiment

### 4.1 Setup

<!-- AUTO:provenance -->
- Run: `pilot-v1`, started 2026-12-30T10:00:51+00:00
- Prompts answered: 216 of 1350 (0 request errors)
- Dataset: `pilot-v1`, seed 20261230, 225 items, SHA-256 `5e2b7d2442c21926…`
- Prompt mode: `direct`; instruction language: `en`
- Software: IndicBench 0.1.0, Python 3.13.9, Windows-11-10.0.26300-SP0
- Total inference time: 1.72 h
- Model `qwen2.5-3b`: digest 357c53fb659c5076, parameters 3.1B, quantization Q4_K_M, ollama_version 0.40.26
- Model `llama3.2-3b`: digest a80c4f17acd55265, parameters 3.2B, quantization Q4_K_M, ollama_version 0.40.26
<!-- /AUTO:provenance -->

The pilot tests the whole framework on real models and gives a first look at the questions
above. It uses three tasks at three levels, with answer-only prompts at temperature 0. The
models are Qwen2.5-3B and Llama-3.2-3B, both 4-bit quantised and run locally. SLT and Pr-DSA
were left out for the reasons in [LOG.md](LOG.md). The run was stopped by time, not by results.

**Coverage.** The dataset has 225 puzzles, or 1,350 prompts for two models. In the time
available, both models answered the first 36 puzzles (4 per task and level) in every language.

**Power.** With 36 paired items, English accuracy of 45% and a correlation of 0.3 between
languages on the same item, the exact McNemar test detects a true gap of 10 points 12% of the
time, 20 points 45% of the time and 30 points 87% of the time.

Chance is not negligible for the state automaton: naming a random room is right 50%, 33% and
25% of the time at the three levels. For tournament ranking, a random order is right 17%, 4%
and 0.8% of the time.

### 4.2 Accuracy by language

<!-- AUTO:accuracy_overall -->
| Model | n per language | English % [95% CI] | Hindi % [95% CI] | Bengali % [95% CI] |
|---|---|---|---|---|
| qwen2.5-3b | 36 | 33.3 [20.2, 49.7] | 30.6 [18.0, 46.9] | 27.8 [15.8, 44.0] |
| llama3.2-3b | 36 | 30.6 [18.0, 46.9] | 44.4 [29.5, 60.4] | 22.2 [11.7, 38.1] |
<!-- /AUTO:accuracy_overall -->

### 4.3 Gap to English

Judge significance by the p-values, not by whether an interval includes zero. With only 4 items
per task and level, the bootstrap intervals are somewhat too narrow: in a simulation without
any true gap, they excluded zero 8% of the time instead of 5%.

<!-- AUTO:gap_overall -->
| Model | Language | Pairs | Gap, points [95% CI] | Only English right | Only this language right | p | p (Holm) |
|---|---|---|---|---|---|---|---|
| llama3.2-3b | Bengali | 36 | +8.3 [-2.8, +19.4] | 6 | 3 | 0.508 | 1.000 |
| qwen2.5-3b | Bengali | 36 | +5.6 [-11.1, +22.2] | 7 | 5 | 0.774 | 1.000 |
| llama3.2-3b | Hindi | 36 | -13.9 [-27.8, +0.0] | 3 | 8 | 0.227 | 0.906 |
| qwen2.5-3b | Hindi | 36 | +2.8 [-11.1, +16.7] | 6 | 5 | 1.000 | 1.000 |
<!-- /AUTO:gap_overall -->

![Paired gap by task and model](figures/gap_forest.png)

*Figure 1. Paired gap to English. Points right of zero mean English did better. Bars are 95%
bootstrap intervals, which are somewhat too narrow at this sample size.*

<!-- AUTO:gap_by_task -->
| Model | Task | Language | Pairs | Gap, points [95% CI] | Only English right | Only this language right | p | p (Holm) |
|---|---|---|---|---|---|---|---|---|
| llama3.2-3b | Discrete state automaton | Bengali | 12 | -25.0 [-50.0, -8.3] | 0 | 3 | 0.250 | 1.000 |
| llama3.2-3b | Graph shortest path | Bengali | 12 | +8.3 [+0.0, +25.0] | 1 | 0 | 1.000 | 1.000 |
| llama3.2-3b | Tournament ranking | Bengali | 12 | +41.7 [+16.7, +66.7] | 5 | 0 | 0.062 | 0.750 |
| qwen2.5-3b | Discrete state automaton | Bengali | 12 | -16.7 [-41.7, +8.3] | 1 | 3 | 0.625 | 1.000 |
| qwen2.5-3b | Graph shortest path | Bengali | 12 | +8.3 [-16.7, +33.3] | 2 | 1 | 1.000 | 1.000 |
| qwen2.5-3b | Tournament ranking | Bengali | 12 | +25.0 [-8.3, +58.3] | 4 | 1 | 0.375 | 1.000 |
| llama3.2-3b | Discrete state automaton | Hindi | 12 | -25.0 [-33.3, -8.3] | 0 | 3 | 0.250 | 1.000 |
| llama3.2-3b | Graph shortest path | Hindi | 12 | -25.0 [-50.0, -8.3] | 0 | 3 | 0.250 | 1.000 |
| llama3.2-3b | Tournament ranking | Hindi | 12 | +8.3 [-25.0, +41.7] | 3 | 2 | 1.000 | 1.000 |
| qwen2.5-3b | Discrete state automaton | Hindi | 12 | -16.7 [-41.7, +8.3] | 1 | 3 | 0.625 | 1.000 |
| qwen2.5-3b | Graph shortest path | Hindi | 12 | +0.0 [-16.7, +16.7] | 1 | 1 | 1.000 | 1.000 |
| qwen2.5-3b | Tournament ranking | Hindi | 12 | +25.0 [-8.3, +58.3] | 4 | 1 | 0.375 | 1.000 |
<!-- /AUTO:gap_by_task -->

### 4.4 Difficulty

![Accuracy against complexity](figures/accuracy_curves.png)

*Figure 2. Accuracy against complexity, with 95% Wilson intervals.*

![Accuracy by difficulty and language](figures/difficulty_heatmap.png)

*Figure 3. Accuracy by difficulty label, averaged over the three tasks.*

<!-- AUTO:gap_by_difficulty -->
| Model | Difficulty | Language | Pairs | Gap, points [95% CI] | Only English right | Only this language right | p | p (Holm) |
|---|---|---|---|---|---|---|---|---|
| llama3.2-3b | easy | Bengali | 12 | +0.0 [-16.7, +16.7] | 1 | 1 | 1.000 | 1.000 |
| llama3.2-3b | hard | Bengali | 12 | -8.3 [-25.0, +16.7] | 1 | 2 | 1.000 | 1.000 |
| llama3.2-3b | medium | Bengali | 12 | +33.3 [+16.7, +50.0] | 4 | 0 | 0.125 | 1.000 |
| qwen2.5-3b | easy | Bengali | 12 | +8.3 [-16.7, +33.3] | 3 | 2 | 1.000 | 1.000 |
| qwen2.5-3b | hard | Bengali | 12 | -16.7 [-41.7, +0.0] | 0 | 2 | 0.500 | 1.000 |
| qwen2.5-3b | medium | Bengali | 12 | +25.0 [-8.3, +58.3] | 4 | 1 | 0.375 | 1.000 |
| llama3.2-3b | easy | Hindi | 12 | -25.0 [-33.3, -8.3] | 0 | 3 | 0.250 | 1.000 |
| llama3.2-3b | hard | Hindi | 12 | -8.3 [-33.3, +16.7] | 1 | 2 | 1.000 | 1.000 |
| llama3.2-3b | medium | Hindi | 12 | -8.3 [-41.7, +25.0] | 2 | 3 | 1.000 | 1.000 |
| qwen2.5-3b | easy | Hindi | 12 | +0.0 [-33.3, +33.3] | 3 | 3 | 1.000 | 1.000 |
| qwen2.5-3b | hard | Hindi | 12 | -16.7 [-41.7, +0.0] | 0 | 2 | 0.500 | 1.000 |
| qwen2.5-3b | medium | Hindi | 12 | +25.0 [+8.3, +50.0] | 3 | 0 | 0.250 | 1.000 |
<!-- /AUTO:gap_by_difficulty -->

### 4.5 Output quality and prompt length

<!-- AUTO:outputs -->
| Model | Language | Partial credit % | Unparsed % | Truncated % | Prompt tokens | Output tokens |
|---|---|---|---|---|---|---|
| qwen2.5-3b | Bengali | 43.7 | 0.0 | 0.0 | 610 | 24 |
| qwen2.5-3b | English | 46.6 | 0.0 | 0.0 | 262 | 25 |
| qwen2.5-3b | Hindi | 48.4 | 0.0 | 0.0 | 561 | 24 |
| llama3.2-3b | Bengali | 41.5 | 0.0 | 0.0 | 634 | 20 |
| llama3.2-3b | English | 47.7 | 0.0 | 0.0 | 222 | 18 |
| llama3.2-3b | Hindi | 59.4 | 0.0 | 0.0 | 343 | 18 |
<!-- /AUTO:outputs -->

![Mean prompt tokens by language](figures/token_cost.png)

*Figure 4. Mean prompt length in tokens for the same puzzles.*

### 4.6 Curve-based measures

<!-- AUTO:smd -->
_Not computed: no task was tested at four or more complexity levels._
<!-- /AUTO:smd -->

## 5. Observations

The pooled gaps come from the planned analysis. The error patterns below were examined after
seeing the results, so treat them as leads, not findings.

**No gap is significant.** Pooled gaps run from −13.9 points (Llama, Hindi; Hindi did better)
to +8.3 points (Llama, Bengali). The smallest Holm-adjusted p-value for the pooled gaps is
0.91. No comparison by task or difficulty is significant either.

**The state automaton measured a shortcut, not reasoning.** Across models and languages, 25 of
72 answers were correct, where random guessing would give 26. Qwen named the *starting* room in
all 12 Hindi and all 12 Bengali items, and in 8 of 12 English ones. The starting room was the
right answer in 6 of these 12 puzzles, so this habit alone scores 50%. That is why Qwen appears
to do *better* in Hindi and Bengali on this task. The flaw is in our design: with 2 rooms, a
walk always ended in the starting room, and with 3 rooms the first key alone gave the answer in
about two thirds of the puzzles.

**The task is fixed in `pilot-v2`.** Simply excluding walks that return to the start did not
work: with 3 rooms, the first key alone was then right in 22 of 25 puzzles. `pilot-v2` balances
the answers instead, and uses 4, 6 and 8 rooms. The table shows how often simple rules find the
right answer over 3,000 generated puzzles per level.

| Rooms | Random guess | Starting room | First key only | Last key only | First two keys only |
|---|---|---|---|---|---|
| 4 | 25% | 24% | 24% | 35% | 45% |
| 6 | 17% | 16% | 16% | 24% | 27% |
| 8 | 13% | 13% | 13% | 19% | 23% |

Some advantage remains for models that follow only part of the key sequence, mostly with 4
rooms, so scores on this task should be compared with this table and not only with chance.

**Without that task, Bengali is lowest for both models.** On the other two tasks together (24
puzzles per model), accuracy was:

| Model | English | Hindi | Bengali |
|---|---|---|---|
| Qwen2.5-3B | 33% | 21% | 17% |
| Llama-3.2-3B | 42% | 50% | 17% |

This is not a result: the split was chosen after seeing the data, and the samples are very
small. It is also weaker than it looks, for the reason below.

**The remaining tasks can be shortcut too.** `scripts/shortcut_audit.py` scores simple rules on
newly generated puzzles, without any model. At the levels used in the pilot (and in `pilot-v2`):

| Task and level | Rule that skips the reasoning | Rule is right | Random guess |
|---|---|---|---|
| Tournament, 2 matches | List players in the order they are first mentioned | 50% | 17% |
| Tournament, 4 matches | The same | 20% | 4% |
| Tournament, 7 matches | The same | 5% | 0.8% |
| Shortest path, 8 edges | Go through the source's best-connected contact | 34% | 20% |
| Shortest path, 10 edges | The same | 45% | 20% |
| Shortest path, 12 edges | The same | 51% | 20% |

Every shortest path in the pilot has exactly one person between source and target, so the three
levels differ only in the number of extra links, and this rule gets *better* at the "hard" level.

For shortest path, the random guess names any of the other five people as the one in between.
A guess that at least follows listed connections, a random walk that stops at the target, is
right about 32% of the time. The rule therefore beats that guess only at 10 and 12 edges.

In tournament ranking, the English advantage sits almost entirely in puzzles that reading order
already solves. The table pools both models. "Reading order" means listing players by first
mention, or all winners and then all losers.

| Tournament puzzles | English | Hindi | Bengali |
|---|---|---|---|
| Reading order gives the right answer | 9 of 12 | 6 of 12 | 2 of 12 |
| Reading order gives a wrong answer | 4 of 12 | 3 of 12 | 3 of 12 |

So the lower Bengali score may reflect less use of a shortcut, not weaker reasoning. The
samples are too small to decide.

**The shortcuts are removed in `pilot-v3`.** It covers all five tasks at three levels, with 25
puzzles per task and level, and asks for step-by-step answers because the puzzles are harder.
The table shows the best result of any incomplete strategy we tried, over 2,000 new puzzles per
level (1,000 for the probabilistic automaton).

| Task | Levels | Rules screened out | Best remaining strategy | It is right (easy / medium / hard) |
|---|---|---|---|---|
| Linear transforms | 5 / 7 / 10 transactions | none needed | Take entries in the listed order | 1.1% / 0.1% / 0% |
| State automaton | 6 / 8 / 10 rooms | balanced, see above | Name the most mentioned destination, or use only the first two keys | 29% / 22% / 19% |
| Probabilistic automaton | 6 / 9 / 12 rooms | four, now 0% | Track only the two likeliest rooms after each key | 31% / 29% / 24% |
| Shortest path | 15 / 20 / 25 edges | none needed | Random walk that stops at the target | 18% / 11% / 6% |
| Tournament | 9 / 12 / 16 matches | five, now 0% | none found | 0% / 0% / 0% |

A random guess among all rooms is right 17%, 13% and 10% of the time for the state automaton,
and 7%, 3% and 2% for the probabilistic one. The remaining strategies for the probabilistic
automaton and the shortest path do much of the intended work. Those for the state automaton do
not, so its scores should be read against this table. Only strategies we thought of are
covered.

**The answer format was not the obstacle.** Every answer was parsed and none was cut off, so
the wrong answers are wrong in content. In tournament ranking, some answers did not list each
player exactly once. This happened most in Bengali (5 of 12 for Qwen, 2 of 12 for Llama) and
hardly at all in English (1 of 12 and 0 of 12).

**Language changes the answer even when accuracy is similar.** A model gave the same answer to
the same puzzle in two languages only 28% to 50% of the time. Similar accuracy therefore does
not mean similar behaviour.

**Prompt length differs by language and tokenizer.** Bengali prompts took 2.3 times as many
tokens as English for Qwen and 2.9 times for Llama. Hindi took 2.1 and 1.5 times as many.
Llama handles Hindi more compactly than Bengali and also did better in Hindi, but two models
cannot show that one causes the other.

## 6. Limitations

1. **Translations are not validated.** An LLM drafted the Hindi and Bengali templates and no
   native speaker has reviewed them. Awkward or ambiguous wording could create or hide a gap.
   One case to check: the Bengali match result, "$winner $loser-কে হারিয়েছেন", puts the two
   names side by side, while Hindi separates them with "ने".
2. **The pilot is small.** It has 4 items per task, level and language. See the power figures in
   section 4.1. A gap that is not significant here has not been shown to be absent.
3. **One task did not work.** In `pilot-v1`, the state automaton rewards naming the starting room
   (section 5). The corrected version has not been run on any model.
4. **All pilot tasks can be partly guessed.** See the shortcut tables in section 5. `pilot-v3`
   removes the shortcuts we found, but its difficulty has not been calibrated and it has not
   been evaluated.
5. **Two small, quantised models.** The results say nothing about larger models or about models
   trained for Indian languages, such as Sarvam's.
6. **Answer-only prompts.** The models had to answer without written reasoning, which favours
   guessing and shortcuts. Results with step-by-step reasoning may differ.
7. **Narrow difficulty range.** Three low levels per task are too few for the SMD analysis, and
   the easy/medium/hard labels are relative to this pilot only.
8. **English instructions.** Hindi and Bengali prompts are mixed-language, so the pilot does not
   measure fully native use.
9. **Synthetic tasks.** As the XLGoBench authors note, a gap here is sufficient evidence of a
   cross-lingual gap, but its absence is not evidence of equal ability on real tasks.
10. **Length and language are confounded.** Hindi and Bengali prompts use more tokens, so the
   pilot cannot separate the effect of language from that of longer input.

## 7. Next steps

1. Choose stronger models for `pilot-v3`, calibrate its levels on English, then run it. In a
   live check with one separate puzzle per task at the easy level, in all three languages,
   Qwen2.5-3B got 1 of 15 answers right. A model that close to zero cannot show a gap.
2. Have two native speakers per language complete the [review sheets](audit/).
3. Run `configs/dataset_full.yaml` (five tasks, six levels, 50 items per cell, step-by-step
   reasoning) on larger models, after calibrating the levels on English.
4. Compare English and native instructions, and answer-only and step-by-step prompts.
5. Back-translate the templates and rerun them in English, as the paper does, to test whether
   wording alone changes accuracy.
6. Add Tamil and Telugu to allow a direct comparison with the paper.

## 8. Reproducing this report

```bash
pip install -e .
ollama pull qwen2.5:3b && ollama pull llama3.2
indicbench generate configs/dataset_pilot.yaml   # the hash must match section 4.1
indicbench run configs/run_pilot.yaml --name my-run --limit 36
indicbench report runs/my-run
```

The committed responses in `runs/pilot-v1/` reproduce every table without a model:
`indicbench report runs/pilot-v1`. New inference may differ slightly between machines and
Ollama versions, even at temperature 0.

## References

- Purvam Jain, Vihari Piratla, Preethi Jyothi and Suvrat Raju. 2026. *XLGoBench: Detecting
  cross-lingual skill gaps with algorithmic tasks.* Findings of EMNLP 2026, pages 45660–45710.
  <https://aclanthology.org/2026.findings-emnlp.2139/>
- Suvrat Raju and Praneeth Netrapalli. 2026. *A model of errors in transformers.* ICML 2026.
  Source of the accuracy curve, cited through XLGoBench.
