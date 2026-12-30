# Research log

Decisions, problems and dead ends, in order. Add new entries at the bottom.

## 2026-12-30: design

- Read XLGoBench (Jain et al., Findings of EMNLP 2026). Kept: language-independent puzzles,
  template rendering, alphanumeric names, JSON answers with exact match, English output
  instructions, seeds shared across languages, and the SMD and RD measures.
- Bengali is not among the paper's languages (Arabic, Hindi, Japanese, Chinese, Tamil,
  Telugu), so it is the main addition here.
- Added paired tests. Every item exists in all languages, so McNemar's test and a paired
  bootstrap apply. They also work at small samples, where a curve fit does not.
- Added a permutation p-value for SMD. SMD is a maximum absolute difference, so noise alone
  makes it non-zero.
- The paper does not state the key-sequence length for DSA in the sections used here. We
  set it equal to the number of rooms.
- Unparsed answers are scored as incorrect but counted separately. Failed requests are not
  scored at all.

## 2026-12-30: problems found while building

- **Resume bug.** After a killed run, the next record was appended to the half-written last
  line and corrupted the log. Found by a test. The torn line is now removed first.
- **Exponential verifier.** The shortest-path checker listed every path and never finished on
  160-edge graphs. Replaced by breadth-first search with path counts.
- **Slow curve fits.** Iterative fitting made the SMD resampling take minutes. Replaced by a
  lookup in a grid of 9,600 candidate curves.
- **Silent prompt truncation.** Ollama can drop the start of a prompt that exceeds the
  context window. Indic prompts are longer, so this would look like a language gap. The
  client now reports it as an error.

## 2026-12-30: choosing the pilot

- Hardware: laptop CPU (Core Ultra 5 125H), 15 GB of memory, no discrete GPU. Models of about
  3B parameters fit. The integrated GPU was slower than the CPU (about 7 against 16 tokens/s).
- Step-by-step prompts would allow roughly 140 prompts an hour, so the pilot uses
  answer-only prompts.
- Calibration used a separate seed (999) and was very small: one to three items per level,
  Qwen2.5-3B only. It was meant to use English alone; an earlier, broader attempt also
  produced some Hindi and Bengali answers before it was stopped.
- SLT was dropped from the pilot: every calibration answer was wrong, even with one
  transaction. A task at zero cannot show a gap. Pr-DSA was dropped because its prompts are
  about four times as long as those for tournament ranking.
- The stopping rule is wall-clock time, not results. Items run in balanced rounds, and both
  models finish each block before the next begins.

## 2026-12-30: pilot results

- The run stopped at the first checkpoint after its 90-minute limit, with 216 responses and no
  request errors: 36 puzzles per model in all three languages. It was slower than planned
  because the machine was shared with another workload.
- No significant gap. The largest pooled difference favours Hindi (Llama, 13.9 points).
- **Design flaw found.** Qwen almost always answers the state automaton with the starting room,
  which is correct in 6 of the 12 puzzles used. The task scores at chance level overall. The
  pilot is reported as run, and the generator is unchanged so that the dataset still matches
  its hash. The fix belongs in the next dataset version and must come before the full run.
- A simulation showed that the bootstrap intervals are slightly too narrow with 4 items per
  cell (8% false alarms instead of 5%). The report tells readers to rely on the p-values.
- More items were not added after seeing the null result, in keeping with the stopping rule.

## 2026-12-30: state automaton fixed, dataset pilot-v2

- The flaw was worse than first described. With 2 rooms and 2 keys, a walk always returns to
  the starting room, so that level had one constant answer.
- First attempt: reject walks that end in the starting room. Rejected after measuring it. With
  3 rooms, the first key alone was then right in 22 of 25 puzzles, and a model could also gain
  by ruling out one room.
- Second attempt: balance the answers, so that the starting room and the first-step room are
  each right with probability 1/n. This works, but with 3 rooms the last key alone was still
  right 63% of the time, so the minimum is now 4 rooms.
- `pilot-v2` uses 4, 6 and 8 rooms. Its graph and tournament items are identical to pilot-v1.
- pilot-v1 still regenerates byte for byte, through the option `balanced: false`. Its results
  stand as reported.
- Lesson: score simple guessing rules on every new task before running models on it. This has
  been done only for the state automaton so far.

## 2026-12-30: shortcut audit of the other four tasks

Rules that skip the intended reasoning were scored on new puzzles with
`scripts/shortcut_audit.py`, at the pilot levels and those of `dataset_full.yaml`.

- **Tournament ranking: flawed at low levels.** Reading order is right in 50% of puzzles with 2
  matches. Ranking by wins minus losses is right in 100%, 49% and 55% of puzzles with 6, 12 and
  25 matches, because almost every pair has played. No rule works from 50 matches.
- **Shortest path: flawed below 15 edges.** Every answer has one intermediate person, and the
  source's best-connected contact is right 34% to 51% of the time. At 15 edges the best rule
  scores 12%, at 20 edges 1%, and at 25 or more edges none works.
- **Probabilistic automaton: weak at every level.** Following only the likeliest path and
  naming both final exits is right in 63% (4 rooms) to 37% (20 and 30 rooms) of puzzles. That
  still takes real path following, but not the comparison of probabilities the task is meant to
  test. The fixed three-step sequence is the cause. This task has not been run on any model.
- **Linear transforms: sound from 5 transactions.** Taking entries in the listed order is right
  100%, 51% and 16% of the time with 1, 2 and 3 transactions, and about 1% with 5.
- In the pilot, the English advantage in tournament ranking is concentrated in puzzles that
  reading order solves. The report now says so.
- Generators and datasets are unchanged. The next version should fix these points together.

## 2026-12-30: dataset pilot-v3

- **Tournament.** Fewer matches per player (at most half of all pairs meet), and puzzles are
  redrawn if reading order or a win/loss count could give the ranking under any tie-break. The
  minimum is 9 matches, because with 6 matches only 2 distinct tournaments survive.
- **Probabilistic automaton.** A longer sequence was not enough: with 4 keys and no screening,
  the ends of the two likeliest paths were still right about 75% of the time. Puzzles are now
  redrawn if any of four incomplete strategies could solve them.
- **Bug caught by a test.** The first version compared one answer per strategy, before the
  facts were shuffled. Ties then broke differently afterwards, and some guessable puzzles got
  through. Both screens now reject a puzzle if any tie-break would succeed.
- **Shortest path.** The minimum is 15 edges; no screening was needed. A random walk that stops at
  the target is right 18% of the time there, more often than the walk through well-connected
  contacts (12%). The same baseline is about 32% at the old levels, so the earlier audit
  overstated that rule at 8 edges.
- **Linear transforms.** The minimum is 5 transactions.
- **State automaton.** The generator is unchanged, but the levels rise from 4, 6 and 8 rooms to
  6, 8 and 10, because using only two keys was right 45% of the time with 4 rooms.
- Step-by-step prompts replace answer-only prompts, since the puzzles are harder.
- `pilot-v1` and `pilot-v2` still regenerate byte for byte through options in their
  configurations. `dataset_full.yaml` was moved to levels the new generators accept.
- **Live check.** Qwen2.5-3B answered one puzzle per task at the easy level in all three
  languages (separate seed 999, not part of the dataset). It got 1 of 15 right. 14 answers were
  parsed; one listed paths until it hit the 2,048-token limit. The pipeline works, but this
  model is too weak for `pilot-v3`. This is far too little data to compare languages.
