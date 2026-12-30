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
