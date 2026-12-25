# Tuning a localization filter on withheld measurements

A case study with a cheap GPS. [Read the paper](https://github.com/arturmiller/undrift/releases/download/papers/withheld-tuning.pdf) (11 pages, draft of December 2026, not
submitted).

**The question.** The noise settings of a filter are usually chosen by how well it predicts the next
measurement. Is it better to withhold a sensor for 30 seconds and see how well the filter predicts
what it would have measured?

**The answer.** On nine drives of a Segway yes, moderately: the error is 25 % smaller on average, and
the filter states its uncertainty more honestly. Withholding does not repair a filter that lacks a
state for errors that last.

## Follow the numbers without running anything

`results/` holds the outcome of every run as JSON: the settings that were found, the score of each
step of the search in `log`, and the errors on each drive.

| Key | Meaning |
|---|---|
| `rms_fix` | horizontal error in metres (RMS) at the times of the GPS fixes, used in the tables |
| `rms_all` | the same for the whole drive, including times without GPS |
| `p50`, `p95` | median and 95 % of the error at the fixes |
| `nees` | squared error relative to the stated uncertainty, 1 is ideal |
| `gps` | error of the GPS alone |
| `events` | how often a sensor was ignored or followed |

`report.py` turns these files into all tables, figures and nearly all numbers in the text. They end
up in `generated/`.

## Repeat it

You need [uv](https://docs.astral.sh/uv/), and pdflatex for the figures and the PDF. In the folder of
the repository:

| Step | Command | Output | Time on two cores |
|---|---|---|---|
| 1 | `uv run papers/withheld-tuning/scalar_models.py` | `scalar_models.json`, Section 5 | seconds |
| 2 | `uv run papers/withheld-tuning/gps_errors.py` | `gps_errors.json`, Table 1 | 1 minute |
| 3 | `uv run papers/withheld-tuning/imu_lag.py` | the lag of the IMU, Section 6.2 | seconds |
| 4 | `uv run papers/withheld-tuning/experiments.py --results new` | all other results | 4 to 5 hours |
| 5 | `uv run papers/withheld-tuning/report.py` | `generated/` | 1 minute |
| 6 | `cd papers/withheld-tuning && latexmk -pdf paper` | `paper.pdf` | seconds |

Step 2 downloads the nine drives, about 100 MB each, to `~/.cache/undrift/nclt`. Step 4 skips results
that are already in the folder given with `--results`. For a single one, name it, for example
`experiments.py withheld30 --results new`, about 25 minutes:

| Name | Criterion | Tuned on |
|---|---|---|
| `defaults`, `hand` | none | |
| `withheld30`, `withheld10`, `withheld60` | sensors withheld for that many seconds | 2013-01-10 |
| `next` | same score, but for the next measurement | 2013-01-10 |
| `likelihood` | Gaussian likelihood of the innovations | 2013-01-10 |
| `nis` | normalized innovation squared | 2013-01-10 |
| `withheld30_<day>`, `next_<day>` | as above | that day |

Nothing in the experiments is random, so the settings and errors should be the same up to rounding.
The results in this folder were made with the code of commit `f71c872`. Later versions of undrift
may give other numbers.

Checked so far: with the scripts in this folder, `withheld30` and `next` were repeated from the start, on
the same computer. The settings and all errors came out identical. Steps 1 to 3, 5 and 6 were repeated as well. The other
runs come from an earlier version of `experiments.py` with the same calculations.

## What to keep in mind

- **One robot, one place, one GPS.** Nothing here shows that the result holds for others.
- undrift was developed on some of these drives. Only 2012-08-04 and 2013-02-23 were new, see
  Section 7 of the paper.
- The numbers of FusionCore and robot_localization in Section 6.4 are copied from the
  [FusionCore paper](https://arxiv.org/abs/2605.25239) and not strictly comparable.
- Code and text were written largely by the AI model Claude in dialogue with the author, who has not
  yet verified everything independently.

## Data

The [NCLT dataset](https://robots.engin.umich.edu/nclt/) of the University of Michigan (Carlevaris-Bianco,
Ushani and Eustice, 2016) is published under the Open Database License. It is not part of this
repository. The files in `results/` are derived from it.
