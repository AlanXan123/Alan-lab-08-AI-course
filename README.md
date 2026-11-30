# ShopLearn

[![Tests](https://github.com/AlanXan123/Alan-lab-08-AI-course/actions/workflows/tests.yml/badge.svg)](https://github.com/AlanXan123/Alan-lab-08-AI-course/actions/workflows/tests.yml)

A Python command-line program for the synthetic inventory shop from Lab 07. Train a Q-learning policy, save its complete state, continue in a later process, evaluate its greedy policy, or compare all three supplied routes. The discount factor is fixed at 0.95.

## Setup from a fresh clone

Use Python 3.12 and git. No API key or GPU is needed. Run commands from the repository root.

```text
git clone https://github.com/AlanXan123/Alan-lab-08-AI-course.git
cd Alan-lab-08-AI-course
python -m venv .venv
```

Activate the environment in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or in macOS/Linux shells:

```sh
. .venv/bin/activate
```

Then install the pinned dependency and run the tests:

```text
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m shoplearn --help
```

If PowerShell blocks activation, use `.\.venv\Scripts\python.exe` instead of `python` for every command; activation is optional. On systems where Python 3.12 is named `python3.12`, use that executable to create the environment.

## Train and resume

```text
python -m shoplearn train --fee 200 --days 57 --seed 7 --out example.checkpoint.json
python -m shoplearn train --fee 200 --days 300 --seed 7 --resume example.checkpoint.json --out example.checkpoint.json
python -m shoplearn evaluate example.checkpoint.json
```

`--days` counts new days in this invocation. The second command continues for 300 additional days, for a total of 357; it never replays the first session. A checkpoint may be replaced in place or written to a different output path. The parent output directory must already exist.

The complete training interface is:

```text
python -m shoplearn train --fee F --days N --seed S --out FILE [--resume FILE] [--alpha A] [--half-life H] [--epsilon E]
```

| Argument | Allowed values | Default |
| --- | --- | --- |
| `--fee` | Integer >= 0 | Required, including on resume |
| `--days` | Integer >= 1 | Required; new days only |
| `--seed` | Integer >= 0 | Required, including on resume |
| `--out` | Checkpoint path | Required |
| `--resume` | Existing checkpoint path | Start a new run if omitted |
| `--alpha` | Finite number in (0, 1] | 0.5 for a new run |
| `--half-life` | Positive number, including `inf` | 50 for a new run |
| `--epsilon` | Finite number in [0, 1] | 0.2 for a new run |

On resume, omitted learning settings come from the checkpoint. Explicit settings, the fee and seed must match the saved values. `--half-life inf` keeps the step size constant. Other runs use `alpha / (1 + visits / half_life)` with the pre-update visit count, matching the supplied driver.

Training prints one JSON object with the checkpoint path, total days, fee and seed.

## Verify exact continuation

Train the same total number of days in one session:

```text
python -m shoplearn train --fee 200 --days 357 --seed 7 --out full.checkpoint.json
python -m shoplearn evaluate full.checkpoint.json
```

Both example evaluations printed this object on the local Python 3.12 run:

```json
{"days_trained": 357, "fee": 200, "seed": 7, "score": 5194.236375630539, "optimum": 6065.478214693592, "regret": 871.2418390630528, "policy": [6, 1, 0, 3, 0, 0, 0, 0, 0, 0, 0], "q_sha256": "56a770287ee4cacef33fb9c98f6669e6fce94a412c38b8822e88e989898a871b"}
```

The hash covers the complete Q table, including illegal entries, using contiguous little-endian float64 bytes. Matching policies alone would not establish matching tables. Regression tests also compare the complete checkpoint state and verify continuation in separate processes. Repeatability assumes the same program, pinned dependency and compatible Python environment; checkpoint migration across future versions is not promised.

## Evaluate

```text
python -m shoplearn evaluate FILE
```

Standard output contains exactly one JSON object with `days_trained`, `fee`, `seed`, `score`, `optimum`, `regret`, `policy` and `q_sha256`. The policy lists the order for each stock level; ties choose the smaller legal order. `score` is exact expected discounted return from the supplied initial stock in the continuing shop, not daily profit. `optimum` comes from value iteration with the carried-over Bellman backup. `regret` is optimum minus score.

## Compare

```text
python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```

The general interface is `python -m shoplearn compare --fee F --days N --n-seeds K`. Fee is a nonnegative integer, days a positive integer and the seed count an integer at least 2. Q-learning gets N days and seeds 0 through K-1; the sweep retains the supplied default. Standard output is one JSON object with `fee`, `days`, `n_seeds`, `optimum` and `routes`. Each route contains the supplied `Comparison.rows()` statistics. Runtime fields vary between executions even when the resulting Q tables are identical.

## Errors and checkpoints

Missing, truncated, corrupted or unsupported checkpoints, invalid arguments and mismatched resume settings produce a short `error:` message on standard error, a nonzero exit status and no Python traceback. Validation occurs before writing the output; an existing output is left unchanged on these failures.

Checkpoints are versioned UTF-8 JSON, with a checksum and validated state. Legal Q entries are numbers, and illegal entries are stored as `null` and restored to negative infinity. An infinite half-life is stored as the string `inf`. The file includes visit counts, settings, elapsed days, both random-generator states and the environment state. A temporary file in the output directory is flushed before atomic replacement. The checksum detects accidental corruption; it is not an authenticity signature.

Do not commit checkpoints, virtual environments or caches. The example checkpoint filenames and `checkpoints/` directory are ignored by git.

## Tests and layout

The test command is `python -m unittest discover -s tests -v`. Tests check the carried-over algorithms, byte equality with the supplied training loop, persisted continuation around episode boundaries, no replay, separate-process resumption, deterministic evaluation and the Q hash, comparison statistics, malformed arguments/checkpoints and preservation of existing outputs. GitHub Actions runs the same suite on every push and pull request on Windows and Ubuntu with Python 3.12.

| Path | Responsibility |
| --- | --- |
| `lab08_core.py` | Supplied shop and drivers, unchanged |
| `shoplearn/learners.py` | Three functions carried over from Lab 07 |
| `shoplearn/training.py` | Live training state and incremental loop |
| `shoplearn/checkpoint.py` | Checkpoint encoding, validation and atomic storage |
| `shoplearn/cli.py`, `shoplearn/__main__.py` | Arguments, command dispatch and JSON output |
| `tests/` | Algorithm, persistence and command-line regression tests |
| `.github/workflows/tests.yml` | Automated tests |
| `DESIGN.md` | Storage choices, failure behaviour and limitations |
