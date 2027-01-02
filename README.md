# labsnap

**English** | [中文](README.zh-CN.md)

[![ci](https://github.com/ClverP/labsnap/actions/workflows/ci.yml/badge.svg)](https://github.com/ClverP/labsnap/actions/workflows/ci.yml)
[![pypi](https://img.shields.io/pypi/v/labsnap)](https://pypi.org/project/labsnap/)
[![python](https://img.shields.io/badge/python-3.11%2B-blue)](https://pypi.org/project/labsnap/)
![deps](https://img.shields.io/badge/dependencies-zero-brightgreen)
![license](https://img.shields.io/badge/license-MIT-green)

**One command to freeze a run's full context into a diffable, reproducible snapshot.**
No server, no runtime dependencies, snapshots are plain JSON — they can live next to your code in git.

> Built for people with **a single GPU**: no mlflow server to run, no wandb account to sign up for, no network required.

Status: **v0.16.1**. Implemented: `init` / `run` / `ls` / `show` / `diff` / `report` / `doctor` / `export` / `verify` / `rerun` / `prune` / `agg` / `tb`.

> Every pitfall, trade-off and its cost is recorded in **[docs/design-notes.md](docs/design-notes.md)** (Chinese, 41 entries: what changed, why, and what was given up). Worth more than this README.

![labsnap diff report](docs/screenshot-report.png)

---

## What problem it solves

Last week you got `val_acc=0.82`. This week you try to reproduce it, and you don't know:

- which commit was running?
- was the working tree dirty at that moment?
- what were the learning rate, seed, augmentation, exactly?
- which GPU / torch version?
- is that number a single run, or the mean of 3 seeds?

**This information is cheap to capture at the moment a run finishes, and impossible to reconstruct later.** labsnap grabs it at that moment.

## What it is not

- ❌ Not an experiment-tracking platform (no server, no web dashboard, no team features)
- ❌ Does not do hyperparameter search or scheduling
- ❌ Does not take over your training loop (it wraps the command; zero changes to your code)
- ❌ Does not store model weights (that's dvc's job)

**When not to use it**: multi-person collaboration, cloud dashboards, cross-machine comparison — use mlflow / wandb. They are mature; labsnap does not try to replace them.

| | mlflow / wandb | dvc | labsnap |
|---|---|---|---|
| Server / account / network | needs | no | **no** |
| Where the record lives | its database | repo + remote | **plain JSON in `.labsnap/`, git-friendly** |
| Reproducibility check | not built-in | data/model focused | **`verify` + `rerun` + metric diff** |
| Setup cost | pip + config + UI | pip + remote | **one command** |

---

## Quickstart

```bash
# 1. create a config in the project root (optional; defaults work without it)
labsnap init

# 2. wrap your training command (write it as usual; just prefix with `labsnap run --`)
labsnap run -- python examples/toy_experiment.py 42

# 3. look
labsnap ls
labsnap show latest

# 4. compare (no arguments = last two runs)
labsnap diff
labsnap diff latest 20261214-113018-abb856

# 5. report (single-file HTML, works offline)
labsnap report -o report.html                              # latest run
labsnap report latest 20261214-113018-abb856 -o cmp.html   # comparison

# 6. self-check (ignore rules / redaction / sensitive vars / TensorBoard dirs / orphans / commit anchors)
labsnap doctor

# 7. export a redacted snapshot to share with your advisor or paste into an issue
labsnap export latest -o share.json

# 8. read-only check: can this snapshot still be replayed faithfully?
labsnap verify latest

# 9. actually re-run and compare metrics (verify first; refuses on fail, --force to override)
labsnap rerun latest
labsnap rerun latest --dry-run
labsnap rerun latest --tol 1e-6

# 10. clean up orphaned `running` snapshots (dry-run by default, --force to delete)
labsnap prune
labsnap prune --force

# 11. seed aggregation: mean ± std table (--md / --csv ready for papers)
labsnap agg --last 3
labsnap agg --last 3 --md
labsnap agg --last 3 --tag val      # only metrics whose name contains "val" (repeatable, OR)

# 12. read scalar metrics from TensorBoard event files (pure stdlib, no tensorboard needed)
labsnap tb runs/exp1
labsnap tb runs/ --tag loss --json
```

### Install

```bash
pip install labsnap
```

Zero runtime dependencies — nothing else gets installed.

Or from source:

```bash
git clone https://github.com/ClverP/labsnap && cd labsnap
PYTHONPATH=src python -m labsnap --help
```

### Metrics convention

Before exiting, your training script writes its final metrics to `metrics.json` in the **working directory**:

```json
{"val_acc": 0.9143, "final_loss": 0.6493, "epochs": 20, "lr": 0.0003}
```

A missing `metrics.json` is fine — labsnap simply records no metrics and never errors.
A `metrics.json` left over from a previous run (mtime earlier than this run's start) is ignored: a run that crashed before writing metrics cannot inherit the last run's numbers (design-notes #33).

**Only put measurements you learned after the run in there.** `seed` / learning rate / model name are *inputs*: they belong in the command line, `labsnap.toml` or a git diff. If you put `seed` into `metrics.json`, `diff` will print noise like `seed 123 → 2026 (+1547%)` (design-notes #12).

**Metrics can also come from TensorBoard — no `metrics.json` needed.** If your framework writes `events.out.tfevents*` under `runs/` or `logs/` (relative to the working directory), `labsnap run` reads the scalars from files created **during that run** and stores each tag's last value plus min/max/count (design-notes #24). Configure with `[metrics] tb_dirs = ["runs", "logs"]` (`[]` disables it). The full curve is not stored.

When both sources exist, **`metrics.json` wins** on colliding keys and the remaining TensorBoard tags are added as a fallback (design-notes #25). `diff`, `agg`, `rerun`, `ls` and `show` all see this merged view.

### Framework integrations (optional)

The core has zero dependencies. Framework hooks live in `labsnap.integrations` and import
the framework only when you use them.

**From your own loop** (any framework, no extras):

```python
from labsnap import write_metrics
write_metrics(val_acc=0.91, final_loss=0.12)   # atomic write, sorted keys, type-checked
```

**HuggingFace Trainer** (`pip install "labsnap[hf]"`):

```python
from labsnap.integrations.hf import LabsnapCallback
trainer.add_callback(LabsnapCallback())
trainer.train()
```

Records the **last numeric value of every key** in `trainer.state.log_history`
(`loss`, `grad_norm`, `train_loss`, `train_runtime`, `eval_loss`, …) plus `best_metric`
when present. `learning_rate` is deliberately skipped — it is an input, not a measurement
(design-notes #12, #31). Verified end to end on torch 2.16 (CPU) + transformers 5.27:

```
[labsnap] OK  exit=0  9.3s  run 20261230-124134-030dd9
          metrics  epoch=1, eval_loss=0.692777, eval_runtime=0.0032, grad_norm=0.391525
```

**PyTorch Lightning** (`pip install "labsnap[lightning]"`):

```python
from labsnap.integrations.lightning import LabsnapCallback
trainer = L.Trainer(callbacks=[LabsnapCallback()])
trainer.fit(model)
```

Records every scalar in `trainer.callback_metrics` (0-dim tensors are `.item()`-ed) plus
`global_step`. Verified end to end on lightning 2.6 (CPU):

```
[labsnap] OK  exit=0  8.8s  run 20261230-124204-17fdd2
          metrics  global_step=8, train_loss=0.770599
```

Both callbacks write `metrics.json` when training ends (`LabsnapCallback(path=...)` to change
the location); if the write fails they warn on stderr and never crash training. If you use HF
with TensorBoard logging you don't need the callback at all — `labsnap run` picks the scalars
up directly.

**LeRobot**: LeRobot v0.7.x uses its own training loop and `TrainPipelineConfig` exposes no
callback field — there is nothing honest to hook into. The supported pattern is the generic
one: call `write_metrics()` from your loop and wrap with `labsnap run`. Verified end to end
against a real state-only `DiffusionPolicy` on CPU (lerobot 0.7.1, no dataset needed):
see [examples/lerobot_minimal.py](examples/lerobot_minimal.py).

```
[labsnap] OK  exit=0  29.2s  run 20270101-135226-1f8d31
          metrics  loss_last=6.2987, loss_min=1.11133
```

---

## Language: Chinese (default) and English

CLI messages, `doctor` / `verify` output, `diff` labels, error messages, HTML reports, and
`labsnap init` config comments are bilingual. Chinese is the default (unchanged for existing users).

```bash
# flag (works before or after the subcommand)
labsnap --lang en run -- python train.py
labsnap diff --lang en
labsnap init --lang en          # writes an English-commented labsnap.toml

# or environment variable (CLI flag wins)
export LABSNAP_LANG=en
```

Anything after `--` in `labsnap run` belongs to your command and is never touched:
`labsnap run -- python train.py --lang en` passes `--lang en` to `train.py`, not to labsnap.

Real output with `--lang en`:

```
$ labsnap diff --lang en --only exec,code,metrics
A  20261231-030701-811e54
B  20261231-030703-30dc7a

Execution
  command     python -c import pathlib; pathlib.Path('metrics.json').write_text('{"val_acc": 0.88}') -> python -c import pathlib; pathlib.Path('metrics.json').write_text('{"val_acc": 0.91}')
  duration_s  0.07 -> 0.06   (-0.01, -14.29%)

Metrics
  val_acc  0.88 -> 0.91   (+0.03, +3.41%)

3 change(s), 8 unchanged
```

## Real output (v0.10.1, RTX 3060 12 GB)

![labsnap terminal](docs/screenshot-terminal.png)

```
$ labsnap ls
ID                      STARTED         DUR   EXIT  STATUS   METRICS
20261228-032342-045e40  12-28 11:23:42  0.7s  0     success  val_acc=0.9143, final_loss=0.6493, epochs=20
20261228-032341-17d2af  12-28 11:23:41  0.7s  0     success  val_acc=0.9092, final_loss=0.6461, epochs=20
```

```
$ labsnap show latest
run      20261228-032341-17d2af
status   success   exit=0   duration=0.7s
started  12-28 11:23:41 (local)
command  python examples/toy_experiment.py 42
cwd      $PROJECT

代码
  commit     8f6d931
  branch     main
  dirty      no
  changed    0 个文件（未跟踪 0）

环境
  python    3.13.14
  platform  Windows-11-10.0.26200-SP0
  host      <host>

硬件
  cpu    Intel64 Family 6 Model 151 Stepping 2, GenuineIntel
  cores  20
  ram    15.7 GB
  gpu    NVIDIA GeForce RTX 3060 (12288 MiB, driver 616.92)

配置
  file    labsnap.toml
  sha256  71d7e2758ca44563

指标
  val_acc  0.9092
  final_loss  0.6461
  epochs  20
  lr  0.0003
  seed  42
```

(The capture above is from Chinese-default mode; add `--lang en` for English output.)

Each run creates one directory: `.labsnap/<run_id>/` containing `snapshot.json` (structured context) and `stdout.log` (full output).

### `labsnap diff`

```
$ labsnap diff
A  20261214-113058-bb8be4
B  20261214-113105-611700

执行
  command     python examples/toy_experiment.py 123 变 python .../toy_experiment.py 2026
  duration_s  0.66 变 0.67   (+0.01, +1.52%)

代码
  commit         ed2a2a3 变 64e9974
  dirty          yes 变 no
  changed_files  1 变 0   (-1, -100.00%)

指标
  final_loss  0.6328 变 0.6773   (+0.0445, +7.03%)
  val_acc     0.9122 变 0.9056   (-0.0066, -0.72%)

[!] 快照 20261214-113058-bb8be4 记录的 commit ed2a2a3 已不在当前分支历史（历史被重写，或那次实验在别的分支），代码版本无法完整追溯

共 8 处差异，18 项相同
```

**Note that last `[!]` line** — it is the real consequence of rewriting git history (switching to a noreply email): the commit hash changed, so the old snapshot's anchor is stale. labsnap warns instead of pretending everything is fine. See [design-notes #3](docs/design-notes.md).

`--only` narrows the comparison to specific sections (Chinese names or aliases `exec/code/config/metrics/env/hardware`); `--json` emits machine-readable output.

### `labsnap verify`

```
$ labsnap verify latest
  [ok]    原实验状态  success
  [ok]    命令  python examples/toy_experiment.py 2026
  [ok]    可执行文件  python → ...
  [fail]  commit  64e9974 已不在当前分支历史（历史被重写或来自其他分支）
           → 从原分支找回，或在设计笔记第 3 条的背景下接受不可追溯
  [ok]    工作区  记录时干净
  [ok]    Python  3.13.14
  [ok]    GPU  NVIDIA GeForce RTX 3060

结论：不可重放
```

`fail` = cannot be faithfully restored (any `fail` ⇒ not replayable, exit code 1); `warn` = replayable with drift (different Python/packages/GPU, or the original run failed); `ok` = consistent.
**The criterion is not "the commit exists"**: a dirty working tree at record time is also non-replayable — uncommitted code changes cannot be recovered. See [design-notes #16](docs/design-notes.md).

### `labsnap agg`

```
$ labsnap agg --last 2 --md
| metric | n | mean | std | min | max |
|---|---:|---:|---:|---:|---:|
| val_acc | 2 | 0.91175 | 0.00360624 | 0.9092 | 0.9143 |
| final_loss | 2 | 0.6477 | 0.00226274 | 0.6461 | 0.6493 |
```

Sample standard deviation (n−1); `std` prints `-` when n<2 (never `0`); each metric uses the actual n of runs that reported it. **It only counts — it does not judge whether the result is "stable"**; that is your call as the experimenter.

With TensorBoard auto-capture a run can carry dozens of tags, so `--tag SUBSTR` filters rows by metric name (case-insensitive, repeatable = OR). If nothing matches, the error lists the metrics that do exist instead of printing an empty table.

### `labsnap tb`

```
$ labsnap tb runs/
读取 1 个 event 文件，41 个标量点：
  runs/exp1/events.out.tfevents.1798551196.Pyh

标签          点数  最后step  最后值  最小   最大
train/loss  20  20      0.1  0.1  2
val/acc     21  20      0.9  0.5  0.9
```

Reads TensorBoard `events.out.tfevents*` files **with zero dependencies** — no tensorboard, no tensorflow. Hand-rolled TFRecord container (length + masked CRC32C), Castagnoli CRC32C, and a minimal protobuf decoder for `Event` / `Summary` / `TensorProto` scalars. Scalars only (simple_value and float/double/int tensor values); histograms, images, audio and graphs are skipped. `--tag` filters, `--json` gives every point.

---

## What's inside a snapshot

| Category | Contents |
|---|---|
| Code | commit, branch, dirty flag, changed-file count, `git diff --stat`, hash of the diff |
| Environment | Python version, platform, watched package versions, allow-listed env vars |
| Hardware | CPU model/cores, RAM, GPU model/memory/driver (from `nvidia-smi`) |
| Config | contents and sha256 of `labsnap.toml` |
| Execution | full command line, cwd, start/end time, duration, exit code, status |
| Metrics | contents of `metrics.json` |
| TensorBoard | event files created during this run under `tb_dirs`: per-tag last value / min / max / count, plus skipped files |
| Log | full subprocess stdout+stderr |

### Privacy

Redaction is on by default (`[store] redact = true`): hostname, username and home-directory paths become `<host>` / `<user>` / `~` / `$PROJECT`.
Env vars are captured through an **allow-list** — your tokens never reach a snapshot.
`.labsnap/` is `.gitignore`d by default — snapshots stay local and never enter a public repo.
`labsnap export` forces redaction regardless of config, drops logs, and keeps only the interpreter's file name.

---

## Deliberate design trade-offs

The points most likely to be asked in a code review, stated up front:

1. **Zero runtime dependencies.** The CLI uses stdlib `argparse`, not typer/click. Every dependency is another thing that can break you six months later; for a tool, "installs and works" is the first metric.
2. **Atomic writes.** Snapshots are written to a temp file, `fsync`ed, then `os.replace`d. A half-written JSON never appears on disk.
3. **Two-phase writes.** A `status=running` snapshot is saved before the run; a final one replaces it afterwards. A killed process still leaves evidence of what was run — at the cost of possible `running*` orphans (marked in `ls`, cleaned by `prune`).
4. **Run ids are allocated by exclusive mkdir.** Randomness alone is not enough under concurrency; `mkdir(exist_ok=False)` is the final arbiter of who gets an id.
5. **UTC on disk, local in display.** Local timestamps reorder ambiguously across time zones/DST; UTC is the only safe on-disk choice (run ids are UTC too).
6. **Versioned schema: tolerant reads, strict writes.** Unknown fields from future versions are ignored with a warning; writes always use the current version.
7. **`verify` is stricter than "commit exists".** A dirty working tree at record time is a `fail`: uncommitted code cannot be reproduced.

---

## Development

```bash
# tests (stdlib unittest; pytest not required)
PYTHONPATH=src python -m unittest discover -s tests -v

# or with pytest if you have it
PYTHONPATH=src python -m pytest -q

# lint + type-check (dev-only, not runtime deps)
pip install ruff mypy
ruff check src tests
mypy
```

Currently **242 tests, all green** locally and on CI (ubuntu + windows × py3.11–3.14, plus a ruff + mypy lint job).

## Roadmap

- **v0.1 (done)** `init` / `run` / `ls` / `show`, capture + atomic store + prefix resolution
- **v0.2 (done)** `diff` (six-section comparison, `--json`, `--only`), `report` (single-file HTML, single or two-run comparison), stale-commit detection
- **v0.3 (done)** `doctor` (8 self-checks), `export` (forced-redaction shareable snapshot, no logs)
- **v0.4 (done)** `verify`: read-only replayability check with fail / warn / ok tiers
- **v0.5 (done)** `rerun` (verify → re-run → per-metric diff, `--tol`, `--dry-run`, `--force`); `prune` (orphaned `running` snapshots, dry-run by default)
- **v0.6 (done)** `agg`: seed aggregation as mean ± std, `--md` / `--csv`
- **v0.7 (done)** `tb`: pure-stdlib TensorBoard event reader (TFRecord + CRC32C + protobuf scalars)
- **v0.8 (done)** lint + type-check in CI (ruff + mypy); `labsnap run` auto-captures TensorBoard scalars from `runs/` / `logs/` into the snapshot and feeds `diff` / `agg` / `rerun`
- **v0.9 (done)** `agg --tag` substring filter; `doctor` reports `tb_dirs` / event file counts; fixed a stale doctor hint still claiming `prune` was not implemented
- **v0.9.1 (done)** single-run HTML report now uses the merged metrics view, so TensorBoard-only runs show their scalars with a source note instead of an empty report
- **v0.10 (done)** `write_metrics()` helper; `labsnap.integrations.hf.LabsnapCallback` (HF Trainer) and
  `labsnap.integrations.lightning.LabsnapCallback`, verified end to end on CPU with torch 2.16 + transformers 5.27 + lightning 2.6
- **v0.10.1 (done)** a stale `metrics.json` from a previous run is no longer attributed to a run that did not write one
- **v0.11 (done)** CLI i18n: `--lang zh|en` (before or after the subcommand) and `LABSNAP_LANG` env var; Chinese stays the default. Covers all 13 subcommands' output, `doctor`/`verify` details, errors, HTML reports, and English `labsnap.toml` comments on `init --lang en`
- **v0.11.1 (done)** snapshot listing now orders by snapshot mtime instead of directory name, so `latest` / no-arg `diff` / `ls` are chronological even when two runs start within the same second (the random 6-hex suffix made same-second order luck-based); `export` redaction now also covers Git Bash drive-letter paths (`/e/...`), closing a known gap from design-notes #14
- **v0.12 (done)** snapshots record the wrapper process pid; `prune` never deletes a snapshot whose process is still alive (even with `--force`), dead-pid snapshots are prunable immediately, `ls` marks dead running snapshots with `*` while live ones stay plain `running`, and `doctor` reports "in progress" vs "orphaned" separately
- **v0.12.1 (done)** `tb` scalar parser verified against real TensorBoard 2.22 writer output (`scripts/verify_tb_real.py`) — the real files immediately exposed two gaps now fixed: packed `int_val`/`int64_val` (proto3 packs repeated ints into one bytes field) and `tensor_content` (field 4)
- **v0.13 (done)** `show` reports the pid and whether it is still alive for running snapshots; documented the honest LeRobot path (no callback API in v0.7.x — use `write_metrics()` from your loop) with a verified CPU example (`examples/lerobot_minimal.py`)
- **v0.14 (done)** pid-recycle false-alive fixed: liveness checks now compare the process creation time against the snapshot's `started_at` (Windows `GetProcessTimes`, Linux `/proc`, macOS falls back to liveness-only), so a recycled pid no longer keeps an orphaned snapshot un-prunable forever; `show` / `prune` distinguish "exited" from "pid reused".
- **v0.15 (done)** corrupt snapshots fail loudly and readably: unknown fields stay tolerated (forward compat unchanged), but structurally broken known fields (e.g. `metrics.data` as a list, or `run` as a string) now raise one clear error listing every problem instead of an AttributeError deep in `show`/`diff` — or worse, a silently-emptied `run` masquerading as a running orphan.
- **v0.16 (done)** machine-readable outputs extended: `ls --json` rows append `pid` and `alive` (only meaningful for running snapshots, `null` otherwise), and `doctor --json` emits `{findings, has_failure, warnings}` for scripts/CI (exit code unchanged).
- **v0.14 (candidates, not committed)**
  - optional: other framework integrations when they expose a public callback API

## Known limitations

- Metrics come from `metrics.json` or TensorBoard `events.out.tfevents*`; W&B event files are not supported
- TensorBoard auto-capture reads only files whose mtime is >= the run's start time (no grace window), so a file written before `labsnap run` started is ignored by design; files deeper than 3 levels under `tb_dirs`, beyond 20 files, or larger than 256 MB are skipped and listed in `tb.skipped`
- `tb` is verified against real TensorBoard 2.22 writer output (all five scalar encodings incl. the TF2 tensor path — run `python scripts/verify_tb_real.py` yourself) plus 21 synthetic-bytes unit tests; W&B event files are still unsupported
- Tested on Windows 11 + Git Bash only; Linux not exercised locally (CI runs the test suite on ubuntu)
- A Ctrl+C leaves a `status=running` snapshot; since v0.12 the pid is recorded, and since v0.14 liveness checks also compare process creation time against `started_at` to detect pid reuse (Windows/Linux; macOS falls back to liveness-only)
- `verify` rejects non-git snapshots or snapshots without a commit — that is genuinely untraceable, not a false alarm
- If a recorded commit was rewritten away, `show` / `verify` warn but cannot repair the anchor
- `rerun` compares metric values exactly by default (`--tol` to relax); no statistical test; it always creates a new snapshot, never overwrites the original
- `agg` computes mean/std/min/max only; no significance testing
- `export` covers the structured context only; logs are up to you
- Integrations are verified on CPU with tiny locally-built models (torch 2.16+cpu, transformers 5.27, lightning 2.6);
  GPU runs and older framework versions were not exercised
- No LeRobot callback integration (v0.7.x exposes no callback API — patching private trainer internals would be fragile; the verified path is `write_metrics()` + `labsnap run`, `examples/lerobot_minimal.py`); full LeRobot training with a real dataset was not exercised

## License

MIT
