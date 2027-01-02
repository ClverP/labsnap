# labsnap

**中文** | [English](README.md)

[![ci](https://github.com/ClverP/labsnap/actions/workflows/ci.yml/badge.svg)](https://github.com/ClverP/labsnap/actions/workflows/ci.yml)
[![pypi](https://img.shields.io/pypi/v/labsnap)](https://pypi.org/project/labsnap/)
![python](https://img.shields.io/badge/python-3.11%2B-blue)
![deps](https://img.shields.io/badge/dependencies-zero-brightgreen)
![license](https://img.shields.io/badge/license-MIT-green)

**一条命令，把一次实验的完整上下文冻结成可 diff、可复现的快照。**
零服务端、零运行时依赖、快照是纯 JSON —— 可以跟着代码一起进 git。

> 面向**只有一张显卡**的人：不想为记实验去起 mlflow 服务端、注册 wandb 账号、依赖联网。

状态：**v0.16.0**。已实现 `init` / `run` / `ls` / `show` / `diff` / `report` / `doctor` / `export` / `verify` / `rerun` / `prune` / `agg` / `tb`。

> 开发过程中踩到的坑、做过的取舍与代价，全部记在 **[docs/design-notes.md](docs/design-notes.md)** —— 41 条，包含"我改了什么、为什么、失去了什么"。比 README 更值得看。

![labsnap diff report](docs/screenshot-report.png)

---

## 它解决什么

你上周跑出 `val_acc=0.82`，这周想复现，但你不知道：
- 是哪个 commit 跑的？
- 工作区当时有没有未提交的改动？
- 学习率、种子、数据增强到底是多少？
- 显卡和 torch 是哪一版？
- 那个数到底是单次结果，还是 3 个种子的平均？

**这些信息在跑完那一刻最容易拿到，事后一定补不全。** labsnap 就在跑完那一刻把它们抓下来。

## 它不是什么

- ❌ 不是实验追踪平台（没有服务端、没有 Web 面板、没有团队协作）
- ❌ 不管你的超参搜索和调度
- ❌ 不接管训练循环（只包装命令，不改你一行代码）
- ❌ 不存模型权重（那是 dvc 的事）

**什么时候你不该用它**：多人协作、需要云端面板、需要跨机器对比时 —— 去用 mlflow / wandb。它们是成熟方案，labsnap 不试图取代。

---

## 30 秒上手

```bash
# 1. 在项目根生成配置（可跳过，不生成也能跑）
python -m labsnap init

# 2. 用它包装你的训练命令（原来怎么写就怎么写，前面加 labsnap run --）
python -m labsnap run -- python examples/toy_experiment.py 42

# 3. 看
python -m labsnap ls
python -m labsnap show latest

# 4. 对比（不写参数就是最近两次）
python -m labsnap diff
python -m labsnap diff latest 20261214-113018-abb856

# 5. 出报告（单文件 HTML，断网可看）
python -m labsnap report -o report.html                    # 最近一次
python -m labsnap report latest 20261214-113018-abb856 -o cmp.html   # 两次对比

# 6. 自检（忽略规则 / 脱敏 / 敏感变量 / 中断残留 / commit 锚点）
python -m labsnap doctor

# 7. 导出一份脱敏快照，发给导师或贴 issue
python -m labsnap export latest -o share.json

# 8. 只读检查：这条快照现在还能不能忠实重放
python -m labsnap verify latest

# 9. 重跑并比对指标（先过 verify；有 fail 项默认拒绝，--force 才硬跑）
python -m labsnap rerun latest
python -m labsnap rerun latest --dry-run
python -m labsnap rerun latest --tol 1e-6

# 10. 清理停在 running 的中断残留（默认只列出，--force 才删）
python -m labsnap prune
python -m labsnap prune --force

# 11. 多种子汇总：均值 ± 标准差（--md / --csv 直接出表）
python -m labsnap agg --last 3
python -m labsnap agg --last 3 --md
python -m labsnap agg --last 3 --tag val   # 只看名字含 val 的指标（可重复，多个是 OR）

# 12. 读 TensorBoard 的 events.out.tfevents（纯标准库，不装 tensorboard）
python -m labsnap tb runs/exp1
python -m labsnap tb runs/ --tag loss --json
```

安装：

```bash
pip install labsnap
```

零运行时依赖，不会拉任何别的包。也可以从源码跑：

```bash
git clone https://github.com/ClverP/labsnap && cd labsnap
PYTHONPATH=src python -m labsnap --help
```

### 指标约定

训练脚本结束前，把最终指标写进**执行目录**下的 `metrics.json`：

```json
{"val_acc": 0.9143, "final_loss": 0.6493, "epochs": 20, "lr": 0.0003, "seed": 42}
```

脚本没写这个文件也完全正常 —— labsnap 只是不记指标，不会报错。
上一次运行残留的 `metrics.json`（mtime 早于本次启动）不会被算到这次头上：还没写指标就崩溃的运行，不能继承上次的数字（见 design-notes 第 33 条）。

**只放"跑完才知道的测量结果"。** `seed` / 学习率 / 模型名属于**输入**，它们应该在命令行、`labsnap.toml` 或 git diff 里。把 `seed` 塞进 metrics.json，`diff` 会给你输出 `seed 123 变 2026 (+1547%)` 这种噪声（见 design-notes 第 12 条）。

**指标也可以来自 TensorBoard，不用手写 metrics.json。** 如果你的框架往执行目录下的 `runs/` 或 `logs/` 写 `events.out.tfevents*`，`labsnap run` 会自动读**本次运行期间新写出来的**文件，把每个 tag 的最后值（以及最小/最大/点数）存进快照（见 design-notes 第 24 条）。配置项 `[metrics] tb_dirs = ["runs", "logs"]`，设成 `[]` 关闭。不存整条曲线。

两种指标都有时，**同名键以 metrics.json 为准**（作者显式写下的比日志里顺手记的可信），其余 TensorBoard tag 作为补充（见 design-notes 第 25 条）。`diff` / `agg` / `rerun` / `ls` / `show` 都看合并后的结果。

### 框架集成（可选）

核心零依赖。集成放在 `labsnap.integrations` 里，只有你显式 import 时才会碰框架。

**自己的训练循环里直接写**（任意框架，不用装额外依赖）：

```python
from labsnap import write_metrics
write_metrics(val_acc=0.91, final_loss=0.12)   # 原子写、键排序、类型校验
```

**HuggingFace Trainer**（`pip install "labsnap[hf]"`）：

```python
from labsnap.integrations.hf import LabsnapCallback
trainer.add_callback(LabsnapCallback())
trainer.train()
```

记录 `trainer.state.log_history` 里**所有数值键的最后一次值**（`loss`、`grad_norm`、`train_loss`、
`train_runtime`、`eval_loss` 等），有 `best_metric` 时也记上。
`learning_rate` 特意跳过 —— 它是输入不是测量结果（见 design-notes 第 12、31 条）。
已在 torch 2.16（CPU）+ transformers 5.27 上端到端验证：

```
[labsnap] OK  exit=0  9.3s  run 20261230-124134-030dd9
          metrics  epoch=1, eval_loss=0.692777, eval_runtime=0.0032, grad_norm=0.391525
```

**PyTorch Lightning**（`pip install "labsnap[lightning]"`）：

```python
from labsnap.integrations.lightning import LabsnapCallback
trainer = L.Trainer(callbacks=[LabsnapCallback()])
trainer.fit(model)
```

记录 `trainer.callback_metrics` 里所有实数值（0 维张量会 `.item()`）加 `global_step`。
已在 lightning 2.6（CPU）上端到端验证：

```
[labsnap] OK  exit=0  8.8s  run 20261230-124204-17fdd2
          metrics  global_step=8, train_loss=0.770599
```

两个回调都在训练结束时写 `metrics.json`（`LabsnapCallback(path=...)` 可改路径）；写失败只在
stderr 告警、**不会让训练在最后一步崩掉**。用 HF 且开了 TensorBoard 日志的话根本不需要回调 ——
`labsnap run` 会直接读标量。LeRobot 没做集成：它要装一大套依赖和真实机器人数据集才能诚实验证。

---

## 语言切换：默认中文，可切英文

所有 CLI 输出、`doctor`/`verify` 明细、`diff` 标签、错误信息、HTML 报告、`labsnap init` 生成的配置注释都支持英文。默认中文保持不变。

```bash
labsnap --lang en run -- python train.py   # 写在子命令前后都行
labsnap diff --lang en
labsnap init --lang en                     # 生成英文注释的 labsnap.toml

export LABSNAP_LANG=en                     # 环境变量方式；--lang 优先级更高
```

`--` 之后的 `--lang` 属于你自己的训练脚本，labsnap 不会抢：
`labsnap run -- python train.py --lang en` 会把 `--lang en` 原样传给 `train.py`。

## 真实输出（v0.10.1，本机 RTX 3060 12G）

![labsnap terminal](docs/screenshot-terminal.png)

```
$ labsnap ls
ID                      STARTED         DUR   EXIT  STATUS   METRICS
20261214-113018-abb856  12-14 19:30:18  0.7s  0     success  val_acc=0.9143, final_loss=0.6493, epochs=20
20261214-113004-136646  12-14 19:30:04  0.7s  0     success  val_acc=0.9092, final_loss=0.6461, epochs=20
```

```
$ labsnap show latest
run      20261214-113018-abb856
status   success   exit=0   duration=0.7s
started  12-14 19:30:18 (local)
command  python examples/toy_experiment.py 7
cwd      $PROJECT

代码
  repo  不是 git 仓库（建议 git init，否则代码版本无法追溯）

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
  val_acc  0.9143
  final_loss  0.6493
  epochs  20
  lr  0.0003
  seed  7
```

每次 run 落一个目录：`.labsnap/<run_id>/`，里面是 `snapshot.json`（结构化上下文）和 `stdout.log`（完整输出）。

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

**注意最后那行 `[!]`** —— 这正是我重写 git 历史（改 noreply 邮箱）之后的真实后果：commit hash 变了，旧快照的追踪锚点失效。labsnap 会主动告警，而不是假装一切正常。详见 [design-notes 第 3 条](docs/design-notes.md)。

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
`fail` = 无法忠实还原（任何一条即不可重放，退出码 1）；`warn` = 能重放但有偏差（版本不同、GPU 不同）；`ok` = 一致。
**判据不是"commit 还在"**：工作区当时是脏的也算不可重放 —— 未提交的代码改动找不回来。详见 [design-notes 第 16 条](docs/design-notes.md)。

### `labsnap agg`

```
$ labsnap agg --last 3
聚合 3 个快照：
  20261224-112235-972d0f
  20261214-113105-611700
  20261214-113058-bb8be4

指标          n  均值        标准差         最小      最大
----------  -  --------  ----------  ------  ------
val_acc     3  0.9078    0.00381051  0.9056  0.9122
final_loss  3  0.662467  0.0256921   0.6328  0.6773

$ labsnap agg --last 2 --md
| metric | n | mean | std | min | max |
|---|---:|---:|---:|---:|---:|
| val_acc | 2 | 0.91175 | 0.00360624 | 0.9092 | 0.9143 |
```

`--md` / `--csv` 直接出论文/表格可用格式；标准差是样本标准差（n-1）；n<2 显示 `-` 而不是 0；某个指标不是每次都有，用实际出现的 n。**只算数，不判断"稳不稳"。**

接入 TensorBoard 后一个快照可能带几十个 tag，用 `--tag 子串` 按指标名过滤（不区分大小写，可重复，多个是 OR）。一个都不匹配时报错并列出已有的指标名，不打印空表。

### `labsnap tb`

```
$ labsnap tb runs/
读取 1 个 event 文件，41 个标量点：
  runs/exp1/events.out.tfevents.1798551196.Pyh

标签          点数  最后step  最后值  最小   最大
train/loss  20  20      0.1  0.1  2
val/acc     21  20      0.9  0.5  0.9
```

**零依赖**读 TensorBoard 的 `events.out.tfevents*` —— 不装 tensorboard、不装 tensorflow。手写三层：TFRecord 容器（长度 + 掩码 CRC32C）、Castagnoli CRC32C 查表、`Event`/`Summary`/`TensorProto` 的最小 protobuf 解码。只解析标量（`simple_value` 与 float/double/int tensor），直方图/图像/音频/计算图直接跳过。`--tag` 过滤，`--json` 给全部点。

---

## 快照里到底记了什么

| 类别 | 内容 |
|---|---|
| 代码 | commit、分支、是否 dirty、改动文件数、`git diff --stat`、diff 内容哈希 |
| 环境 | Python 版本、平台、关注包的版本、白名单环境变量 |
| 硬件 | CPU 型号/核数、内存、GPU 型号/显存/驱动（读 `nvidia-smi`）|
| 配置 | `labsnap.toml` 的内容与 sha256 |
| 执行 | 完整命令行、工作目录、起止时间、耗时、退出码、状态 |
| 指标 | `metrics.json` 内容 |
| TensorBoard | 本次运行期间 `tb_dirs` 下新产生的 event 文件：每个 tag 的最后值 / 最小 / 最大 / 点数，以及被跳过的文件 |
| 日志 | 子进程 stdout+stderr 全量 |

### 隐私

默认开启脱敏（`[store] redact = true`）：主机名、用户名、家目录路径会被替换成 `<host>` / `<user>` / `~` / `$PROJECT`。
采集的环境变量走**白名单**，只记那几个，不会把你的 token 写进快照。
`.labsnap/` 默认被 `.gitignore` 排除 —— 快照留在本地，不进公开仓库。

---

## 几个刻意的设计取舍

这些是 review 时最容易被问的点，写在前面：

1. **零运行时依赖。** CLI 用标准库 `argparse`，不用 typer/click。多一个依赖就多一类"半年后升级把我干趴"的风险，而工具类项目的首要指标是"装了就能用"。
2. **原子写。** 快照先写临时文件、`fsync`、再 `os.replace`。半个 JSON 永远不会出现在磁盘上，`ls` 不会读到坏文件。
3. **两阶段写入。** 开跑前先落一份 `status=running` 的快照，跑完再补 `final`。进程被 kill 时磁盘上仍留着"我跑过什么"，代价是可能留下 `running*` 孤儿（`ls` 里带星号标出）。
4. **run id 用排他建目录分配。** 光靠随机数不够：并发时两边可能抽到同一个 id。用 `mkdir(exist_ok=False)` 做最终裁决，谁先建出目录谁赢。
5. **时间戳存 UTC，展示转本地。** 存本地时间会在换时区/夏令时后产生错序，存 UTC 是唯一稳的选择；run id 里的时间也是 UTC。
6. **schema 带版本号，读宽容写严格。** 读取时忽略未来版本多出来的字段并告警，写入时永远写当前版本。

---

## 开发

```bash
# 测试（标准库 unittest，不用先装 pytest）
PYTHONPATH=src python -m unittest discover -s tests -v

# 装了 pytest 也能跑
PYTHONPATH=src python -m pytest -q

# lint + 类型检查（仅开发依赖，不是运行时依赖）
pip install ruff mypy
ruff check src tests
mypy
```

当前：**242 个测试，全绿**（本地 + CI：ubuntu/windows × py3.11–3.13，另有 ruff + mypy 的 lint 任务）。

## 路线图

- **v0.1（已完成）** `init` / `run` / `ls` / `show`，采集 + 原子存储 + 前缀解析
- **v0.2（已完成）** `diff`（六节对比，支持 `--json` 与 `--only`）、`report`（单文件 HTML，单次或两次对比）、commit 失效检测
- **v0.3（已完成）** `doctor`（8 项自检）、`export`（强制脱敏的分享快照，不含日志）
- **v0.4（已完成）** `verify`：只读检查一条快照现在还能不能忠实重放，按 fail / warn / ok 三层给结论
- **v0.5（已完成）** `rerun`：先过 `verify` 再重跑，逐项比对指标（`--tol` 容差、`--dry-run`、`--force`）；`prune`：清理停在 `running` 的孤儿快照（默认 dry-run，`--force` 才删）
- **v0.6（已完成）** `agg`：多种子聚合 mean ± std，`--md` / `--csv` 直接出表
- **v0.7（已完成）** `tb`：纯标准库读 TensorBoard `events.out.tfevents`（TFRecord + CRC32C + protobuf 标量解码）
- **v0.8（已完成）** CI 加 lint / 类型检查（ruff + mypy）；`labsnap run` 自动把 TensorBoard 标量（`runs/` / `logs/`）采进快照，并接入 `diff` / `agg` / `rerun`
- **v0.9（已完成）** `agg --tag` 子串过滤；`doctor` 增加 TensorBoard 目录 / event 文件计数；修掉一条过期提示（`prune` 早就做了，文案还写着"尚未实现"）
- **v0.9.1（已完成）** 单次 HTML 报告改用合并后的指标视图：只有 TensorBoard 标量的运行会显示数字并注明来源，不再显示空报告
- **v0.10（已完成）** `write_metrics()`；`labsnap.integrations.hf.LabsnapCallback`（HF Trainer）与
  `labsnap.integrations.lightning.LabsnapCallback`，在 CPU 上用 torch 2.16 + transformers 5.27 + lightning 2.6 端到端验证
- **v0.10.1（已完成）** 上次运行残留的 `metrics.json` 不再被算到没写指标的运行头上
- **v0.11（已完成）** CLI 双语：支持 `--lang zh|en`（子命令前后均可）和 `LABSNAP_LANG` 环境变量，默认中文不变；覆盖全部 13 个子命令输出、`doctor`/`verify` 明细、错误提示、HTML 报告与 `init --lang en` 的英文配置注释
- **v0.11.1（已完成）** 快照列表改按快照 mtime 排序，不再按目录名：同一秒内连跑两次时 `latest` / 无参 `diff` / `ls` 也能按真实先后排（原来随机 6 位 hex 让同秒顺序靠运气）；`export` 脱敏补上 Git Bash 盘符路径（`/e/...`），关闭 design-notes 第 14 条遗留的已知缺口
- **v0.12（已完成）** 快照记录包装进程 pid：`prune` 对进程还活着的快照一律不删（`--force` 也不删），pid 已退出的立即可清理；`ls` 用 `running*` 标记疑似残留、活进程显示普通 `running`；`doctor` 把"进行中"和"中断残留"分开报告
- **v0.12.1（已完成）** `tb` 标量解析器用真实 TensorBoard 2.22 writer 产物验证（`scripts/verify_tb_real.py`）—— 真实文件立刻暴露并修复了两处缺口：打包的 `int_val`/`int64_val`（proto3 把 repeated 整数打包成一段 bytes）和 `tensor_content`（字段号 4）
- **v0.13（已完成）** `show` 对 running 快照显示 pid 与存活状态；文档化 LeRobot 的诚实集成路径（v0.7.x 无公开回调 API —— 在自己的循环里调 `write_metrics()`），并给出 CPU 真实验证样例（`examples/lerobot_minimal.py`）
- **v0.14（已完成）** 修复 pid 复用误判：存活检查现在会对比进程创建时刻与快照 `started_at`（Windows `GetProcessTimes`、Linux `/proc`，macOS 退回纯存活判断），被复用的 pid 不再让孤儿快照永远清不掉；`show` / `prune` 能区分"已退出"和"pid 被复用"两种残留
- **v0.15（已完成）** 损坏快照大声且可读地失败：未知字段依旧宽容（前向兼容不变），但已知字段结构坏了（比如 `metrics.data` 变数组、`run` 变字符串）会一次性列出所有问题并给出可读报错，而不是在 `show`/`diff` 深处甩 AttributeError，或者更糟 —— `run` 被静默吞空伪装成 running 孤儿
- **v0.16（已完成）** 机器可读输出增强：`ls --json` 行尾追加 `pid` 与 `alive`（只对 running 快照有意义，其余为 null）；`doctor --json` 输出 `{findings, has_failure, warnings}` 方便脚本/CI 消费（退出码语义不变）
- **v0.14（候选，未承诺）**
  - 可选：其他框架在暴露公开回调 API 后再做集成

## 已知限制

- 指标来自 `metrics.json` 或 TensorBoard `events.out.tfevents*`；不支持 W&B 事件文件
- TensorBoard 自动采集只认 mtime >= 启动时刻的文件（不给容差），启动前就写好的文件按设计不读；`tb_dirs` 下超过 3 层目录、超过 20 个文件、单文件超过 256 MB 的会跳过并列在 `tb.skipped`
- `tb` 用真实 TensorBoard 2.22 writer 产物验证过全部 5 种标量编码（含 TF2 tensor 路径，可自行运行 `python scripts/verify_tb_real.py` 复现），另有 21 个合成字节单测；W&B 事件文件仍不支持
- 只在 Windows 11 和 Git Bash 下实测过；Linux 未实测（但 CI 在 ubuntu 上跑通了测试）
- 中断（Ctrl+C）时会留下 `status=running` 的快照；v0.12 起快照记录 pid，v0.14 起还会对比进程创建时刻与 `started_at` 来识别 pid 复用（Windows/Linux；macOS 退回纯存活判断）
- 不是 git 仓库时（或没有 commit 时），`verify` 会判不可重放 —— 这是真的不可追溯，不是误报
- 快照记录的 commit 如果因为重写历史而失效，`show` / `verify` 会告警，但无法自动修复锚点
- `rerun` 的比对是逐指标数值比对（默认要求完全一致，可给 `--tol`），不做统计检验；且 `rerun` 会生成一条新快照，不会覆盖原记录
- `agg` 只算 mean/std/min/max，不做显著性检验；std 为样本标准差（n-1）；n<2 显示 `-`
- `export` 只导结构化上下文，日志需要自己决定是否另发
- `verify` 只做静态检查，不验证"重跑出来的数值是否与记录一致"（那是 `rerun` 的事）
- 集成只在 CPU + 本地小模型上验证过（torch 2.16+cpu、transformers 5.27、lightning 2.6）；GPU 和旧版本框架未验证
- 没有 LeRobot 回调集成（v0.7.x 没有暴露回调 API —— patch 私有 trainer 内部太脆弱；已验证的路径是 `write_metrics()` + `labsnap run`，见 `examples/lerobot_minimal.py`）；带真实数据集的完整 LeRobot 训练未实测

## License

MIT
