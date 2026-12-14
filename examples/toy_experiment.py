"""最小可跑的实验，用来在没有任何训练环境时体验 labsnap。

不依赖 torch / numpy，纯标准库模拟 20 个 epoch 的 loss 下降，
结束时写出 metrics.json —— 这就是 labsnap 的指标入口约定。

用法：
    python examples/toy_experiment.py 42
    labsnap run -- python examples/toy_experiment.py 42
"""

from __future__ import annotations

import json
import random
import sys
import time


def main(argv: list[str]) -> int:
    seed = int(argv[1]) if len(argv) > 1 else 42
    random.seed(seed)

    lr = 3e-4
    loss = 2.30
    print(f"toy experiment | seed={seed} lr={lr}")

    for epoch in range(1, 21):
        loss = loss * 0.94 + random.uniform(-0.008, 0.008)
        print(f"  epoch {epoch:02d}/20  loss={loss:.4f}")
        time.sleep(0.03)

    val_acc = round(0.90 + random.uniform(-0.015, 0.015), 4)
    metrics = {
        "val_acc": val_acc,
        "final_loss": round(loss, 4),
        "epochs": 20,
        "lr": lr,
        "seed": seed,
    }
    with open("metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"done | val_acc={val_acc} | wrote metrics.json")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
