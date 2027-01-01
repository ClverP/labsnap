"""LeRobot + labsnap 最小集成样例（在 LeRobot 环境里运行）。

LeRobot v0.7.x 的 `TrainPipelineConfig` 没有公开的 callback 字段 —— 它是自研训练循环，
不像 HF Trainer 那样可以注入 TrainerCallback。所以 labsnap 对 LeRobot 的正确集成姿势
不是回调，而是：

    自己的训练循环里写 `write_metrics()` + 外层用 `labsnap run` 包装

本脚本就是这个姿势的最小可复现样例（state-only DiffusionPolicy，CPU，随机输入，
3 个训练步，不需要真实数据集）。已在 lerobot 0.7.1 上端到端验证：

    pip install lerobot lerobot[diffusion] labsnap
    labsnap run -- python examples/lerobot_minimal.py

快照会捕获 metrics.json（loss_last / loss_min）、git / 环境 / 硬件上下文与 stdout 日志。

注意：labsnap 本体是零依赖的；`lerobot`、`lerobot[diffusion]`（diffusers）、torch 是
运行本样例所需的额外依赖，装在你自己的训练环境里即可。
"""

import torch

from labsnap import write_metrics
from lerobot.configs import FeatureType, PolicyFeature
from lerobot.policies.diffusion import DiffusionConfig, DiffusionPolicy

torch.manual_seed(42)

# Diffusion 要求同时有 robot state（STATE）与环境状态（ENV）或图像输入；
# 用 state-only 组合可以完全离线构建 policy，不下载任何预训练权重。
input_features = {
    "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(6,)),
    "observation.environment_state": PolicyFeature(type=FeatureType.ENV, shape=(6,)),
}
output_features = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(4,))}
cfg = DiffusionConfig(input_features=input_features, output_features=output_features)
policy = DiffusionPolicy(cfg)
policy.train()

optimizer = torch.optim.Adam(policy.parameters(), lr=1e-3)

losses = []
for step in range(3):
    batch = {
        "observation.state": torch.rand(2, cfg.n_obs_steps, 6),
        "observation.environment_state": torch.rand(2, cfg.n_obs_steps, 6),
        "action": torch.rand(2, cfg.horizon, 4),
        "action_is_pad": torch.zeros(2, cfg.horizon, dtype=torch.bool),
    }
    loss, _ = policy.forward(batch)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    losses.append(loss.item())
    print(f"step {step}: loss={loss.item():.4f}")

# 真实训练里：在循环内定期 write_metrics（塞过程指标），训练结束前写最终指标。
# 约定不变：metrics.json 只放测量结果，输入/超参交给 labsnap run 的命令行与 git。
write_metrics({"loss_last": losses[-1], "loss_min": min(losses)})
print("metrics written")
