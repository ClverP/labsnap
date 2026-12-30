"""集成层的无依赖测试：不装 torch / transformers / lightning 也能跑。

框架没装时回调基类降级为 object；这里用 SimpleNamespace 和假张量测提取逻辑与
"写失败不炸训练"的行为。真实框架的端到端验证在发布前人工做（见 README）。
"""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from labsnap.integrations import hf as hf_mod  # noqa: E402
from labsnap.integrations import lightning as pl_mod  # noqa: E402


class TestHfExtraction(unittest.TestCase):
    def test_last_value_per_key_and_filtering(self):
        history = [
            {"loss": 0.9, "learning_rate": 1e-3, "epoch": 0.25, "note": "x", "flag": True},
            {"loss": 0.5, "grad_norm": 1.2, "epoch": 0.5, "lr_sched": None},
            {"train_runtime": 1.5, "train_loss": 0.52, "learning_rate": 1e-4},
        ]
        out = hf_mod.metrics_from_log_history(history)
        self.assertEqual(out, {"loss": 0.5, "epoch": 0.5, "grad_norm": 1.2,
                               "train_runtime": 1.5, "train_loss": 0.52})
        self.assertNotIn("learning_rate", out)
        self.assertNotIn("note", out)
        self.assertNotIn("flag", out)
        self.assertNotIn("lr_sched", out)

    def test_bad_history_shapes_are_ignored(self):
        self.assertEqual(hf_mod.metrics_from_log_history(None), {})
        self.assertEqual(hf_mod.metrics_from_log_history("oops"), {})
        self.assertEqual(hf_mod.metrics_from_log_history([1, None, {"loss": 0.3}]), {"loss": 0.3})

    def test_state_adds_best_metric(self):
        state = SimpleNamespace(log_history=[{"eval_loss": 0.4}], best_metric=0.87)
        self.assertEqual(hf_mod.metrics_from_state(state), {"eval_loss": 0.4, "best_metric": 0.87})

    def test_state_without_best_metric(self):
        state = SimpleNamespace(log_history=[{"loss": 0.4}], best_metric=None)
        self.assertEqual(hf_mod.metrics_from_state(state), {"loss": 0.4})


class TestHfCallback(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.target = self.tmp / "metrics.json"

    def test_on_train_end_writes_metrics(self):
        state = SimpleNamespace(log_history=[{"loss": 0.8}, {"loss": 0.4, "train_loss": 0.45}],
                                best_metric=None)
        control = object()
        cb = hf_mod.LabsnapCallback(path=self.target)
        returned = cb.on_train_end(args=None, state=state, control=control)
        self.assertIs(returned, control)
        data = json.loads(self.target.read_text(encoding="utf-8"))
        self.assertEqual(data, {"loss": 0.4, "train_loss": 0.45})

    def test_no_metrics_no_file(self):
        state = SimpleNamespace(log_history=[], best_metric=None)
        cb = hf_mod.LabsnapCallback(path=self.target)
        cb.on_train_end(args=None, state=state, control=None)
        self.assertFalse(self.target.exists())

    def test_unwritable_path_warns_but_does_not_raise(self):
        # 把目录当成文件路径 → 必然 OSError；回调必须吞掉并告警，不能让训练最后一步崩
        state = SimpleNamespace(log_history=[{"loss": 0.4}], best_metric=None)
        cb = hf_mod.LabsnapCallback(path=self.tmp)
        buf = io.StringIO()
        with redirect_stderr(buf):
            control = cb.on_train_end(args=None, state=state, control="ok")
        self.assertEqual(control, "ok")
        self.assertIn("[labsnap]", buf.getvalue())
        self.assertIn("失败", buf.getvalue())


class _FakeTensor:
    """模拟 0 维张量：有 .item()。"""

    def __init__(self, value: float):
        self._value = value

    def item(self) -> float:
        return self._value


class _FakeMultiTensor:
    """模拟高维张量：.item() 抛 ValueError。"""

    def item(self) -> float:
        raise ValueError("only one element tensors can be converted to Python scalars")


class TestLightning(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.target = self.tmp / "metrics.json"

    def test_metrics_from_trainer(self):
        trainer = SimpleNamespace(
            callback_metrics={
                "train_loss": _FakeTensor(0.35),
                "val_acc": 0.9,
                "bad": _FakeMultiTensor(),
                "label": "cnn",
                "flag": True,
            },
            global_step=120,
        )
        out = pl_mod.metrics_from_trainer(trainer)
        self.assertEqual(out, {"train_loss": 0.35, "val_acc": 0.9, "global_step": 120})

    def test_callback_writes_and_skips_empty(self):
        cb = pl_mod.LabsnapCallback(path=self.target)
        trainer = SimpleNamespace(callback_metrics={"val_loss": _FakeTensor(0.2)}, global_step=5)
        cb.on_train_end(trainer=trainer, pl_module=None)
        self.assertEqual(json.loads(self.target.read_text(encoding="utf-8")),
                         {"val_loss": 0.2, "global_step": 5})

        other = self.tmp / "empty" / "metrics.json"
        cb2 = pl_mod.LabsnapCallback(path=other)
        cb2.on_train_end(trainer=SimpleNamespace(callback_metrics={}), pl_module=None)
        self.assertFalse(other.exists())

    def test_no_framework_base_falls_back_to_object(self):
        if importlib.util.find_spec("lightning") is None and importlib.util.find_spec("pytorch_lightning") is None:
            self.assertIs(pl_mod._Base, object)


class TestHfBase(unittest.TestCase):
    def test_no_transformers_base_falls_back_to_object(self):
        if importlib.util.find_spec("transformers") is None:
            self.assertIs(hf_mod._Base, object)


if __name__ == "__main__":
    unittest.main()
