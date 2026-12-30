"""write_metrics 的测试：原子写、稳定格式、不静默转换类型。"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from labsnap.metrics import write_metrics  # noqa: E402


class TestWriteMetrics(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.target = self.tmp / "metrics.json"

    def _read(self) -> dict:
        return json.loads(self.target.read_text(encoding="utf-8"))

    def test_dict_form(self):
        returned = write_metrics({"val_acc": 0.91, "final_loss": 0.12}, path=self.target)
        self.assertEqual(returned, self.target)
        self.assertEqual(self._read(), {"val_acc": 0.91, "final_loss": 0.12})

    def test_kwargs_form(self):
        write_metrics(val_acc=0.91, path=self.target)
        self.assertEqual(self._read(), {"val_acc": 0.91})

    def test_kwargs_override_dict(self):
        write_metrics({"val_acc": 0.1, "loss": 0.5}, path=self.target, val_acc=0.9)
        self.assertEqual(self._read(), {"val_acc": 0.9, "loss": 0.5})

    def test_keys_are_sorted_and_trailing_newline(self):
        write_metrics({"b": 2, "a": 1}, path=self.target)
        text = self.target.read_text(encoding="utf-8")
        self.assertLess(text.index('"a"'), text.index('"b"'))
        self.assertTrue(text.endswith("\n"))

    def test_overwrites_existing_file(self):
        write_metrics({"a": 1}, path=self.target)
        write_metrics({"b": 2}, path=self.target)
        self.assertEqual(self._read(), {"b": 2})

    def test_no_temp_files_left(self):
        write_metrics({"a": 1}, path=self.target)
        self.assertEqual(sorted(p.name for p in self.tmp.iterdir()), ["metrics.json"])

    def test_nested_structures_allowed(self):
        write_metrics({"per_class": {"cat": 0.8, "dog": 0.7}, "flag": True, "name": "run"}, path=self.target)
        self.assertEqual(self._read()["per_class"]["cat"], 0.8)

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            write_metrics({}, path=self.target)
        with self.assertRaises(ValueError):
            write_metrics(path=self.target)

    def test_non_mapping_first_arg_raises(self):
        with self.assertRaises(TypeError):
            write_metrics([("a", 1)], path=self.target)  # type: ignore[arg-type]

    def test_unserializable_value_raises_with_hint(self):
        with self.assertRaises(TypeError) as ctx:
            write_metrics({"tensor_like": object()}, path=self.target)
        self.assertIn("JSON", str(ctx.exception))
        self.assertFalse(self.target.exists())  # 失败时不能留下半截文件


if __name__ == "__main__":
    unittest.main()
