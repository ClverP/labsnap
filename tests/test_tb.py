"""tb 模块测试：自己拼 TFRecord + protobuf 字节做合成文件（不依赖 tensorflow）。"""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from labsnap.tb import (  # noqa: E402
    TfEventError,
    crc32c,
    find_event_files,
    iter_scalars,
    iter_tfrecords,
    masked_crc32c,
    parse_event_record,
    summarize,
)

# ----------------------------------------------------------------- 最小 protobuf 编码器


def _varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _f_varint(no: int, v: int) -> bytes:
    return _varint((no << 3) | 0) + _varint(v)


def _f_len(no: int, b: bytes) -> bytes:
    return _varint((no << 3) | 2) + _varint(len(b)) + b


def _f_f32(no: int, v: float) -> bytes:
    return _varint((no << 3) | 5) + struct.pack("<f", v)


def _f_f64(no: int, v: float) -> bytes:
    return _varint((no << 3) | 1) + struct.pack("<d", v)


def _f_str(no: int, s: str) -> bytes:
    return _f_len(no, s.encode("utf-8"))


def _tfrecord(payload: bytes) -> bytes:
    head = struct.pack("<Q", len(payload))
    return (
        head
        + struct.pack("<I", masked_crc32c(head))
        + payload
        + struct.pack("<I", masked_crc32c(payload))
    )


def _event(wall: float, step: int, summary: bytes | None = None, file_version: str | None = None) -> bytes:
    b = _f_f64(1, wall) + _f_varint(2, step)
    if file_version is not None:
        b += _f_str(3, file_version)
    if summary is not None:
        b += _f_len(5, summary)
    return b


def _value_simple(tag: str, value: float) -> bytes:
    return _f_str(1, tag) + _f_f32(2, value)


def _value_tensor(tag: str, value: float, dtype: int = 1) -> bytes:
    if dtype == 1:
        tensor = _f_varint(1, 1) + _f_len(5, struct.pack("<f", value))  # float_val packed
    elif dtype == 2:
        tensor = _f_varint(1, 2) + _f_len(6, struct.pack("<d", value))  # double_val packed
    else:
        tensor = _f_varint(1, dtype) + _f_varint(7, int(value))  # int_val unpacked
    return _f_str(1, tag) + _f_len(8, tensor)


def _varint(value: int) -> bytes:
    out = bytearray()
    while True:
        b = value & 0x7F
        value >>= 7
        if value:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _value_tensor_packed_int(tag: str, value: int, dtype: int = 3) -> bytes:
    # proto3 默认把 repeated int32/int64 打包成一段 bytes（field 7/8, wire 2）；
    # 真实 TF2 文件就是这个形态 —— 只认 unpacked varint 会漏（scripts/verify_tb_real.py 抓出）
    payload = _f_varint(1, dtype) + _f_len(7, _varint(int(value)))
    return _f_str(1, tag) + _f_len(8, payload)


def _value_tensor_int64(tag: str, value: int) -> bytes:
    payload = _f_varint(1, 9) + _f_len(8, _varint(int(value)))  # int64_val = field 8, DT_INT64=9
    return _f_str(1, tag) + _f_len(8, payload)


def _value_tensor_content(tag: str, value: float) -> bytes:
    # tensor_content 在 TensorProto 里是 field 4（真实 tensorboard 2.22 产物实测确认），
    # 标量场景是按 dtype 打包的原始字节
    payload = _f_varint(1, 1) + _f_len(4, struct.pack("<f", value))
    return _f_str(1, tag) + _f_len(8, payload)


def _value_histogram_only(tag: str) -> bytes:
    # tag + histo(field 5) 非标量：应被跳过
    return _f_str(1, tag) + _f_len(5, b"\x08\x01")


def _summary(*values: bytes) -> bytes:
    return b"".join(_f_len(1, v) for v in values)


class TestCrc(unittest.TestCase):
    def test_known_vector(self):
        self.assertEqual(crc32c(b"123456789"), 0xE3069283)

    def test_masked_empty(self):
        self.assertEqual(masked_crc32c(b""), 0xA282EAD8)

    def test_masked_formula(self):
        data = b"hello"
        crc = crc32c(data)
        expected = (((crc >> 15) | (crc << 17)) + 0xA282EAD8) & 0xFFFFFFFF
        self.assertEqual(masked_crc32c(data), expected)


class TestTfRecord(unittest.TestCase):
    def test_reads_records(self):
        data = _tfrecord(b"abc") + _tfrecord(b"defg")
        self.assertEqual(list(iter_tfrecords(data)), [b"abc", b"defg"])

    def test_bad_crc_raises(self):
        data = bytearray(_tfrecord(b"abc"))
        data[-1] ^= 0xFF
        with self.assertRaises(TfEventError):
            list(iter_tfrecords(bytes(data)))

    def test_truncated_raises(self):
        data = _tfrecord(b"abcdef")[:-3]
        with self.assertRaises(TfEventError):
            list(iter_tfrecords(data))


class TestEventParse(unittest.TestCase):
    def test_simple_value(self):
        rec = _event(100.0, 3, _summary(_value_simple("train/loss", 0.5)))
        wall, step, points = parse_event_record(rec)
        self.assertAlmostEqual(wall, 100.0)
        self.assertEqual(step, 3)
        self.assertEqual([(p.tag, p.value, p.step) for p in points], [("train/loss", 0.5, 3)])

    def test_tensor_values(self):
        rec = _event(
            1.0, 7,
            _summary(
                _value_tensor("acc", 0.25, dtype=1),
                _value_tensor("double_metric", 0.75, dtype=2),
                _value_tensor("count", 5, dtype=3),
            ),
        )
        _, _, points = parse_event_record(rec)
        got = {p.tag: p.value for p in points}
        self.assertAlmostEqual(got["acc"], 0.25)
        self.assertAlmostEqual(got["double_metric"], 0.75)
        self.assertEqual(got["count"], 5.0)

    def test_tensor_packed_int_and_int64(self):
        rec = _event(
            1.0, 8,
            _summary(
                _value_tensor_packed_int("packed_int", 7),
                _value_tensor_int64("big_int64", 123),
            ),
        )
        _, _, points = parse_event_record(rec)
        got = {p.tag: p.value for p in points}
        self.assertEqual(got["packed_int"], 7.0)
        self.assertEqual(got["big_int64"], 123.0)

    def test_tensor_content_scalar(self):
        rec = _event(1.0, 9, _summary(_value_tensor_content("content_only", 3.75)))
        _, _, points = parse_event_record(rec)
        self.assertEqual(len(points), 1)
        self.assertAlmostEqual(points[0].value, 3.75)

    def test_non_scalar_values_skipped(self):
        rec = _event(1.0, 1, _summary(_value_histogram_only("hist"), _value_simple("loss", 1.0)))
        _, _, points = parse_event_record(rec)
        self.assertEqual([p.tag for p in points], ["loss"])

    def test_file_version_event(self):
        rec = _event(0.0, 0, file_version="brain.Event:2")
        _, _, points = parse_event_record(rec)
        self.assertEqual(points, [])


class TestIterAndSummarize(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.file = self.tmp / "events.out.tfevents.1700000000.host"
        events = [
            _event(0.0, 0, file_version="brain.Event:2"),
            _event(10.0, 1, _summary(_value_simple("loss", 1.0), _value_simple("acc", 0.5))),
            _event(20.0, 2, _summary(_value_simple("loss", 0.5), _value_simple("acc", 0.7))),
            _event(30.0, 3, _summary(_value_simple("loss", 0.25), _value_simple("acc", 0.9))),
        ]
        self.file.write_bytes(b"".join(_tfrecord(e) for e in events))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_iter_scalars(self):
        points = list(iter_scalars(self.file))
        self.assertEqual(len(points), 6)
        self.assertEqual(points[0].tag, "loss")

    def test_summarize(self):
        tags = summarize(list(iter_scalars(self.file)))
        self.assertEqual(tags["loss"]["count"], 3)
        self.assertEqual(tags["loss"]["last_step"], 3)
        self.assertAlmostEqual(tags["loss"]["last_value"], 0.25)
        self.assertAlmostEqual(tags["loss"]["min"], 0.25)
        self.assertAlmostEqual(tags["loss"]["max"], 1.0)
        self.assertAlmostEqual(tags["acc"]["last_value"], 0.9)

    def test_summarize_same_step_last_wins(self):
        from labsnap.tb import ScalarPoint

        pts = [ScalarPoint(1, "x", 0.1), ScalarPoint(1, "x", 0.2)]
        self.assertAlmostEqual(summarize(pts)["x"]["last_value"], 0.2)

    def test_find_event_files_dir_recursive(self):
        sub = self.tmp / "sub"
        sub.mkdir()
        (sub / "events.out.tfevents.99.host").write_bytes(b"")
        files = find_event_files(self.tmp)
        self.assertEqual(len(files), 2)

    def test_find_missing(self):
        with self.assertRaises(FileNotFoundError):
            find_event_files(self.tmp / "nope")


class TestCli(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.ev = self.tmp / "run" / "events.out.tfevents.1.h"
        self.ev.parent.mkdir()
        events = [
            _event(0.0, 0, file_version="brain.Event:2"),
            _event(1.0, 1, _summary(_value_simple("train/loss", 2.0), _value_simple("val/acc", 0.5))),
            _event(2.0, 2, _summary(_value_simple("train/loss", 1.0), _value_simple("val/acc", 0.8))),
        ]
        self.ev.write_bytes(b"".join(_tfrecord(e) for e in events))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _cli(self, *args: str) -> subprocess.CompletedProcess:
        env = os.environ.copy()
        env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
        env["PYTHONIOENCODING"] = "utf-8"
        return subprocess.run(
            [sys.executable, "-m", "labsnap", *args],
            cwd=str(self.tmp), capture_output=True, text=True, encoding="utf-8", env=env,
        )

    def test_tb_table(self):
        r = self._cli("tb", str(self.tmp))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("train/loss", r.stdout)
        self.assertIn("val/acc", r.stdout)

    def test_tb_json_and_tag_filter(self):
        r = self._cli("tb", str(self.ev), "--json", "--tag", "loss")
        self.assertEqual(r.returncode, 0, r.stderr)
        payload = json.loads(r.stdout)
        self.assertEqual({p["tag"] for p in payload["points"]}, {"train/loss"})
        self.assertEqual(len(payload["points"]), 2)

    def test_tb_missing_path(self):
        r = self._cli("tb", str(self.tmp / "nope"))
        self.assertEqual(r.returncode, 2)

    def test_tb_corrupt_file(self):
        bad = self.tmp / "pos"
        (bad / "events.out.tfevents.bad").parent.mkdir(parents=True, exist_ok=True)
        (bad / "events.out.tfevents.bad").write_bytes(b"\xff" * 20)
        r = self._cli("tb", str(bad))
        self.assertEqual(r.returncode, 2)
        self.assertIn("解析失败", r.stderr)


if __name__ == "__main__":
    unittest.main()
