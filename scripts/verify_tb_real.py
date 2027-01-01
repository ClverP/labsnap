"""用真实 TensorBoard writer 验证 labsnap 的纯标准库解析器（一次性验证脚本，不进 CI）。

背景：tests/test_tb.py 的 19 个用例都是手工拼字节（自洽但不是真实产物），
tensorboardX 验证过的是 simple_value 路径。TF2 的 tf.summary.scalar 走
TensorProto（tensor）路径，一直没有真实文件验证 —— 这个脚本补上。

做法：
1. 用 tensorboard 自己的 EventFileWriter（真实 CRC 帧格式 + 真实 protobuf 序列化）
   写一个 event 文件，覆盖 5 种标量写法；
2. 用 labsnap.tb 的纯标准库解析器读回，逐一比对数值；
3. 全部通过打印 PASS，退出码 0；任何不符打印差异并退出码 1。

用法（需要临时装 tensorboard，labsnap 本体仍然是零依赖）：
    python scripts/verify_tb_real.py
"""

from __future__ import annotations

import shutil
import struct
import sys
import tempfile
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from labsnap.tb import find_event_files, iter_scalars, summarize  # noqa: E402

try:
    from tensorboard.compat.proto.event_pb2 import Event
    from tensorboard.compat.proto.summary_pb2 import Summary
    from tensorboard.compat.proto.tensor_pb2 import TensorProto
    from tensorboard.summary.writer.event_file_writer import EventFileWriter
    from tensorboard.util import tensor_util
except ImportError as exc:  # pragma: no cover
    print(f"缺少 tensorboard：{exc}\n先安装：pip install tensorboard")
    sys.exit(2)


def _f32(x: float) -> float:
    """float32 精度对齐：写进去的是 f32，读回来的比较也要在 f32 精度上比。"""
    return struct.unpack("<f", struct.pack("<f", x))[0]


def build_events() -> list[tuple[str, float, object]]:
    """返回 (tag, 期望值, Summary.Value)。期望值已按 float32 精度对齐。"""
    cases: list[tuple[str, float, object]] = []
    # 1) torch / tensorboardX 风格：simple_value
    cases.append(("simple/loss", _f32(0.5), Summary.Value(tag="simple/loss", simple_value=0.5)))

    # 2) TF2 标准路径：tf.make_tensor_proto 生成 TensorProto（真实 tf.summary.scalar 同款）
    tp_float = tensor_util.make_tensor_proto(1.5, dtype="float32", shape=[])
    cases.append(("tf2/float", _f32(1.5), Summary.Value(tag="tf2/float", tensor=tp_float)))

    # 3) double
    tp_double = tensor_util.make_tensor_proto(2.25, dtype="double", shape=[])
    cases.append(("tf2/double", 2.25, Summary.Value(tag="tf2/double", tensor=tp_double)))

    # 4) int
    tp_int = tensor_util.make_tensor_proto(7, dtype="int32", shape=[])
    cases.append(("tf2/int", 7.0, Summary.Value(tag="tf2/int", tensor=tp_int)))

    # 5) 显式 tensor_content（部分旧 writer / TPU 导出会把标量放进这里）：
    #    只放 tensor_content，不放 float_val，才能真正测到这条路径
    tp_content = TensorProto(dtype=1, tensor_content=struct.pack("<f", 3.75))
    cases.append(("tf2/tensor_content", _f32(3.75),
                  Summary.Value(tag="tf2/tensor_content", tensor=tp_content)))

    # 打印每个 case 的真实序列化形态，供 design-notes 记录
    for tag, expected, value in cases:
        kind = value.WhichOneof("value")
        if kind == "simple_value":
            print(f"  {tag}: simple_value={value.simple_value}")
        else:
            tensor = value.tensor
            fields = []
            if tensor.tensor_content:
                fields.append(f"tensor_content[{len(tensor.tensor_content)}B]")
            if tensor.float_val:
                fields.append(f"float_val{list(tensor.float_val)}")
            if tensor.double_val:
                fields.append(f"double_val{list(tensor.double_val)}")
            if tensor.int_val:
                fields.append(f"int_val{list(tensor.int_val)}")
            if tensor.int64_val:
                fields.append(f"int64_val{list(tensor.int64_val)}")
            print(f"  {tag}: dtype={tensor.dtype} {' '.join(fields) or '(空)'}")
    return cases


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="labsnap-tb-real-"))
    try:
        logdir = tmp / "events"
        logdir.mkdir()
        writer = EventFileWriter(str(logdir))
        cases = build_events()
        import time

        for i, (_tag, _expected, value) in enumerate(cases):
            event = Summary(value=[value])
            writer.add_event(Event(wall_time=time.time(), step=i, summary=event))
        writer.close()

        files = find_event_files(logdir)
        if len(files) != 1:
            print(f"FAIL：期望 1 个 event 文件，找到 {len(files)}")
            return 1
        points = list(iter_scalars(files[0]))
        got = {p.tag: p.value for p in points}
        print(f"\n解析到 {len(points)} 个标量点：")
        for p in points:
            print(f"  step={p.step}  {p.tag}  {p.value}")

        failures: list[str] = []
        for tag, expected, _value in cases:
            actual = got.get(tag)
            if actual is None:
                failures.append(f"{tag}: 未解析到（期望 {expected}）")
            elif abs(actual - expected) > 1e-6:
                failures.append(f"{tag}: 解析到 {actual}，期望 {expected}")
        summary = summarize(points)
        if len(summary) != len(cases):
            failures.append(f"summarize 返回 {len(summary)} 个 tag，期望 {len(cases)}")

        if failures:
            print("\nFAIL：")
            for f in failures:
                print(f"  - {f}")
            return 1
        print("\nPASS：5 种真实写法全部解析正确（含 TF2 tensor 路径与 tensor_content）")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
