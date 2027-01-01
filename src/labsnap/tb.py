"""纯标准库读 TensorBoard 的 `events.out.tfevents.*` 文件。

为什么手写而不引依赖：
- tensorboard / tensorflow 是几百 MB 级的依赖，为了"读几个标量"装它不值；
- 文件格式本身并不复杂，三层：
  1. TFRecord 容器：长度(8B) + 长度掩码CRC(4B) + 数据 + 数据掩码CRC(4B)
  2. CRC32C（Castagnoli 多项式 0x82F63B78），校验收到的字节没有损坏
  3. 数据是 protobuf 的 Event 消息，标量在 Event.summary.value[i] 里
     要么是 simple_value（float32，PyTorch SummaryWriter 走这条），
     要么是 tensor（TF2 的 tf.summary.scalar 走这条：TensorProto 的 float_val / double_val /
     int_val(packed varint) / tensor_content —— 真实产物形态见 scripts/verify_tb_real.py）

只支持标量（simple_value / tensor 中的 float、double、int）。
直方图、图像、音频、计算图等一律跳过 —— 我们只用它来"看数"。
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from .i18n import t

EVENTS_GLOB = "events.out.tfevents*"

_CRC32C_POLY = 0x82F63B78
_CRC32C_TABLE = []
for _i in range(256):
    _c = _i
    for _ in range(8):
        _c = (_c >> 1) ^ _CRC32C_POLY if _c & 1 else _c >> 1
    _CRC32C_TABLE.append(_c)


class TfEventError(ValueError):
    """事件文件格式错误（截断、CRC 不匹配、protobuf 解不动）。"""


def crc32c(data: bytes) -> int:
    """Castagnoli CRC32C。纯 Python 查表实现，够快（MB/s 级）。"""
    crc = 0xFFFFFFFF
    table = _CRC32C_TABLE
    for byte in data:
        crc = table[(crc ^ byte) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF


def masked_crc32c(data: bytes) -> int:
    """TFRecord 用的"掩码 CRC"：把 CRC 位旋转后加常数，防止 CRC 恰好等于长度等误判。"""
    crc = crc32c(data)
    return (((crc >> 15) | (crc << 17)) + 0xA282EAD8) & 0xFFFFFFFF


def iter_tfrecords(data: bytes, *, verify_crc: bool = True) -> Iterator[bytes]:
    """按 TFRecord 格式切出每一条记录。CRC 不匹配抛 TfEventError。"""
    pos = 0
    total = len(data)
    while pos < total:
        if pos + 12 > total:
            raise TfEventError(t(f"TFRecord 头被截断（偏移 {pos}）", f"truncated TFRecord header at offset {pos}"))
        length = struct.unpack_from("<Q", data, pos)[0]
        length_crc = struct.unpack_from("<I", data, pos + 8)[0]
        if verify_crc and length_crc != masked_crc32c(data[pos : pos + 8]):
            raise TfEventError(t(f"长度字段 CRC 不匹配（偏移 {pos}）", f"length CRC mismatch at offset {pos}"))
        pos += 12
        if pos + length + 4 > total:
            raise TfEventError(t(f"记录体被截断（需要 {length} 字节，偏移 {pos}）", f"truncated record body (need {length} bytes at offset {pos})"))
        record = data[pos : pos + length]
        pos += length
        data_crc = struct.unpack_from("<I", data, pos)[0]
        if verify_crc and data_crc != masked_crc32c(record):
            raise TfEventError(t(f"记录体 CRC 不匹配（偏移 {pos - length}）", f"record CRC mismatch at offset {pos - length}"))
        pos += 4
        yield record


# --------------------------------------------------------------------------- protobuf 最小解码


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while True:
        if pos >= len(buf):
            raise TfEventError(t("varint 被截断", "truncated varint"))
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return result, pos
        shift += 7
        if shift > 70:
            raise TfEventError(t("varint 过长", "varint too long"))


def _iter_fields(buf: bytes) -> Iterator[tuple[int, int, Any]]:
    """遍历 protobuf 消息的所有字段：产出 (field_no, wire_type, value)。

    wire_type: 0 varint→int，1 fixed64→8字节，2 长度前缀→bytes，5 fixed32→4字节。
    其余类型（只用在对标量无意义的字段上）直接跳过。
    """
    pos = 0
    while pos < len(buf):
        key, pos = _read_varint(buf, pos)
        field, wire = key >> 3, key & 7
        if wire == 0:
            value, pos = _read_varint(buf, pos)
            yield field, wire, value
        elif wire == 1:
            if pos + 8 > len(buf):
                raise TfEventError(t("fixed64 被截断", "truncated fixed64"))
            yield field, wire, buf[pos : pos + 8]
            pos += 8
        elif wire == 2:
            length, pos = _read_varint(buf, pos)
            if pos + length > len(buf):
                raise TfEventError(t("长度前缀字段被截断", "truncated length-delimited field"))
            yield field, wire, buf[pos : pos + length]
            pos += length
        elif wire == 5:
            if pos + 4 > len(buf):
                raise TfEventError(t("fixed32 被截断", "truncated fixed32"))
            yield field, wire, buf[pos : pos + 4]
            pos += 4
        else:
            raise TfEventError(t(f"不支持的 protobuf wire type {wire}", f"unsupported protobuf wire type {wire}"))


def _packed_floats(wire: int, value: Any) -> list[float]:
    """repeated float 在 proto3 下默认打包成一段 bytes；老写法是逐个 fixed32。两种都认。"""
    raw = value if wire == 2 else value
    count = len(raw) // 4
    return list(struct.unpack(f"<{count}f", raw[: count * 4])) if count else []


def _packed_doubles(wire: int, value: Any) -> list[float]:
    raw = value
    count = len(raw) // 8
    return list(struct.unpack(f"<{count}d", raw[: count * 8])) if count else []


def _packed_varints(raw: bytes) -> list[int]:
    """packed repeated int32/int64：一段 bytes 里连续的 varint（proto3 默认打包）。"""
    out: list[int] = []
    pos = 0
    while pos < len(raw):
        value, pos = _read_varint(raw, pos)
        out.append(value)
    return out


def _scalar_from_tensor(buf: bytes) -> float | None:
    """从 TensorProto 里取第一个标量（TF2 的 tf.summary.scalar 写的是这个）。

    字段号（TensorProto）：1 dtype, 4 tensor_content, 5 float_val, 6 double_val,
    7 int_val, 8 int64_val。
    注意 proto3 会把 repeated 数值字段打包成一段 bytes（wire 2）——
    真实 TF 文件里 int_val 就是 packed varint，只认 wire 0 会漏（真实验证抓出过）。
    tensor_content 的字段号是 4 不是 9 —— 真实 tensorboard 2.22 产物实测确认。
    """
    dtype: int | None = None
    floats: list[float] = []
    doubles: list[float] = []
    ints: list[int] = []
    tensor_content: bytes = b""
    for field, wire, value in _iter_fields(buf):
        if field == 1 and wire == 0:
            dtype = value
        elif field == 5:  # float_val
            if wire == 5:
                floats.append(struct.unpack("<f", value)[0])
            else:
                floats.extend(_packed_floats(wire, value))
        elif field == 6:  # double_val
            if wire == 1:
                doubles.append(struct.unpack("<d", value)[0])
            else:
                doubles.extend(_packed_doubles(wire, value))
        elif field == 7:  # int_val
            if wire == 0:
                ints.append(value)
            else:
                ints.extend(_packed_varints(value))
        elif field == 8:  # int64_val
            if wire == 0:
                ints.append(value)
            else:
                ints.extend(_packed_varints(value))
        elif field == 4:  # tensor_content（标量场景是按 dtype 打包的原始字节）
            tensor_content = value
    if dtype == 1 and floats:  # DT_FLOAT
        return floats[0]
    if dtype == 1 and tensor_content:
        return _packed_floats(2, tensor_content)[0]
    if dtype == 2 and doubles:  # DT_DOUBLE
        return doubles[0]
    if dtype == 2 and tensor_content:
        return _packed_doubles(2, tensor_content)[0]
    if dtype in (3, 9) and ints:  # DT_INT32 / DT_INT64
        return float(ints[0])
    return None


@dataclass
class ScalarPoint:
    step: int
    tag: str
    value: float
    wall_time: float = 0.0


def parse_event_record(record: bytes) -> tuple[float, int, list[ScalarPoint]]:
    """解一条 Event 记录，返回 (wall_time, step, 标量点列表)。解析失败抛 TfEventError。"""
    wall_time = 0.0
    step = 0
    points: list[ScalarPoint] = []

    for field, wire, value in _iter_fields(record):
        if field == 1 and wire == 1:
            wall_time = struct.unpack("<d", value)[0]
        elif field == 2 and wire == 0:
            step = value
        elif field == 5 and wire == 2:  # summary
            for s_field, s_wire, s_value in _iter_fields(value):
                if s_field != 1 or s_wire != 2:
                    continue
                tag = ""
                scalar: float | None = None
                for v_field, v_wire, v_value in _iter_fields(s_value):
                    if v_field == 1 and v_wire == 2:
                        tag = v_value.decode("utf-8", "replace")
                    elif v_field == 2 and v_wire == 5:
                        scalar = struct.unpack("<f", v_value)[0]
                    elif v_field == 8 and v_wire == 2 and scalar is None:
                        scalar = _scalar_from_tensor(v_value)
                if tag and scalar is not None:
                    points.append(ScalarPoint(step=step, tag=tag, value=scalar, wall_time=wall_time))
    return wall_time, step, points


def iter_scalars(path: Path | str) -> Iterator[ScalarPoint]:
    """读一个 event 文件，逐条产出标量点。"""
    data = Path(path).read_bytes()
    for record in iter_tfrecords(data):
        _, _, points = parse_event_record(record)
        yield from points


def find_event_files(target: Path | str) -> list[Path]:
    """target 可以是单个文件，也可以是目录（递归找 events.out.tfevents*）。"""
    target = Path(target)
    if target.is_file():
        return [target]
    if target.is_dir():
        return sorted(p for p in target.rglob(EVENTS_GLOB) if p.is_file())
    raise FileNotFoundError(t(f"路径不存在：{target}", f"path does not exist: {target}"))


def summarize(points: Iterator[ScalarPoint] | list[ScalarPoint]) -> dict[str, dict[str, Any]]:
    """按 tag 聚合成：点数、最后 step、最后值、最小、最大。

    "最后"按 step 最大取；同 step 取后出现的（后写覆盖先写，和 TensorBoard 显示一致）。
    """
    tags: dict[str, dict[str, Any]] = {}
    for point in points:
        entry = tags.get(point.tag)
        if entry is None:
            tags[point.tag] = {
                "count": 1,
                "last_step": point.step,
                "last_value": point.value,
                "min": point.value,
                "max": point.value,
            }
            continue
        entry["count"] += 1
        entry["min"] = min(entry["min"], point.value)
        entry["max"] = max(entry["max"], point.value)
        if point.step >= entry["last_step"]:
            entry["last_step"] = point.step
            entry["last_value"] = point.value
    return tags
