"""Rebuild src/graph.rs and docs/graph.tsv from the exact archived FlatBuffer.
Optional developer utility. The Rust program does not invoke Python.
"""
import hashlib
import math
from pathlib import Path

import numpy as np
import tflite as tf

ROOT = Path(__file__).resolve().parents[1]
DATA = (ROOT / "assets/dawan320.tflite").read_bytes()
SHA = "7cb66fdf65a66af6426661ff29e50c29b7722289f2295c4c17672c4fde9722e6"
if hashlib.sha256(DATA).hexdigest() != SHA:
    raise ValueError("This exporter specializes only the supplied dawan320.tflite")
model = tf.Model.GetRootAsModel(DATA, 0)
graph = model.Subgraphs(0)
ts = [graph.Tensors(i) for i in range(graph.TensorsLength())]
ops = [graph.Operators(i) for i in range(graph.OperatorsLength())]


def name(cls, v):
    return next(k for k, value in vars(cls).items() if value == v)


def code(op):
    return name(tf.BuiltinOperator, model.OperatorCodes(op.OpcodeIndex()).BuiltinCode())


def options(op):
    if not op.BuiltinOptionsType():
        return None
    table = op.BuiltinOptions()
    data = getattr(tf, name(tf.BuiltinOptions, op.BuiltinOptionsType()))()
    data.Init(table.Bytes, table.Pos)
    return data


def ids(op):
    return list(map(int, op.InputsAsNumpy())), list(map(int, op.OutputsAsNumpy()))


def shape(i):
    return list(map(int, ts[i].ShapeAsNumpy())) if ts[i].ShapeLength() else []


def buf(i):
    return model.Buffers(ts[i].Buffer()).DataAsNumpy()


def ints(i):
    assert ts[i].Type() == tf.TensorType.INT32
    return buf(i).view("<i4").tolist()


def ref(i):
    return "images" if i == 0 else f"&t{i}"


def lower(op):
    """Fold only constant shape/index inputs. Retain the original output tensor IDs."""
    k, opt = code(op), options(op)
    ins, outs = ids(op)
    a = ref(ins[0])
    s = shape(ins[0])
    b = ref(ins[1]) if len(ins) > 1 else ""
    if k == "PAD":
        assert ints(ins[1]) == [0, 0, 1, 1, 1, 1, 0, 0]
        return f"pad({a}, {s[1:]})"
    if k in ["CONV_2D", "DEPTHWISE_CONV_2D"]:
        assert opt.StrideW() == opt.StrideH() and opt.DilationWFactor() == opt.DilationHFactor() == 1
        assert (opt.Padding(), opt.StrideW()) in [(0, 1), (1, 2)]
        assert opt.FusedActivationFunction() == 0
        kernel = shape(ins[1])[1]
        assert kernel == shape(ins[1])[2] and kernel in (1, 3)
        args = f"{a}, {b}, {ref(ins[2])}, {s[1:]}"
        if k == "DEPTHWISE_CONV_2D":
            assert opt.DepthMultiplier() == 1 and kernel == 3 and opt.StrideW() == 1
            return f"depthwise({args})"
        if shape(ins[1])[-1] != s[3]:
            # Op 140 is a grouped Conv2D storing a single channel per filter.
            assert shape(ins[1]) == [s[3], 3, 3, 1] and opt.StrideW() == 1
            return (f"depthwise({a}, &transpose({b}, {shape(ins[1])}, [3, 1, 2, 0]), "
                    f"{ref(ins[2])}, {s[1:]})")
        return f"conv({args}, {kernel}, {opt.StrideW()})"
    if k == "LOGISTIC":
        return f"logistic({a})"
    if k in ("ADD", "MUL", "SUB"):
        opchar = {"ADD": "+", "MUL": "*", "SUB": "-"}[k]
        assert opt.FusedActivationFunction() == 0
        assert math.prod(s) % math.prod(shape(ins[1])) == 0
        return f"pair({a}, {b}, |x, y| x {opchar} y)"
    if k == "SPLIT_V":
        axis, lengths = ints(ins[2])[0], ints(ins[1])
        chunks = [n * math.prod(s[axis+1:]) for n in lengths]
        assert sum(lengths) == s[axis]
        return f"split({a}, {chunks})"
    if k == "CONCATENATION":
        outer = math.prod(s[:opt.Axis()])
        assert opt.FusedActivationFunction() == 0
        return "concat(&[" + ", ".join(map(ref, ins)) + f"], {outer})"
    if k == "MAX_POOL_2D":
        assert opt.FilterWidth() == opt.FilterHeight() == 5 and opt.Padding() == 0
        assert opt.StrideW() == opt.StrideH() == 1 and opt.FusedActivationFunction() == 0
        return f"pool5({a}, {s[1:]})"
    if k == "TRANSPOSE":
        return f"transpose({a}, {s}, {ints(ins[1])})"
    if k == "RESHAPE":
        assert math.prod(s) == math.prod(shape(outs[0]))
        return f"t{ins[0]}" if last[ins[0]] == index else f"t{ins[0]}.clone()"
    if k == "BATCH_MATMUL":
        assert opt.AdjX() != opt.AdjY() and s[0] == 1
        return f"batch_matmul({a}, {b}, {s[1:]}, {str(opt.AdjX()).lower()})"
    if k == "SOFTMAX":
        assert opt.Beta() == 1.0
        return f"softmax({a}, {s[-1]})"
    if k == "RESIZE_NEAREST_NEIGHBOR":
        assert ints(ins[1]) == [2*s[1], 2*s[2]] and not opt.AlignCorners() and not opt.HalfPixelCenters()
        return f"upsample2({a}, {s[1:]})"
    if k == "STRIDED_SLICE":
        lo, hi = ints(ins[1])[1] * s[2], ints(ins[2])[1] * s[2]
        assert s == [1, 4, 2100] and ints(ins[3]) == [1, 1, 1] and hi - lo == 4200
        return f"t{ins[0]}[{lo}..{hi}].to_vec()"
    raise ValueError(k)


last = {t: i for i, o in enumerate(ops) for t in ids(o)[0]}
lines = [
    "// 由 tools/export_graph.py 从附件中的 TFLite 图生成。tN 对应原图第 N 号张量。",
    "// 参数以 (字节偏移, f32 元素数) 定位。索引和形状常量已折叠。",
    "use super::kernels::*;",
    "",
    "#[rustfmt::skip]",
    "pub(super) fn forward(blob: &[u8], images: &[f32]) -> Vec<f32> {",
]
table = ["index\top\tinputs\toutputs\toutput_shapes\toutput_names"]
base = np.frombuffer(DATA, dtype="u1").ctypes.data
loaded = set()
for index, op in enumerate(ops):
    inputs, outputs = ids(op)
    table.append("\t".join([str(index), code(op), str(inputs), str(outputs),
                            str([shape(j) for j in outputs]),
                            " | ".join(ts[j].Name().decode() for j in outputs)]))
    lines.append(f"    // {index:03} {code(op)}  " + ", ".join(str(shape(j)) for j in outputs))
    for t in inputs:
        if 0 < t < 204 and t not in loaded and ts[t].Type() == tf.TensorType.FLOAT32:
            arr = buf(t)
            start = arr.ctypes.data - base
            n = math.prod(shape(t))
            assert arr.nbytes == n * 4 and 0 < start < len(DATA)
            lines.append(f"    let t{t} = coefficients(blob, {start}, {n});")
            loaded.add(t)
    names = [f"t{t}" for t in outputs]
    lhs = names[0] if len(names) == 1 else "[" + ", ".join(names) + "]"
    lines.append(f"    let {lhs} = {lower(op)};")
    expired = [t for t in dict.fromkeys(inputs) if t > 0 and last[t] == index
               and ts[t].Type() == tf.TensorType.FLOAT32 and code(op) != "RESHAPE"]
    for t in expired:
        lines.append(f"    drop(t{t});")
lines += ["    t548", "}"]
(ROOT / "src/graph.rs").write_text("\n".join(lines) + "\n", encoding="utf-8")
(ROOT / "docs/graph.tsv").write_text("\n".join(table) + "\n", encoding="utf-8")
