"""Gemm geometry, integer arithmetic and schema-version contracts."""

import json
import os
from pathlib import Path
import subprocess
import sys

import _schema_runtime as schema_runtime
import numpy as np
import onnx
import pytest
from onnx.reference import ReferenceEvaluator


def _gemm_rank_cases():
    yield "Gemm", {
        "x": np.arange(1, 13, dtype=np.float32).reshape(2, 2, 3),
        "w": np.array([[1, 2], [3, 4]], np.float32),
        "bias": np.array([0.5, -0.5], np.float32),
    }, {"transA": 1}, (
        np.array([13.5, 17.5, 17.5, 23.5, 21.5, 29.5,
                  37.5, 53.5, 41.5, 59.5, 45.5, 65.5], np.float32).reshape(2, 3, 2),
    )


GEMM_RANK_CASES = list(_gemm_rank_cases())


@pytest.mark.parametrize("op,feeds,attrs,expected", GEMM_RANK_CASES, ids=[case[0] for case in GEMM_RANK_CASES])
def test_gemm_rank_goldens_match_onnx_reference(op, feeds, attrs, expected):
    schema_runtime.check_reference(op, feeds, attrs, expected, opset=29)


@pytest.mark.parametrize("eager", [False, True])
@pytest.mark.parametrize("op,feeds,attrs,expected", GEMM_RANK_CASES, ids=[case[0] for case in GEMM_RANK_CASES])
def test_gemm_rank_mlx_against_reference(op, feeds, attrs, expected, eager, monkeypatch, tmp_path):
    schema_runtime.check_mlx(op, feeds, attrs, expected, eager, monkeypatch, tmp_path, opset=29)


def _integer_gemm_case(dtype, case):
    if case == "batched-transposes":
        feeds = {"a": np.arange(1, 13, dtype=dtype).reshape(2, 2, 3),
                 "b": np.array([[1, 3], [2, 4]], dtype),
                 "c": np.array([1, 2], dtype)}
        attrs = {"transA": 1, "transB": 1, "alpha": 2.0, "beta": -1.0}
    elif case in {"vector", "full-width"}:
        large = ((2**62 + 1) if dtype == np.int64 else (2**63 + 1)
                 ) if case == "full-width" else 2**25 + 1
        feeds = {"a": np.array([large, 2], dtype),
                 "b": np.ones((2, 1), dtype),
                 "c": np.array([np.iinfo(dtype).max], dtype)}
        attrs = {"transA": 1, "beta": 0.0}
    elif case == "zero-k":
        feeds = {"a": np.empty((2, 0), dtype), "b": np.empty((0, 3), dtype),
                 "c": np.array([1, 2, 3], dtype)}
        attrs = {}
    else:
        feeds = {"a": np.zeros((4, 2), dtype), "b": np.empty((2, 0), dtype),
                 "c": np.empty((0,), dtype)}
        attrs = {}
    a, b = feeds["a"].astype(object), feeds["b"].astype(object)
    if attrs.get("transA") and a.ndim > 1:
        a = a.swapaxes(-1, -2)
    if attrs.get("transB"):
        b = b.T
    expected = a @ b * int(attrs.get("alpha", 1))
    if attrs.get("beta", 1) != 0:
        expected = expected + feeds["c"].astype(object) * int(attrs.get("beta", 1))
    return feeds, attrs, expected.astype(dtype)


INTEGER_CASES = [(dtype, case) for dtype in [np.int32, np.uint32, np.int64, np.uint64]
                 for case in ["batched-transposes", "vector", "zero-k", "empty-width"]]
INTEGER_CASES += [(dtype, "full-width") for dtype in [np.int64, np.uint64]]


@pytest.mark.parametrize("dtype,case", INTEGER_CASES[:16])
def test_gemm29_integer_oracle_matches_onnx_reference(dtype, case):
    if onnx.defs.onnx_opset_version() < 29:
        pytest.skip("ONNX reference schemas stop before opset 29; install ONNX from main")
    feeds, attrs, expected = _integer_gemm_case(dtype, case)
    actual = ReferenceEvaluator(schema_runtime.model("Gemm", feeds, attrs, opset=29)).run(None, feeds)[0]
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("eager", [False, True])
@pytest.mark.parametrize("dtype,case", INTEGER_CASES)
def test_gemm29_integer_exact_oracle(dtype, case, eager,
                                   monkeypatch, tmp_path):
    monkeypatch.setenv("ONNXRUNTIME_EP_MLX_NO_COMPILE", "1" if eager else "0")
    feeds, attrs, expected = _integer_gemm_case(dtype, case)
    session = schema_runtime.session(schema_runtime.model("Gemm", feeds, attrs, opset=29).SerializeToString(),
                       profile=tmp_path / "integer-gemm")
    actual = session.run(None, feeds)[0]
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == expected.dtype
    schema_runtime.assert_mlx_profile(session)


@pytest.mark.parametrize("tracing", [False, True], ids=["untraced", "traced"])
def test_widened_weight_gemms_keep_distinct_widths(tracing, tmp_path):
    child = r"""
import sys

import numpy as np
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

import _schema_runtime as runtime

ort.register_execution_provider_library("MLXExecutionProvider", sys.argv[1])
x = np.array([[1, 2, 3, 4]], np.float32)
nodes, initializers, outputs = [], [], []
expected = []
for suffix, width in [("wide", 8), ("narrow", 4)]:
    w, cast, y = (f"{name}_{suffix}" for name in ("w", "cast", "y"))
    weights = np.arange(4 * width, dtype=np.float16).reshape(4, width)
    initializers.append(numpy_helper.from_array(weights, w))
    nodes.extend([
        helper.make_node("Cast", [w], [cast], to=TensorProto.FLOAT),
        helper.make_node("Gemm", ["x", cast], [y], name=y),
    ])
    outputs.append(helper.make_tensor_value_info(y, TensorProto.FLOAT, [1, width]))
    expected.append(x @ weights.astype(np.float32))
nodes.append(helper.make_node("Concat", [y.name for y in outputs], ["joined"], axis=1))
expected.append(np.concatenate(expected, axis=1))
outputs.append(helper.make_tensor_value_info("joined", TensorProto.FLOAT, expected[-1].shape))
graph = helper.make_graph(nodes, "distinct_widened_weights", [
    helper.make_tensor_value_info("x", TensorProto.FLOAT, x.shape),
], outputs, initializer=initializers)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 23)], ir_version=11)
session = runtime.session(model.SerializeToString(), profile=sys.argv[2])
for actual, oracle in zip(session.run(None, {"x": x}), expected, strict=True):
    np.testing.assert_array_equal(actual, oracle)
runtime.assert_mlx_profile(session)
"""
    trace = tmp_path / "gemm.json"
    env = {**os.environ, "ONNXRUNTIME_EP_MLX_NO_COMPILE": "1"}
    env.pop("ONNXRUNTIME_EP_MLX_TRACE", None)
    env.pop("ONNXRUNTIME_EP_MLX_SIGNPOST", None)
    if tracing:
        env["ONNXRUNTIME_EP_MLX_TRACE"] = str(trace)
    subprocess.run(
        [sys.executable, "-c", child, os.environ["ONNXRUNTIME_MLX_EP_LIB"],
         str(tmp_path / "gemm_profile")],
        cwd=Path(__file__).parent, env=env, check=True, timeout=120,
    )
    if tracing:
        events = json.loads(trace.read_text())
        claims = [event["args"] for event in events if event["name"] == "mlx.getcapability"]
        assert any(c["claimed"] == 5 and c["fused_subgraphs"] == 1 for c in claims)
        projections = {
            event["args"]["node"]
            for event in events
            if event["name"] == "Gemm" and event.get("args", {}).get("kernel_variant")
            == "mlx_half_weight_gemv"
        }
        assert projections == {"y_wide", "y_narrow"}
    else:
        assert not trace.exists()
