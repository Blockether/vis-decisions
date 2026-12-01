"""Check that an INT8 archive preserves inputs and identifies its FP32 source."""

import json
from zipfile import ZipFile

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper, numpy_helper

from scripts.quantize_decision import _inventory, quantize_bundle
from scripts.report_decision_quantization import report


def test_quantize_bundle(tmp_path):
    source = tmp_path / "fp32"
    source.mkdir()
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["input", "weight"], ["output"])],
        "classifier",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 2])],
        [numpy_helper.from_array(np.eye(2, dtype=np.float32), "weight")],
    )
    graph_path = source / "model.onnx"
    onnx.save(
        helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10
        ),
        graph_path,
    )
    original = _inventory(graph_path)
    (source / "LICENSE.txt").write_text("test license")
    (source / "PROVENANCE.json").write_text(
        json.dumps(
            {
                "kind": "inference",
                "format": "onnx",
                "precision": "fp32",
                "files": {"model.onnx": original},
            }
        )
    )
    sha = "a" * 64
    (source / ".vis-verified").write_text(sha)
    archive_path = tmp_path / "variant.zip"
    with pytest.raises(ValueError, match="does not match"):
        quantize_bundle(source, archive_path, "b" * 64)
    result = quantize_bundle(source, archive_path, sha)
    assert result["sha256"] == _inventory(archive_path)["sha256"]
    assert _inventory(graph_path) == original
    with ZipFile(archive_path) as archive:
        assert set(archive.namelist()) == {
            "model.onnx",
            "PROVENANCE.json",
            "LICENSE.txt",
        }
        provenance = json.loads(archive.read("PROVENANCE.json"))
        assert provenance["precision"] == "int8"
        assert provenance["source_fp32_sha256"] == sha
        graph_bytes = archive.read("model.onnx")
    assert any(
        node.op_type == "MatMulInteger"
        for node in onnx.load_from_string(graph_bytes).graph.node
    )
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(
        graph_bytes, sess_options=options, providers=["CPUExecutionProvider"]
    )
    value = np.array([[0, 1]], dtype=np.float32)
    np.testing.assert_allclose(session.run(None, {"input": value})[0], value, atol=1e-4)


def test_report_requires_held_out_labels_and_checks_both_thresholds():
    questions = [{"expected": {"intent": "a"}} for _ in range(200)]
    correct = {"intent": {"type": "choice", "choice": "a", "confidence": 0.9}}
    incorrect = {"intent": {"type": "choice", "choice": "b", "confidence": 0.6}}
    fp32 = {"p50_ms": 1, "p95_ms": 2, "cold_ms": 3, "outputs": [correct] * 200}
    one_miss = {**fp32, "outputs": [incorrect] + [correct] * 199}
    two_misses = {**fp32, "outputs": [incorrect] * 2 + [correct] * 198}
    passing = report(questions, fp32, one_miss, held_out=True)
    assert passing["eligible"]
    assert passing["accuracy_delta_points"] == -0.5
    assert passing["max_rounded_score_delta"] == pytest.approx(0.3)
    assert not report(questions, fp32, one_miss, held_out=False)["eligible"]
    assert not report(questions, fp32, two_misses, held_out=True)["eligible"]
    rows = [{"expected": {"intent": "b"}} for _ in questions]
    gains = {**fp32, "outputs": [incorrect] * 3 + [correct] * 197}
    assert not report(rows, fp32, gains, held_out=True)["eligible"]
