#!/usr/bin/env python3
"""Regression tests for exact QDQ activation export in generate_bin."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

ENGINE = Path(__file__).resolve().parents[2] / "engine"
if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))

from check_certain_layer_multi import (  # noqa: E402
    GenerateBinTensorContractError,
    instrument_conv_inputs,
    resolve_generate_bin_image,
)


def _qdq_conv_model() -> onnx.ModelProto:
    x = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 1, 1, 4])
    y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 1, 1, 4])
    scale = numpy_helper.from_array(np.array(0.25, dtype=np.float32), "scale")
    zero = numpy_helper.from_array(np.array(128, dtype=np.uint8), "zero")
    weight = numpy_helper.from_array(np.ones((1, 1, 1, 1), dtype=np.float32), "weight")
    nodes = [
        helper.make_node("QuantizeLinear", ["images", "scale", "zero"], ["images_q"], name="input_q"),
        helper.make_node("DequantizeLinear", ["images_q", "scale", "zero"], ["images_dq"], name="input_dq"),
        helper.make_node("Conv", ["images_dq", "weight"], ["output"], name="/model.0/conv/Conv"),
    ]
    graph = helper.make_graph(nodes, "qdq-conv", [x], [y], [scale, zero, weight])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 9
    return model


class GenerateBinQDQTests(unittest.TestCase):
    def test_scratch_job_can_use_a_test_image_when_calibration_data_is_absent(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "scratch" / "task" / "workspace" / "deploy.onnx"
            inputs = root / "jobs" / "task" / "input"
            test_image = inputs / "test" / "images" / "sample.png"
            test_image.parent.mkdir(parents=True)
            test_image.touch()
            with patch.dict(os.environ, {
                "GENERATE_BIN_IMAGE": "", "QUANTITIZE_LEGACY_DIR": str(root / "legacy"),
                "OUTPUT_DATA_ROOT": str(root / "jobs"), "TASK_SCRATCH_ROOT": str(root / "scratch"),
            }):
                self.assertEqual(Path(resolve_generate_bin_image(model)), test_image)
                cali_image = inputs / "cali" / "sample.png"
                cali_image.parent.mkdir()
                cali_image.touch()
                self.assertEqual(Path(resolve_generate_bin_image(model)), cali_image)

    def test_conv_input_is_exact_dequantized_tensor(self) -> None:
        model, added = instrument_conv_inputs(_qdq_conv_model())
        self.assertEqual(added, ["images_dq"])

        session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
        source = np.array([[[[0.12, 0.37, 0.62, 0.88]]]], dtype=np.float32)
        values = dict(zip((item.name for item in session.get_outputs()), session.run(None, {"images": source})))

        expected = np.array([[[[0.0, 0.25, 0.5, 1.0]]]], dtype=np.float32)
        np.testing.assert_array_equal(values["images_dq"], expected)
        self.assertFalse(np.array_equal(values["images_dq"], source))

    def test_instrumentation_does_not_modify_source_model(self) -> None:
        source = _qdq_conv_model()
        instrumented, _ = instrument_conv_inputs(source)
        self.assertEqual([item.name for item in source.graph.output], ["output"])
        self.assertEqual([item.name for item in instrumented.graph.output], ["output", "images_dq"])

    def test_unresolved_conv_input_reports_node_and_tensor(self) -> None:
        model = _qdq_conv_model()
        model.graph.node[2].input[0] = "missing_activation"
        with self.assertRaisesRegex(
            GenerateBinTensorContractError,
            r"/model\.0/conv/Conv: missing_activation",
        ):
            instrument_conv_inputs(model)


if __name__ == "__main__":
    unittest.main()
