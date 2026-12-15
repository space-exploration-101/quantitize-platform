"""Exercise all ONNX evaluation roles with generated inputs on CPU."""
from pathlib import Path
import json
import importlib
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "pipeline/runner/_lib"))
sys.path.insert(0, str(ROOT / "pipeline/runner"))

from job_config import JobConfig
from kpts_contract import freeze_evaluation, verify_inputs
from kpts_metrics import canonical_sha256, point_records
from kpts_onnx_eval import run_kpts_onnx_eval
from kpts_pt_eval import sha256, write_json

pack = importlib.import_module("04_generate_fpga_test_pack")


def write_pose_model(path, input_type, k1_x):
    pred = np.zeros((1, 12, 34000), dtype=np.float32)
    pred[0, :, 0] = [640, 640, 512, 512, .9, 0, k1_x, 256, .9, 1024, 1152, .9]
    graph = helper.make_graph(
        [helper.make_node("Constant", [], ["poses"], value=numpy_helper.from_array(pred))],
        "synthetic_pose",
        [helper.make_tensor_value_info("images", input_type, [1, 1, 1280, 1280])],
        [helper.make_tensor_value_info("poses", TensorProto.FLOAT, [1, 12, 34000])],
    )
    model = helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 13)])
    helper.set_model_props(model, {"kpt_shape": "[2, 3]", "names": "{0: 'A', 1: 'B'}"})
    onnx.save(model, path)


class KptsOnnxCpuTests(unittest.TestCase):
    def test_pack_uses_only_content_pixels_and_rejects_misaligned_camera_source(self):
        from png_bin_converter import png_to_bin

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            content = np.full((1000, 1000), 219, np.uint8)
            content[400:600, 400:600] = 51
            padded = np.pad(content, 140)
            test_img, camera_img, used, side = (root / f"{name}.png" for name in ("test", "camera", "used", "side"))
            output = root / "image.bin"
            self.assertTrue(cv2.imwrite(str(test_img), padded))
            self.assertTrue(cv2.imwrite(str(camera_img), content))
            png_to_bin(str(camera_img), str(root / "reference.bin"))
            reference = (root / "reference.bin").read_bytes()

            for source in (camera_img, None):
                with self.subTest(source=source):
                    pack._convert_image((test_img, source, used, output, side, "passthrough"))
                    self.assertEqual(output.read_bytes(), reference)
                    np.testing.assert_array_equal(cv2.imread(str(used), cv2.IMREAD_UNCHANGED), content)

            padded[0, 0] = 10
            cv2.imwrite(str(test_img), padded)
            with self.assertRaisesRegex(ValueError, "140"):
                pack._convert_image((test_img, None, used, output, side, "passthrough"))
            padded[0, 0] = 0
            cv2.imwrite(str(test_img), padded)
            cv2.imwrite(str(camera_img), np.zeros_like(content))
            with self.assertRaisesRegex(ValueError, "中央区域"):
                pack._convert_image((test_img, camera_img, used, output, side, "passthrough"))

    def test_camera_roundtrip_recreates_1280_canvas(self):
        from preprocess import fpga_camera_view_to_net1280

        content = np.full((1000, 1000), 219, np.uint8)
        content[400:600, 400:600] = 51
        side = np.repeat(np.repeat(content, 2, axis=0), 2, axis=1)
        np.testing.assert_array_equal(fpga_camera_view_to_net1280(side), np.pad(content, 140))

    def test_fp16_direct_quantized_role_and_input_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", {
            "KPTS_ORT_PROVIDER": "CPUExecutionProvider", "KPTS_ORT_THREADS": "1",
        }):
            cfg = JobConfig(Path(tmp), "fixture", "fixture", nc=2, use_scratch=False,
                            preprocess_mode="passthrough")
            cfg.ensure_layout()
            cfg.model_pt.write_bytes(b"synthetic PT identity")
            image = cfg.test_images_dir / "image.png"
            self.assertTrue(cv2.imwrite(str(image), np.zeros((1280, 1280), np.uint8)))
            (cfg.test_labels_dir / "image.txt").write_text(
                "0 .5 .5 .4 .4 .1 .2 2 .8 .9 1\n", encoding="ascii")
            freeze_evaluation(cfg, {
                "evaluation_profile": "kpts_pixel_v1", "label_schema": "yolo_pose_normalized_v1",
                "coordinate_space": "net1280_pixels", "kpt_shape": [2, 3],
                "class_names": {0: "A", 1: "B"},
                "keypoint_semantics_status": "label_index_only_pending_geographic_definition",
            })
            contract = cfg.evaluation_contract
            _, ground_truth = verify_inputs(cfg)
            pt = cfg.results_dir / "pt_eval"
            pt.mkdir(parents=True)
            pt_points = point_records(ground_truth[image.name], [[[128, 256, .9], [1024, 1152, .9]]],
                                      [(0, 0, 1)], image=image.name, width=1280, height=1280)
            write_json(pt / "summary.json", {"evaluation_contract": contract})
            write_json(pt / "predictions_and_ground_truth.json",
                       [{"image": image.name, "keypoint_records": pt_points}])
            fp32, fp16, quant = cfg.fp32_onnx(), cfg.fp16_onnx(), cfg.quantized_onnx()
            write_pose_model(fp32, TensorProto.FLOAT, 130)
            write_pose_model(fp16, TensorProto.FLOAT16, 128)
            write_pose_model(quant, TensorProto.FLOAT, 132)
            write_json(cfg.results_dir / "model_artifacts.json", {
                "source_pt_sha256": sha256(cfg.model_pt), "fp32": sha256(fp32), "fp16": sha256(fp16),
                "quantized": sha256(quant),
            })
            side = cfg.fpga_test_pack_dir / "side_view" / image.name
            side.parent.mkdir(parents=True)
            self.assertTrue(cv2.imwrite(str(side), np.zeros((2000, 2000), np.uint8)))
            packed = cfg.fpga_test_pack_dir / "image.bin"
            packed.write_bytes(b"synthetic pack identity")
            write_json(cfg.fpga_test_pack_dir / "manifest.json", [{
                "image_name": image.name, "side_view": "side_view/image.png", "bin": packed.name,
                "side_view_sha256": sha256(side), "bin_sha256": sha256(packed),
                "evaluation_contract_sha256": canonical_sha256(contract),
            }])

            for model, mode, role, stage, reference, drift in [
                (fp32, "direct", "fp32", "onnx_fp32_eval", "pt_eval", 1),
                (fp16, "direct", "fp16", "onnx_fp16_eval", "onnx_fp32_eval", 1),
                (quant, "direct", "quantized", "onnx_eval", "onnx_fp16_eval", 2),
                (quant, "fpga_side_view", "quantized", "fpga_input_roundtrip_eval", "onnx_eval", 0),
            ]:
                with self.subTest(stage=stage):
                    self.assertEqual(run_kpts_onnx_eval(cfg, model, mode, model_role=role), 0)
                    stage_dir = cfg.results_dir / stage
                    summary = json.loads((stage_dir / "summary.json").read_text(encoding="utf-8"))
                    report = summary["prediction_drift"][reference]["overall"]
                    self.assertEqual(report["common_valid_count"], 2)
                    self.assertAlmostEqual(report["coordinate_drift_l2"]["mean_px"], drift)
                    self.assertEqual(summary["acceptance"]["hardware"], "not_tested")
                    self.assertTrue((stage_dir / "kpts_visualizations" / image.name).is_file())

            from preprocess import FPGA_ROUNDTRIP_GEOMETRY, fpga_camera_view_to_net1280

            stage_dir = cfg.results_dir / "fpga_input_roundtrip_eval"
            stage_dir.rename(cfg.results_dir / "legacy_input_roundtrip")
            config = cfg.fpga_test_pack_dir / "config" / "job_meta.json"
            config.parent.mkdir()
            write_json(config, {"roundtrip_geometry": FPGA_ROUNDTRIP_GEOMETRY})
            with patch("kpts_onnx_eval.fpga_camera_view_to_net1280", wraps=fpga_camera_view_to_net1280) as transform:
                self.assertEqual(run_kpts_onnx_eval(cfg, quant, "fpga_side_view"), 0)
                transform.assert_called_once()
            metadata = json.loads((stage_dir / "run_metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["geometry"], FPGA_ROUNDTRIP_GEOMETRY)
            with self.assertRaisesRegex(ValueError, "FP32 ONNX"):
                from kpts_onnx_eval import model_session
                model_session(fp16, contract, model_role="fp32")
