"""CPU regressions for empty Ultralytics pose results and missed-target metrics."""
from pathlib import Path
import contextlib
import io
import json
import os
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch
from ultralytics.engine.results import Results

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "pipeline/runner/_lib"), str(ROOT / "pipeline")]
from job_config import JobConfig
from kpts_contract import freeze_evaluation
from kpts_pt_eval import _decode_pt_result, run_kpts_pt_eval
from kpts_onnx_eval import decode_pose_detections
from kpts_metrics import point_records, summarize_points
from eval_common import evaluate_image_pair, match_detection_assignments


class EmptyPoseResultTests(unittest.TestCase):
    def result(self, boxes, keypoints):
        return Results(orig_img=np.zeros((1280, 1280, 1), dtype=np.uint8),
                       path="fixture.png", names={0: "A"}, boxes=boxes, keypoints=keypoints)

    def test_actual_ultralytics_empty_shapes_are_accepted(self):
        for shape in [(0, 6), (0, 2, 3)]:
            with self.subTest(shape=shape):
                result = self.result(torch.empty((0, 6)), torch.empty(shape))
                self.assertEqual(_decode_pt_result(result, 1), ([], []))

    def test_empty_boxes_without_keypoint_object_are_accepted(self):
        self.assertEqual(_decode_pt_result(self.result(torch.empty((0, 6)), None), 1), ([], []))

    def test_nonempty_prediction_is_preserved(self):
        boxes = torch.tensor([[384, 384, 896, 896, .9, 0]])
        kpts = torch.tensor([[[128, 256, .8], [1024, 1152, .9]]])
        decoded = _decode_pt_result(self.result(boxes, kpts), 1)
        np.testing.assert_allclose(decoded[0], boxes.numpy())
        np.testing.assert_allclose(decoded[1], kpts.numpy())

    def test_nonempty_boxes_require_keypoints(self):
        with self.assertRaisesRegex(ValueError, "Missing/malformed"):
            _decode_pt_result(self.result(torch.tensor([[0, 0, 20, 20, .9, 0]]), None), 1)

    def test_orphan_nonempty_keypoints_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Missing/malformed"):
            _decode_pt_result(self.result(torch.empty((0, 6)), torch.ones((1, 2, 3))), 1)

    def test_nonempty_malformed_keypoint_shape_is_rejected(self):
        tensor = torch.tensor([[0, 0, 20, 20, .9, 0]])
        fake = SimpleNamespace(boxes=SimpleNamespace(data=tensor),
                               keypoints=SimpleNamespace(data=torch.ones((1, 1, 3))))
        with self.assertRaisesRegex(ValueError, "Missing/malformed"):
            _decode_pt_result(fake, 1)

    def test_out_of_range_class_still_rejected(self):
        with self.assertRaisesRegex(ValueError, "Invalid predicted box/class"):
            _decode_pt_result(self.result(torch.tensor([[0, 0, 20, 20, .9, 1]]), torch.ones((1, 2, 3))), 1)

    def test_empty_prediction_counts_as_missed_target(self):
        boxes, kpts = _decode_pt_result(self.result(torch.empty((0, 6)), torch.empty((0, 6))), 1)
        objects = [{"class_id": 0, "bbox": [384, 384, 896, 896, 0],
                    "keypoints": [[128, 256, 2], [1024, 1152, 2]]}]
        gt = [o["bbox"] for o in objects]
        metric = evaluate_image_pair(boxes, gt, 1, .5)
        self.assertEqual([metric[k] for k in ["TP", "FP", "FN"]], [0, 0, 1])
        pairs, fp, fn = match_detection_assignments(boxes, gt, .5)
        points = point_records(objects, kpts, pairs, image="fixture.png", width=1280, height=1280)
        summary = summarize_points(points)
        self.assertEqual(summary["gt_eligible_count"], 2)
        self.assertEqual(summary["coverage"], 0)
        self.assertIsNone(summary["l2"]["mean_px"])
        self.assertTrue(all(p["status"] == "unmatched_target" for p in points))

    def test_onnx_empty_prediction_already_supported(self):
        self.assertEqual(decode_pose_detections(np.empty((0, 12)), 1), ([], []))

    def test_evaluator_finishes_after_empty_image_without_gpu(self):
        class Network(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(1, 1, 1)
                self.model = [SimpleNamespace(kpt_shape=[2, 3])]
            def fuse(self, verbose=False):
                return self
        outer = self
        class FakeYOLO:
            def __init__(self, path):
                self.names = {0: "A"}
                self.model = Network()
            def predict(self, source, **kwargs):
                assert kwargs["device"] == "cpu"
                self.model.conv(torch.zeros((len(source), 1, 1280, 1280), dtype=torch.float32))
                return [outer.result(torch.empty((0, 6)), torch.empty((0, 6))),
                        outer.result(torch.tensor([[384, 384, 896, 896, .9, 0]]),
                                     torch.tensor([[[128, 256, .9], [1024, 1152, .9]]]))]
        with tempfile.TemporaryDirectory() as temporary:
            cfg = JobConfig(Path(temporary), "empty_result_fixture", "fixture", nc=1,
                            use_scratch=False, preprocess_mode="passthrough")
            cfg.ensure_layout()
            cfg.model_pt.write_bytes(b"mocked checkpoint; real model is never loaded")
            for name in ["a_empty", "b_detected"]:
                cv2.imwrite(str(cfg.test_images_dir / (name + ".png")), np.zeros((1280, 1280), dtype=np.uint8))
                (cfg.test_labels_dir / (name + ".txt")).write_text("0 .5 .5 .4 .4 .1 .2 2 .8 .9 2\n")
            freeze_evaluation(cfg, {"evaluation_profile": "kpts_pixel_v1", "label_schema": "yolo_pose_normalized_v1",
                                   "coordinate_space": "net1280_pixels", "kpt_shape": [2, 3], "class_names": {"0": "A"},
                                   "keypoint_semantics_status": "label_index_only_pending_geographic_definition"})
            with contextlib.redirect_stdout(io.StringIO()), patch("ultralytics.YOLO", FakeYOLO), patch.dict(os.environ, {"PT_EVAL_DEVICE": "cpu", "PT_EVAL_BATCH_SIZE": "2"}):
                self.assertEqual(run_kpts_pt_eval(cfg), 0)
            output = cfg.pt_eval_dir()
            self.assertTrue((output / "VERIFIED").is_file())
            self.assertEqual(len(list((output / "kpts_visualizations").glob("*.png"))), 2)
            summary = json.loads((output / "summary.json").read_text())
            self.assertEqual(summary["bbox_metrics"]["FN"], 1)
            self.assertEqual(summary["bbox_metrics"]["TP"], 1)
            self.assertEqual(summary["keypoint_metrics"]["overall"]["coverage"], .5)
            records = json.loads((output / "predictions_and_ground_truth.json").read_text())
            self.assertEqual(records[0]["pred_keypoints"], [])
            self.assertEqual(records[0]["false_negative_indices"], [0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
