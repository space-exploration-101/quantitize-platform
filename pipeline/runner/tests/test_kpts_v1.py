"""Semantic regressions for bbox independence, point denominators and old tasks."""
from pathlib import Path
import json
import math
import os
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[3]
for path in [ROOT/'pipeline',ROOT/'pipeline/runner/_lib',ROOT/'pipeline/engine']:
    sys.path.insert(0,str(path))

from kpts_metrics import (aggregate_keypoints, canonical_sha256, error_stats, legacy_boxes,
                          normalize_names, parse_pose_labels, point_records, summarize_points, validate_contract)


def contract():
    return {"schema_version":1,"profile":"kpts_pixel_v1","label_schema":"yolo_pose_normalized_v1",
            "coordinate_space":"net1280_pixels","kpt_shape":[2,3],"keypoint_names":["K1","K2"],
            "association":"same_class_confidence_greedy_iou","gt_eligible_visibility":[1,2],
            "pred_keypoint_confidence":0.5,"success_radii_px":[1,2,5],"match_iou":0.5,
            "imgsz":1280,"nc":2,"conf":0.25,"nms_iou":0.7,"max_det":300,
            "input_semantics":"gray1","precision":"FP32","class_names":{"0":"A","1":"B"},
            "keypoint_semantics_status":"label_index_only_pending_geographic_definition",
            "model_sha256":"a"*64,"input_manifest_sha256":"b"*64}


class KptsV1Tests(unittest.TestCase):
    def parse(self,line,width=200,height=100):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'label.txt';p.write_text(line,encoding='utf-8')
            return parse_pose_labels(p,width,height,2)

    def objects(self,visibility=2):
        return [{'class_id':0,'bbox':[0,0,20,20,0],'keypoints':[[10,10,visibility],[15,15,visibility]]}]

    def records(self,pred,pairs=None,visibility=2):
        return point_records(self.objects(visibility),pred,[(0,0,1.0)] if pairs is None else pairs,
                             image='fixture.png',width=100,height=100)

    def test_contract_accepts_frozen_profile(self):
        c=contract();self.assertIs(validate_contract(c,2,1280,0.25,0.7,300),c)

    def test_unknown_profile_fails(self):
        c=contract();c['profile']='guess';self.assertRaises(ValueError,validate_contract,c,2,1280,0.25,0.7,300)

    def test_unknown_label_schema_fails(self):
        c=contract();c['label_schema']='automatic';self.assertRaises(ValueError,validate_contract,c,2,1280,0.25,0.7,300)

    def test_standard_profile_rejects_legacy_width_reference(self):
        c=contract();c['label_wh_ref']=2048;self.assertRaises(ValueError,validate_contract,c,2,1280,0.25,0.7,300)

    def test_changed_threshold_requires_new_profile(self):
        c=contract();c['pred_keypoint_confidence']=0.1;self.assertRaises(ValueError,validate_contract,c,2,1280,0.25,0.7,300)

    def test_noncontinuous_class_ids_rejected(self):
        self.assertRaises(ValueError,normalize_names,{'0':'A','2':'B'},2)

    def test_duplicate_class_names_rejected(self):
        self.assertRaises(ValueError,normalize_names,{'0':'A','1':'A'},2)

    def test_contract_digest_ignores_dictionary_order(self):
        a=contract();b=dict(reversed(list(a.items())))
        self.assertEqual(canonical_sha256(a),canonical_sha256(b))

    def test_bbox_does_not_move_when_keypoints_move(self):
        a=self.parse('0 .5 .5 .4 .2 .1 .9 2 .9 .1 2')[0]
        b=self.parse('0 .5 .5 .4 .2 .9 .1 2 .1 .9 2')[0]
        self.assertEqual(a['bbox'],b['bbox']);self.assertNotEqual(a['keypoints'],b['keypoints'])

    def test_non_square_image_uses_height_for_y_and_h(self):
        obj=self.parse('0 .5 .5 .4 .2 .1 .9 2 .9 .1 2')[0]
        for a,b in zip(obj['bbox'],[60,40,140,60,0]):self.assertAlmostEqual(a,b)
        self.assertEqual(obj['keypoints'][0],[20,90,2])

    def test_invisible_k1_never_replaces_standard_bbox(self):
        obj=self.parse('0 .5 .5 .4 .2 0 0 0 .9 .1 2')[0]
        self.assertAlmostEqual((obj['bbox'][0]+obj['bbox'][2])/2,100)

    def test_empty_label_is_valid(self):
        self.assertEqual(self.parse('\n'),[])

    def test_missing_pose_fields_rejected(self):
        self.assertRaises(ValueError,self.parse,'0 .5 .5 .2 .2')

    def test_nonfinite_gt_rejected(self):
        self.assertRaises(ValueError,self.parse,'0 .5 .5 .2 .2 nan .2 2 .3 .4 2')

    def test_out_of_range_class_rejected(self):
        self.assertRaises(ValueError,self.parse,'2 .5 .5 .2 .2 .1 .2 2 .3 .4 2')

    def test_bad_visibility_rejected(self):
        self.assertRaises(ValueError,self.parse,'0 .5 .5 .2 .2 .1 .2 .5 .3 .4 2')

    def test_box_outside_image_rejected(self):
        self.assertRaises(ValueError,self.parse,'0 .95 .5 .4 .2 .1 .2 2 .3 .4 2')

    def test_l1_l2_are_distinct(self):
        r=self.records([[[12,8,1],[15,15,1]]])
        self.assertEqual(r[0]['l1_px'],4);self.assertAlmostEqual(r[0]['l2_px'],math.sqrt(8))

    def test_keypoints_cannot_swap_for_lower_error(self):
        r=self.records([[[15,15,1],[10,10,1]]])
        self.assertTrue(all(x['l2_px']>7 for x in r))

    def test_unmatched_targets_remain_in_denominator(self):
        r=self.records([],pairs=[]);s=summarize_points(r)
        self.assertEqual(s['gt_eligible_count'],2);self.assertEqual(s['coverage'],0)
        self.assertIsNone(s['l2']['mean_px']);self.assertEqual(s['success_within']['5px']['rate'],0)

    def test_low_score_does_not_become_zero_error(self):
        s=summarize_points(self.records([[[10,10,.49],[15,15,1]]]))
        self.assertEqual(s['coverage'],.5);self.assertEqual(s['l2']['count'],1)
        self.assertEqual(s['success_within']['1px']['rate'],.5)

    def test_score_threshold_inclusive(self):
        s=summarize_points(self.records([[[10,10,.5],[15,15,.5]]]))
        self.assertEqual(s['coverage'],1)

    def test_nonfinite_prediction_is_explicit_failure(self):
        r=self.records([[[float('nan'),10,1],[15,15,1]]]);s=summarize_points(r)
        self.assertEqual(s['status_counts']['nonfinite_prediction'],1)
        self.assertIsNone(r[0]['pred_x']);json.dumps(r,allow_nan=False)

    def test_zero_eligible_gt_returns_null_not_success(self):
        s=summarize_points(self.records([],pairs=[],visibility=0))
        self.assertEqual(s['gt_eligible_count'],0);self.assertIsNone(s['coverage'])
        self.assertIsNone(s['success_within']['5px']['rate'])

    def test_visibility_one_is_eligible(self):
        self.assertTrue(all(r['eligible'] for r in self.records([],pairs=[],visibility=1)))

    def test_success_radius_inclusive(self):
        s=summarize_points(self.records([[[13,14,1],[15,15,1]]]))
        self.assertEqual(s['success_within']['5px']['success_count'],2)
        self.assertEqual(s['success_within']['2px']['success_count'],1)

    def test_duplicate_target_association_rejected(self):
        self.assertRaises(ValueError,self.records,[[[10,10,1],[15,15,1]]],pairs=[(0,0,1),(1,0,.8)])

    def test_missing_keypoint_output_rejected(self):
        self.assertRaises(ValueError,self.records,[[[10,10,1]]])

    def test_percentile_linear_interpolation(self):
        s=error_stats([0,10]);self.assertEqual(s['mean_px'],5);self.assertEqual(s['p95_px'],9.5)

    def test_grouping_keeps_zero_coverage_classes(self):
        a=aggregate_keypoints(self.records([[[10,10,1],[15,15,1]]]),{0:'A',1:'B'})
        self.assertEqual(a['per_keypoint']['K1']['coverage'],1)
        self.assertIsNone(a['per_class']['1']['overall']['coverage'])
        self.assertIn('2',a['by_visibility'])

    def test_legacy_parser_unchanged(self):
        from eval_common import _parse_yolo_label_line
        line='0 .5 .5 .4 .2 .1 .9 2 .9 .1 2'
        obj=self.parse(line,width=100,height=100)
        old=_parse_yolo_label_line(line.split(),100,100)
        for a,b in zip(legacy_boxes(obj)[0],old):self.assertAlmostEqual(a,b)

    def test_job_contract_roundtrip_and_old_default(self):
        from job_config import JobConfig
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'job_config.json').write_text(json.dumps({'nc':2,'use_scratch':False}))
            cfg=JobConfig.from_job_dir(p);self.assertIsNone(cfg.evaluation_contract)
            cfg.evaluation_contract=contract();cfg.save()
            self.assertEqual(JobConfig.from_job_dir(p).evaluation_contract,contract())

    def test_full_pipeline_blocks_pt_only_contract_and_records_failure(self):
        from job_config import JobConfig
        from runner_core import run_full_pipeline
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            cfg=JobConfig(job_root=p,job_id='kpts_guard_fixture',onnx_name='fixture',nc=2,
                          use_scratch=False,evaluation_contract=contract())
            cfg.ensure_layout();cfg.model_pt.write_bytes(b'not-a-checkpoint')
            with patch('runner_core.run_script') as subprocess_call:
                with self.assertRaisesRegex(RuntimeError,'PT-only'):
                    run_full_pipeline(cfg)
                subprocess_call.assert_not_called()
            self.assertEqual(json.loads(cfg.manifest_path.read_text())['status'],'failed')

    @unittest.skipUnless(os.environ.get('KPTS_GOLDEN_PREDICTIONS'),'Full frozen prediction fixture not mounted')
    def test_frozen_500_predictions_both_schemas_and_kpts(self):
        from eval_common import aggregate_detection_metrics,evaluate_image_pair,match_detection_assignments
        records=json.loads(Path(os.environ['KPTS_GOLDEN_PREDICTIONS']).read_text())
        labels=Path(os.environ['KPTS_GOLDEN_LABELS'])
        normal=[];legacy=[];points=[]
        for r in records:
            gt=parse_pose_labels(labels/(Path(r['image']).stem+'.txt'),1280,1280,21)
            boxes=[p['box'] for p in r['predictions']]
            keypoints=[p['keypoints'] for p in r['predictions']]
            gt_boxes=[o['bbox'] for o in gt]
            normal.append(evaluate_image_pair(boxes,gt_boxes,21,.5))
            legacy.append(evaluate_image_pair(boxes,legacy_boxes(gt),21,.5))
            pairs,fp,fn=match_detection_assignments(boxes,gt_boxes,.5)
            points.extend(point_records(gt,keypoints,pairs,image=r['image'],width=1280,height=1280))
        a=aggregate_detection_metrics(normal,21);b=aggregate_detection_metrics(legacy,21);k=summarize_points(points)
        self.assertEqual([a[n] for n in ['TP','FP','FN']],[553,85,90])
        self.assertEqual([b[n] for n in ['TP','FP','FN']],[215,423,428])
        self.assertEqual(k['gt_eligible_count'],1157);self.assertEqual(k['valid_prediction_count'],1065)
        self.assertAlmostEqual(k['l2']['mean_px'],2.219907688543134,places=5)


if __name__=='__main__':unittest.main(verbosity=2)
