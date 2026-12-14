"""Cross-stage identities, input freeze, safe artifacts and UI regressions."""
import copy
import importlib.util
import json
import io
import zipfile
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'pipeline/runner/_lib'),str(ROOT/'pipeline')]
from job_config import JobConfig
from kpts_contract import freeze_evaluation,verify_inputs,require_full_scope
from kpts_metrics import aggregate_keypoints,point_records,canonical_sha256
from kpts_compare import compare_predictions
from kpts_onnx_eval import decode_pose_detections
from kpts_pt_eval import write_json

class KptsPlatformTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.cfg=JobConfig(self.root,'fixture','fixture',nc=2,use_scratch=False,preprocess_mode='passthrough')
        self.cfg.ensure_layout()
        self.cfg.model_pt.write_bytes(b'pinned model fixture')
        cv2.imwrite(str(self.cfg.test_images_dir/'image.png'),np.zeros((1280,1280),dtype=np.uint8))
        (self.cfg.test_labels_dir/'image.txt').write_text('0 .5 .5 .4 .4 .1 .2 2 .8 .9 1\n')
        self.meta={'evaluation_profile':'kpts_pixel_v1','label_schema':'yolo_pose_normalized_v1','coordinate_space':'net1280_pixels',
                   'kpt_shape':[2,3],'class_names':{'0':'A','1':'B'},'keypoint_semantics_status':'label_index_only_pending_geographic_definition'}

    def freeze(self):
        freeze_evaluation(self.cfg,self.meta)
        return self.cfg.evaluation_contract

    def fixture(self):
        self.freeze();_,gt=verify_inputs(self.cfg)
        points=point_records(gt['image.png'],[[[128,256,1],[1024,1152,1]]],[(0,0,1)],image='image.png',width=1280,height=1280)
        raw=[{'image':'image.png','keypoint_records':points}]
        summary={'evaluation_contract':self.cfg.evaluation_contract,'evaluation_profile':'kpts_pixel_v1','evaluation_contract_sha256':canonical_sha256(self.cfg.evaluation_contract),
                 'keypoint_metrics':aggregate_keypoints(points,{0:'A',1:'B'})}
        return summary,raw

    def test_freeze_and_roundtrip_persists_contract(self):
        c=self.freeze();self.cfg.save()
        self.assertEqual(JobConfig.from_job_dir(self.root).evaluation_contract,json.loads(json.dumps(c)))
        self.assertEqual(len(verify_inputs(self.cfg)[0]),1)
        self.assertEqual(c['execution_scope'],'full_pipeline_v1')
        self.assertEqual(canonical_sha256(c),canonical_sha256(json.loads(json.dumps(c))))

    def test_json_class_ids_do_not_change_hash_order(self):
        value={'class_names':{i:str(i) for i in range(21)}}
        self.assertEqual(canonical_sha256(value),canonical_sha256(json.loads(json.dumps(value))))
        self.assertRaises(ValueError,canonical_sha256,{0:'A','0':'B'})

    def test_missing_metadata_rejected(self):
        self.assertRaises(ValueError,freeze_evaluation,self.cfg,None)

    def test_unknown_schema_rejected(self):
        self.meta['label_schema']='guess';self.assertRaises(ValueError,self.freeze)

    def test_legacy_requires_explicit_schema(self):
        self.assertRaises(ValueError,freeze_evaluation,self.cfg,{'evaluation_profile':'legacy_pose_kpt_center_v1'})
        freeze_evaluation(self.cfg,{'evaluation_profile':'legacy_pose_kpt_center_v1','label_schema':'legacy_pose_kpt_center_v1'})
        self.assertIsNone(self.cfg.evaluation_contract)

    def test_model_change_detected(self):
        self.freeze();self.cfg.model_pt.write_bytes(b'changed')
        self.assertRaises(ValueError,verify_inputs,self.cfg)

    def test_label_change_detected(self):
        self.freeze();(self.cfg.test_labels_dir/'image.txt').write_text('')
        self.assertRaises(ValueError,verify_inputs,self.cfg)

    def test_image_change_detected(self):
        self.freeze();cv2.imwrite(str(self.cfg.test_images_dir/'image.png'),np.ones((1280,1280),dtype=np.uint8))
        self.assertRaises(ValueError,verify_inputs,self.cfg)

    def test_extra_image_rejected(self):
        self.freeze();(self.cfg.test_images_dir/'extra.png').write_bytes(b'extra')
        self.assertRaises(ValueError,verify_inputs,self.cfg)

    def test_non_gray_geometry_rejected(self):
        cv2.imwrite(str(self.cfg.test_images_dir/'image.png'),np.zeros((1280,1280,3),dtype=np.uint8))
        self.assertRaises(ValueError,self.freeze)

    def test_class_order_mismatch_rejected(self):
        c=self.freeze();c['class_names']={'0':'B','1':'A'}
        self.assertRaises(ValueError,verify_inputs,self.cfg)

    def test_dataset_bound_model_rejected(self):
        self.meta['model_sha256']='0'*64;self.assertRaises(ValueError,self.freeze)

    def test_old_pt_scope_rejected_full_scope_accepted(self):
        c=self.freeze();require_full_scope(self.cfg);c.pop('execution_scope')
        self.assertRaisesRegex(ValueError,'PT-only',require_full_scope,self.cfg)

    def test_pose_tail_retained_and_not_swapped(self):
        boxes,kpts=decode_pose_detections([[1,2,3,4,.9,1,10,20,.8,30,40,.7]],2)
        self.assertEqual(len(boxes[0]),6);self.assertEqual(kpts[0][1],[30,40,.7])

    def test_missing_pose_tail_rejected(self):
        self.assertRaises(ValueError,decode_pose_detections,[[1,2,3,4,.9,1]],2)

    def test_fractional_class_rejected(self):
        self.assertRaises(ValueError,decode_pose_detections,[[1,2,3,4,.9,.5,10,20,.8,30,40,.7]],2)

    def test_same_predictions_zero_drift(self):
        s,r=self.fixture();d=compare_predictions(s,r,s,r)
        self.assertEqual(d['overall']['coordinate_drift_l2']['mean_px'],0)
        self.assertEqual(d['overall']['common_valid_count'],2)

    def test_drift_uses_same_identity_and_keeps_new_missing_point(self):
        s,r=self.fixture();b=copy.deepcopy(r)
        b[0]['keypoint_records'][0].update(pred_x=131,pred_y=260,l2_px=5,l1_px=7)
        b[0]['keypoint_records'][1].update(status='low_confidence',pred_confidence=.4,l2_px=None,l1_px=None)
        d=compare_predictions(s,r,s,b)['overall']
        self.assertEqual(d['coordinate_drift_l2']['mean_px'],5)
        self.assertEqual(d['common_valid_count'],1)
        self.assertEqual(d['coverage_change_pp'],-50)
        self.assertEqual(d['excluded_state_transitions'],{'valid -> low_confidence':1})
        self.assertEqual(d['success_change_pp']['5px'],-50)

    def test_different_contract_rejected(self):
        s,r=self.fixture();b=copy.deepcopy(s);b['evaluation_contract']['model_sha256']='0'*64
        self.assertRaises(ValueError,compare_predictions,s,r,b,r)

    def test_different_gt_identity_rejected(self):
        s,r=self.fixture();b=copy.deepcopy(r);b[0]['keypoint_records'].pop()
        self.assertRaises(ValueError,compare_predictions,s,r,s,b)

    def test_different_gt_coordinate_rejected(self):
        s,r=self.fixture();b=copy.deepcopy(r);b[0]['keypoint_records'][0]['gt_x']+=1
        self.assertRaises(ValueError,compare_predictions,s,r,s,b)

    def test_empty_gt_comparison_is_null(self):
        s,r=self.fixture();d=compare_predictions(s,[],s,[])['overall']
        self.assertIsNone(d['coordinate_drift_l2']['mean_px']);self.assertIsNone(d['coverage_change_pp'])

    def test_standard_gt_json_preserves_bbox_and_both_points(self):
        self.freeze()
        spec=importlib.util.spec_from_file_location('label_export',ROOT/'pipeline/runner/03_yolo_labels_to_json.py')
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        a=mod.build_labels_json(self.cfg,1280)[0]
        self.assertEqual(a['boxes'][0]['x_center_1280'],640)
        self.assertEqual(a['keypoints'][0][0]['x_1280'],128)
        self.assertEqual(a['keypoints'][0][1]['vis'],1)

    def test_kpts_artifacts_exposed_and_path_traversal_rejected(self):
        from apps.api.artifacts import metrics_payload,overlay_file_response,evaluation_data_response
        from fastapi import HTTPException
        s,r=self.fixture();out=self.cfg.results_dir/'pt_eval';out.mkdir(parents=True)
        write_json(out/'summary.json',s);(out/'kpts_visualizations').mkdir();(out/'kpts_visualizations/image.png').write_bytes(b'fixture')
        p=metrics_payload(self.cfg)
        self.assertEqual(len(p['stages'][0]['cases']),1)
        self.assertEqual(Path(overlay_file_response(self.cfg,'pt_eval','kpts_visualizations','image.png').path).name,'image.png')
        self.assertRaises(HTTPException,overlay_file_response,self.cfg,'pt_eval','kpts_visualizations','../job_config.json')
        self.assertRaises(HTTPException,evaluation_data_response,self.cfg,'pt_eval','../../job_config.json')

    def test_template_handles_new_legacy_and_null(self):
        from jinja2 import Environment,FileSystemLoader
        s,r=self.fixture()
        s['keypoint_metrics']['overall']['l2']['mean_px']=None
        env=Environment(loader=FileSystemLoader(ROOT/'apps/web/templates'),autoescape=True)
        html=env.get_template('kpts_metrics.html').render(stages=[{'name':'pt_eval','label':'PT','summary':s,'cases':[]},{'name':'onnx_eval','label':'ONNX','summary':{'precision':.5},'cases':[]}],cfg=SimpleNamespace(job_id='fixture'))
        self.assertIn('无样本',html);self.assertIn('历史框评价',html);self.assertIn('K1',html);self.assertNotIn('nan',html)

    def test_legacy_hardware_evaluator_rejects_new_contract(self):
        self.freeze()
        spec=importlib.util.spec_from_file_location('hw_eval',ROOT/'pipeline/runner/eval_fpga_results.py')
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        path=self.root/'gt.json';path.write_text(json.dumps([{'image_name':'image.png','evaluation_contract':self.cfg.evaluation_contract}]))
        self.assertRaisesRegex(ValueError,'Legacy offline',mod.run_eval_json,path,path)

    def test_full_pipeline_can_dispatch_new_contract_without_quantization_in_test(self):
        import runner_core as runner
        from manifest import load_manifest
        self.freeze();calls=[]
        def step(name):
            def run(cfg,manifest,**kwargs):
                calls.append(name if not kwargs else kwargs['input_mode'])
                manifest.setdefault('steps',{}).setdefault(name,{})['status']='completed'
            return run
        with patch.multiple(runner,**{name:step(name) for name in ['step_pt_eval','step_fp32_onnx_eval','step_quantize','step_onnx_eval','step_fpga_test_pack','step_generate_bin','step_merge_bin','step_bundle']}):
            runner.run_full_pipeline(self.cfg)
        self.assertEqual(calls,['step_pt_eval','step_fp32_onnx_eval','step_quantize','direct','step_fpga_test_pack','fpga_side_view','step_generate_bin','step_merge_bin','step_bundle'])
        self.assertEqual(load_manifest(self.cfg.manifest_path)['status'],'completed')

    def test_shared_creation_freezes_metadata_and_manifest(self):
        from apps.api import create_task
        report=SimpleNamespace(ok=True,errors=[])
        with patch.object(create_task.JobConfig,'create_task',return_value=self.cfg),patch.object(create_task,'attach_datasets_to_job'),patch.object(create_task,'apply_test_dataset_nc'),patch.object(create_task,'load_registry',return_value={'test':{'test':self.meta}}),patch.object(create_task,'validate_job_input',return_value=report),patch.object(create_task,'save_report'):
            code,payload=create_task.create_from_shared(display_name='test',onnx_name='test',preprocess_mode='passthrough',cali_dataset_id='cal',test_dataset_id='test',imgsz=1280,model_bytes=b'model')
        self.assertEqual(code,201)
        self.assertEqual(JobConfig.from_job_dir(self.root).evaluation_contract['profile'],'kpts_pixel_v1')
        self.assertTrue((self.root/'input_manifest.json').is_file())

    def test_zip_creation_requires_explicit_metadata(self):
        from apps.api import create_task
        from fastapi import HTTPException
        content=io.BytesIO()
        with zipfile.ZipFile(content,'w') as z:z.writestr('model.pt',b'fixture')
        with patch.object(create_task.JobConfig,'create_task',return_value=self.cfg):
            with self.assertRaises(HTTPException) as cm:
                create_task.create_from_zip(display_name='test',onnx_name='test',preprocess_mode='passthrough',content=content.getvalue())
        self.assertIn('evaluation_metadata.json',cm.exception.detail)

    def test_zip_legacy_creation_records_explicit_version(self):
        from apps.api import create_task
        report=SimpleNamespace(ok=True,errors=[])
        content=io.BytesIO()
        with zipfile.ZipFile(content,'w') as z:
            z.writestr('model.pt',b'fixture')
            z.writestr('evaluation_metadata.json',json.dumps({'evaluation_profile':'legacy_pose_kpt_center_v1','label_schema':'legacy_pose_kpt_center_v1'}))
        with patch.object(create_task.JobConfig,'create_task',return_value=self.cfg),patch.object(create_task,'validate_job_input',return_value=report),patch.object(create_task,'save_report'):
            code,payload=create_task.create_from_zip(display_name='test',onnx_name='test',preprocess_mode='passthrough',content=content.getvalue())
        self.assertEqual(code,201)
        self.assertIsNone(self.cfg.evaluation_contract)
        self.assertEqual(json.loads((self.root/'evaluation_metadata.json').read_text())['label_schema'],'legacy_pose_kpt_center_v1')

if __name__=='__main__':unittest.main(verbosity=2)
