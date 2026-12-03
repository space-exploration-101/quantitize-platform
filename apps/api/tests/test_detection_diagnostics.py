from pathlib import Path
import json,os,sys,tempfile,unittest
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from apps.api.artifacts import detection_diagnostics

class DetectionDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.stage=self.root/'pt_eval';self.stage.mkdir()
        self.cfg=type('Config',(),{'results_dir':self.root})()
    def record(self,name='image.png',pred=None,gt=None,metrics=None):
        return {'image':name,'pred_boxes':pred if pred is not None else [[0,0,10,10,.9,1]],
                'ground_truth':[{'bbox':b} for b in (gt if gt is not None else [[0,0,10,10,0]])],
                'metrics':metrics or {'TP':0,'FP':1,'FN':1}}
    def evaluate(self,records,counts):
        (self.stage/'predictions_and_ground_truth.json').write_text(json.dumps(records))
        summary={**counts,'n_images':len(records),'evaluation_profile':'kpts_pixel_v1','evaluation_contract':{'match_iou':.5}}
        return detection_diagnostics(self.cfg,'pt_eval',summary)
    def test_wrong_class_is_subset_of_both_fp_fn(self):
        d=self.evaluate([self.record()],{'TP':0,'FP':1,'FN':1})
        self.assertEqual(d['class_error_count'],1);self.assertEqual(d['counts']['FP'],1)
        self.assertEqual(d['counts']['FN'],1);self.assertEqual(d['fp_excluding_class_errors'],0)
    def test_low_overlap_is_not_called_class_error(self):
        d=self.evaluate([self.record(pred=[[30,30,40,40,.9,1]])],{'TP':0,'FP':1,'FN':1})
        self.assertEqual(d['class_error_count'],0);self.assertEqual(d['image_counts'],{'class_error':0,'fp':1,'fn':1})
    def test_duplicate_prediction_retains_false_positive(self):
        r=self.record(pred=[[0,0,10,10,.9,0],[0,0,10,10,.8,0]],metrics={'TP':1,'FP':1,'FN':0})
        d=self.evaluate([r],{'TP':1,'FP':1,'FN':0})
        self.assertEqual(d['class_error_count'],0);self.assertEqual(d['counts']['FP'],1)
    def test_absent_raw_and_legacy_samples_do_not_become_zero(self):
        (self.stage/'error_cases.json').write_text(json.dumps({'groups':{'class_error':[]}}))
        d=detection_diagnostics(self.cfg,'pt_eval',{'TP':5,'FP':2,'FN':3})
        self.assertTrue(d['legacy_samples_exported']);self.assertIsNone(d['class_error_count'])
        self.assertEqual(d['counts']['FP'],2);self.assertIsNone(d['image_counts'])
    def test_inconsistent_raw_metrics_do_not_produce_false_success(self):
        d=self.evaluate([self.record(metrics={'TP':99,'FP':1,'FN':1})],{'TP':0,'FP':1,'FN':1})
        self.assertEqual(d['status'],'unavailable_or_inconsistent');self.assertIsNone(d['class_error_count'])
    def test_counts_are_not_capped_by_samples(self):
        d=self.evaluate([self.record(f'image_{i:02}.png') for i in range(15)],{'TP':0,'FP':15,'FN':15})
        self.assertEqual(d['class_error_count'],15);self.assertEqual(d['image_counts']['fp'],15)
        self.assertEqual(len(d['sample_cases']['fp']),10)
    def test_true_zero_requires_complete_data(self):
        d=self.evaluate([self.record(pred=[],gt=[],metrics={'TP':0,'FP':0,'FN':0})],{'TP':0,'FP':0,'FN':0})
        self.assertEqual(d['status'],'complete');self.assertEqual(d['class_error_count'],0)
    @unittest.skipUnless(os.environ.get('DETECTION_GOLDEN_ROOT'),'Saved 500-image task fixture not mounted')
    def test_saved_500_predictions_keep_reported_counts(self):
        root=Path(os.environ['DETECTION_GOLDEN_ROOT'])
        expected={'pt_eval':[553,85,90],'onnx_fp16_eval':[553,85,90],'onnx_eval':[554,84,89],'fpga_input_roundtrip_eval':[626,14,17]}
        for name,counts in expected.items():
            cfg=type('Config',(),{'results_dir':root})()
            d=detection_diagnostics(cfg,name,json.loads((root/name/'summary.json').read_text()))
            self.assertEqual(d['status'],'complete');self.assertEqual(d['n_images'],500)
            self.assertEqual([d['counts'][k] for k in ['TP','FP','FN']],counts)
            self.assertLessEqual(d['class_error_count'],min(counts[1:]))

if __name__=='__main__':unittest.main(verbosity=2)
