"""KPTS evaluation for FP32, FP16, quantized ONNX and software input roundtrip."""
from __future__ import annotations
import ast
import csv
import datetime
import json
import os
from pathlib import Path
import re
import time
import cv2
import numpy as np
from kpts_contract import verify_inputs
from kpts_metrics import normalize_names, aggregate_keypoints, canonical_sha256, point_records
from kpts_pt_eval import sha256, write_json, _overlay, runtime_identity
from kpts_compare import compare_predictions
from eval_common import aggregate_detection_metrics, evaluate_image_pair, match_detection_assignments, ensure_nms_imported, run_onnx_batch
from preprocess import FPGA_ROUNDTRIP_GEOMETRY, fpga_camera_view_to_net1280, imread_unicode, uses_camera_roundtrip
from env import ORT_PROVIDERS, create_ort_session

def decode_pose_detections(detections,nc):
    d=np.asarray(detections,dtype=np.float64)
    if not d.size:return [],[]
    if d.ndim!=2 or d.shape[1]!=12:
        raise ValueError('Expected exactly bbox/conf/class + 2x(x,y,q) after NMS')
    if not np.isfinite(d[:,:6]).all() or not np.equal(d[:,5],np.floor(d[:,5])).all() or (d[:,5]<0).any() or (d[:,5]>=nc).any():
        raise ValueError('Invalid ONNX box/class output')
    return d[:,:6].tolist(),d[:,6:].reshape(-1,2,3).tolist()

def model_session(path,contract,onnx_device=None,*,model_role='quantized'):
    import onnxruntime as ort
    options=ort.SessionOptions()
    options.intra_op_num_threads=max(1,int(os.environ.get('KPTS_ORT_THREADS','8')))
    provider=ORT_PROVIDERS.get(onnx_device) or os.environ.get('KPTS_ORT_PROVIDER','CPUExecutionProvider')
    if provider not in ort.get_available_providers():raise RuntimeError('Requested ORT provider unavailable: '+provider)
    fp32_cuda = model_role == 'fp32' and provider == ORT_PROVIDERS['cuda']
    providers = [(provider, {'use_tf32': '0'})] if fp32_cuda else [provider]
    session=create_ort_session(path,providers,options=options,require_cuda=onnx_device=='cuda' or fp32_cuda)
    if fp32_cuda and session.get_provider_options()[provider].get('use_tf32') != '0':
        raise RuntimeError('FP32 ONNX baseline requires TF32 disabled on CUDA')
    inputs,outputs=session.get_inputs(),session.get_outputs()
    if len(inputs)!=1 or inputs[0].shape!=[1,1,1280,1280] or inputs[0].type not in ['tensor(float16)','tensor(float)']:
        raise ValueError('Unexpected ONNX input ABI')
    if len(outputs)!=1 or outputs[0].shape!=[1,4+contract['nc']+6,34000]:
        raise ValueError('Unexpected ONNX pose output ABI')
    if model_role == 'fp32' and (inputs[0].type != 'tensor(float)' or outputs[0].type != 'tensor(float)'):
        raise ValueError('FP32 ONNX baseline requires FLOAT input and output')
    meta=session.get_modelmeta().custom_metadata_map
    if ast.literal_eval(meta.get('kpt_shape','None'))!=[2,3] or normalize_names(ast.literal_eval(meta.get('names','None')),contract['nc'])!=normalize_names(contract['class_names'],contract['nc']):
        raise ValueError('ONNX keypoint/class metadata differs from frozen contract')
    return session,inputs[0],outputs[0],ort.__version__

def run_kpts_onnx_eval(cfg,model_path,input_mode,*,model_role='quantized',batch_size=8):
    started=time.perf_counter()
    images,gt=verify_inputs(cfg);c=cfg.evaluation_contract
    side=input_mode=='fpga_side_view'
    if side and model_role!='quantized':raise ValueError('Input roundtrip requires quantized model')
    stages={'fp32':'onnx_fp32_eval','fp16':'onnx_fp16_eval','quantized':'onnx_eval'}
    if model_role not in stages:raise ValueError('Unknown model role')
    stage='fpga_input_roundtrip_eval' if side else stages[model_role]
    output=cfg.results_dir/stage;partial=output.with_name(output.name+'.partial')
    if output.exists() or partial.exists():raise FileExistsError('Refusing to overwrite final/partial '+stage)
    model_path=Path(model_path);model_hash=sha256(model_path)
    provenance_path=cfg.results_dir/'model_artifacts.json'
    if c.get('execution_scope')=='full_pipeline_v1' or provenance_path.exists():
        provenance=json.loads(provenance_path.read_text())
        if provenance['source_pt_sha256']!=c['model_sha256'] or provenance.get(model_role)!=model_hash:
            raise ValueError('ONNX artifact provenance differs from frozen PT/model role')
    session,inp,out,version=model_session(model_path,c,cfg.onnx_device,model_role=model_role)
    source_root=cfg.fpga_test_pack_dir/'side_view' if side else cfg.test_images_dir
    camera_roundtrip = side and uses_camera_roundtrip(cfg.fpga_test_pack_dir)
    if side:
        actual={p.stem for p in source_root.glob('*.png')}
        if actual!={p.stem for p in images}:raise ValueError('Incomplete/extra input roundtrip images')
        pack_manifest=json.loads((cfg.fpga_test_pack_dir/'manifest.json').read_text())
        if {r['image_name'] for r in pack_manifest}!={p.name for p in images}:raise ValueError('Pack manifest differs from frozen source set')
        for r in pack_manifest:
            if r.get('evaluation_contract_sha256')!=canonical_sha256(c):raise ValueError('Pack contract identity mismatch')
            for field in ['side_view','bin']:
                path=(cfg.fpga_test_pack_dir/r[field]).resolve()
                if not path.is_relative_to(cfg.fpga_test_pack_dir.resolve()) or sha256(path)!=r[field+'_sha256']:
                    raise ValueError('Pack artifact changed: '+r['image_name'])
    partial.mkdir(parents=True);(partial/'kpts_visualizations').mkdir()
    ensure_nms_imported()
    dtype=np.float16 if inp.type=='tensor(float16)' else np.float32
    all_points=[];records=[];per_image=[];input_rows=[]
    for i,image in enumerate(images):
        source=source_root/(image.stem+'.png') if side else image
        plane=imread_unicode(source,flags=cv2.IMREAD_UNCHANGED)
        if plane.dtype!=np.uint8 or plane.shape!=((2000,2000) if side else (1280,1280)):
            raise ValueError('Unexpected stage input geometry: '+source.name)
        if camera_roundtrip:
            plane = fpga_camera_view_to_net1280(plane)
        elif side:
            plane = cv2.resize(plane, (1280, 1280), interpolation=cv2.INTER_LINEAR)
        tensor=(plane.astype(dtype)/dtype(255))[None,None]
        d=run_onnx_batch(session,inp.name,out.name,tensor,cfg.conf,cfg.iou,cfg.max_det,cfg.nc,max_ort_batch=1)[0]
        boxes,kpts=decode_pose_detections(d,cfg.nc)
        objects=gt[image.name];gt_boxes=[o['bbox'] for o in objects]
        metrics=evaluate_image_pair(boxes,gt_boxes,cfg.nc,c['match_iou'])
        pairs,fp,fn=match_detection_assignments(boxes,gt_boxes,c['match_iou'])
        difficulty=re.search(r'_(easy|medium|hard|extreme)_',image.name)
        points=point_records(objects,kpts,pairs,image=image.name,width=1280,height=1280,difficulty=difficulty[1] if difficulty else 'unknown')
        all_points.extend(points);per_image.append({**metrics,'image':image.name})
        records.append({'image':image.name,'pred_boxes':boxes,'pred_keypoints':[[[float(v) if np.isfinite(v) else None for v in p] for p in k] for k in kpts],
                        'ground_truth':objects,'matches':[list(p) for p in pairs],'false_positive_indices':fp,'false_negative_indices':fn,'metrics':metrics,'keypoint_records':points})
        input_rows.append({'image':image.name,'stage_input_sha256':sha256(source)})
        base=imread_unicode(image,flags=cv2.IMREAD_UNCHANGED)
        canvas=_overlay(base,objects,boxes,kpts,normalize_names(c['class_names'],cfg.nc),metrics,'ONNX-RT' if side else 'ONNX')
        ok,data=cv2.imencode('.png',canvas,[cv2.IMWRITE_PNG_COMPRESSION,3])
        if not ok:raise RuntimeError('Overlay encode failure')
        data.tofile(partial/'kpts_visualizations'/image.name)
        if (i+1)%10==0 or i+1==len(images):print(f'KPTS {stage} {i+1}/{len(images)}',flush=True)
    bbox=aggregate_detection_metrics(per_image,cfg.nc)
    summary={**bbox,'evaluation_profile':'kpts_pixel_v1','primary_metric':'keypoints','evaluation_contract':c,
             'evaluation_contract_sha256':canonical_sha256(c),'bbox_metrics':bbox,'keypoint_metrics':aggregate_keypoints(all_points,normalize_names(c['class_names'],cfg.nc)),
             'model_role':model_role,'input_mode':input_mode,'model_artifact_sha256':model_hash,
             'metric_definitions':{'pixel_error':'matched bbox center distance, NOT keypoint error','mAP':'legacy mean(per-class precision*recall) proxy; NOT COCO/Pose mAP'},
             'acceptance':{'functional_status':'PASS','business_accuracy':'not_assessed_thresholds_pending','business_geographic_semantics':c['keypoint_semantics_status'],'hardware':'not_tested'}}
    if side:
        refs=['onnx_eval']
    elif model_role=='fp32':
        refs=['pt_eval']
    elif model_role=='fp16':
        refs=['onnx_fp32_eval','pt_eval'] if cfg.fp32_baseline else ['pt_eval']
    else:
        refs=['onnx_fp16_eval','pt_eval']
    drift={}
    for name in refs:
        ref=cfg.results_dir/name
        if not (ref/'summary.json').exists():
            if c.get('execution_scope')=='full_pipeline_v1':raise ValueError('Missing required reference '+name)
            drift[name]={'status':'not_available'};continue
        drift[name]=compare_predictions(json.loads((ref/'summary.json').read_text()),json.loads((ref/'predictions_and_ground_truth.json').read_text()),summary,records)
    summary['prediction_drift']=drift
    for name,value in [('summary.json',summary),('evaluation_contract.json',c),('per_image.json',per_image),('predictions_and_ground_truth.json',records),('prediction_drift.json',drift)]:write_json(partial/name,value)
    for name,rows in [('keypoints_per_point.csv',all_points),('per_image.csv',[{k:r[k] for k in ['image','TP','FP','FN','precision','recall','f1']} for r in per_image])]:
        with (partial/name).open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else ['image']);writer.writeheader();writer.writerows(rows)
    verify_inputs(cfg)
    if sha256(model_path)!=model_hash:raise ValueError('ONNX model changed during inference')
    for r in input_rows:
        p=source_root/(Path(r['image']).stem+'.png') if side else source_root/r['image']
        if sha256(p)!=r['stage_input_sha256']:raise ValueError('Stage image changed during inference')
    geometry = "net1280_identity"
    if side:
        geometry = FPGA_ROUNDTRIP_GEOMETRY if camera_roundtrip else "legacy_camera2000_resize1280"
    write_json(partial/'run_metadata.json',{'finished_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'elapsed_seconds':time.perf_counter()-started,
               'model_sha256':model_hash,'source_pt_sha256':c['model_sha256'],'input_manifest_sha256':c['input_manifest_sha256'],
               'evaluation_contract_sha256':canonical_sha256(c),'onnxruntime':version,'providers':session.get_providers(),
               'input_dtype':str(dtype),'model_role':model_role,'input_mode':input_mode,'stage_inputs':input_rows,
               'cuda_tf32_disabled':model_role=='fp32' and session.get_providers()[0]==ORT_PROVIDERS['cuda'],
               'geometry':geometry,
               **runtime_identity(),
               'code_sha256':{p.name:sha256(p) for p in [Path(__file__),Path(__file__).with_name('kpts_metrics.py'),Path(__file__).with_name('kpts_compare.py'),Path(__file__).with_name('kpts_contract.py')]}})
    (partial/'VERIFIED').write_text(f'profile=kpts_pixel_v1\nimages={len(images)}\nhardware=NOT_TESTED\n')
    (partial/'SHA256SUMS').write_text(''.join(f'{sha256(p)}  {p.relative_to(partial).as_posix()}\n' for p in sorted(partial.rglob('*')) if p.is_file() and p.name!='SHA256SUMS'))
    partial.rename(output)
    return 0
