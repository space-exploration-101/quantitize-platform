"""Freeze evaluation inputs at creation; verify them before every KPTS stage."""
from __future__ import annotations
import json
from pathlib import Path
import cv2
import numpy as np
from kpts_metrics import normalize_names, parse_pose_labels, validate_contract
from kpts_pt_eval import sha256, write_json
from eval_common import list_test_images
from preprocess import imread_unicode

LEGACY = 'legacy_pose_kpt_center_v1'

def freeze_evaluation(cfg, metadata):
    if not isinstance(metadata, dict):
        raise ValueError('New datasets/uploads require explicit evaluation metadata')
    profile=metadata.get('evaluation_profile')
    if profile==LEGACY:
        if metadata.get('label_schema')!=LEGACY:
            raise ValueError('Legacy profile requires explicit legacy label schema')
        cfg.evaluation_contract=None
        cfg.fp32_baseline=False
        write_json(cfg.job_root/'evaluation_metadata.json',{**metadata,'model_sha256':sha256(cfg.model_pt)})
        return
    if profile!='kpts_pixel_v1' or metadata.get('label_schema')!='yolo_pose_normalized_v1':
        raise ValueError('Unknown evaluation profile or label schema')
    if cfg.imgsz!=1280 or cfg.input_channels!=1 or cfg.preprocess_mode!='passthrough':
        raise ValueError('KPTS v1 requires net1280 Gray1 passthrough')
    if metadata.get('coordinate_space')!='net1280_pixels' or metadata.get('kpt_shape')!=[2,3]:
        raise ValueError('Explicit net1280 coordinate space and kpt_shape=[2,3] required')
    if metadata.get('label_wh_ref'):
        raise ValueError('Standard labels cannot use legacy label_wh_ref')
    names=normalize_names(metadata.get('class_names'),cfg.nc)
    model_hash=sha256(cfg.model_pt)
    if metadata.get('model_sha256') and metadata['model_sha256']!=model_hash:
        raise ValueError('Uploaded model differs from dataset-bound model SHA-256')
    images=list_test_images(cfg.test_images_dir)
    manifest={'schema':'kpts_input_manifest_v1','model_sha256':model_hash,
              'class_names':names,'test':[]}
    for p in images:
        label=cfg.test_labels_dir/(p.stem+'.txt')
        manifest['test'].append({'filename':p.name,'image_sha256':sha256(p),'label_sha256':sha256(label)})
    target=cfg.job_root/'input_manifest.json'
    if target.exists():raise FileExistsError('Refusing to replace frozen input manifest')
    write_json(target,manifest)
    contract={'schema_version':1,'profile':'kpts_pixel_v1','label_schema':'yolo_pose_normalized_v1',
              'coordinate_space':'net1280_pixels','kpt_shape':[2,3],'keypoint_names':['K1','K2'],
              'association':'same_class_confidence_greedy_iou','gt_eligible_visibility':[1,2],
              'pred_keypoint_confidence':0.5,'success_radii_px':[1,2,5],'match_iou':0.5,
              'imgsz':1280,'nc':cfg.nc,'conf':cfg.conf,'nms_iou':cfg.iou,'max_det':cfg.max_det,
              'input_semantics':'gray1','precision':'FP32','class_names':names,
              'model_sha256':model_hash,'input_manifest_sha256':sha256(target),
              'keypoint_semantics_status':metadata.get('keypoint_semantics_status'),
              'execution_scope':'full_pipeline_v1'}
    if metadata.get('keypoint_semantics_version'):
        contract['keypoint_semantics_version']=metadata['keypoint_semantics_version']
    cfg.evaluation_contract=contract
    verify_inputs(cfg)
    cfg.fp32_baseline=True

def verify_inputs(cfg):
    c=validate_contract(cfg.evaluation_contract,cfg.nc,cfg.imgsz,cfg.conf,cfg.iou,cfg.max_det)
    if cfg.preprocess_mode!='passthrough' or cfg.input_channels!=1:
        raise ValueError('KPTS contract requires Gray1 passthrough')
    path=cfg.job_root/'input_manifest.json'
    if sha256(path)!=c['input_manifest_sha256'] or sha256(cfg.model_pt)!=c['model_sha256']:
        raise ValueError('Frozen model/input-manifest SHA-256 mismatch')
    manifest=json.loads(path.read_text(encoding='utf-8-sig'))
    if manifest['model_sha256']!=c['model_sha256'] or normalize_names(manifest['class_names'],cfg.nc)!=normalize_names(c['class_names'],cfg.nc):
        raise ValueError('Manifest model/class identity differs from contract')
    images=list_test_images(cfg.test_images_dir)
    expected={r['filename']:r for r in manifest['test']}
    if not images or len(expected)!=len(manifest['test']) or {p.name for p in images}!=set(expected):
        raise ValueError('Test image set differs from frozen manifest')
    if len({p.stem for p in images})!=len(images) or {p.stem for p in images}!={p.stem for p in cfg.test_labels_dir.glob('*.txt')}:
        raise ValueError('Test image/label pairing mismatch')
    objects={}
    for p in images:
        label=cfg.test_labels_dir/(p.stem+'.txt');r=expected[p.name]
        if sha256(p)!=r['image_sha256'] or sha256(label)!=r['label_sha256']:
            raise ValueError('Frozen image/label changed: '+p.name)
        plane=imread_unicode(p,flags=cv2.IMREAD_UNCHANGED)
        if plane.shape!=(1280,1280) or plane.dtype!=np.uint8:
            raise ValueError('KPTS requires existing uint8 net1280 Gray1: '+p.name)
        objects[p.name]=parse_pose_labels(label,1280,1280,cfg.nc)
    return images,objects

def require_full_scope(cfg):
    if cfg.evaluation_contract.get('execution_scope')!='full_pipeline_v1':
        raise ValueError('PT-only contract cannot run full pipeline; create a new versioned job')
    return verify_inputs(cfg)
