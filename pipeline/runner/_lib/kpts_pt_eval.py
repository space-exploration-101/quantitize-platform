"""Opt-in KPTS v1 PT evaluation; historical entry point remains unchanged."""
from __future__ import annotations

import csv
from collections import Counter
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import time
import socket

import cv2
import numpy as np

from eval_common import (aggregate_detection_metrics, evaluate_image_pair,
                         list_test_images, match_detection_assignments)
from kpts_metrics import (aggregate_keypoints, canonical_sha256, legacy_boxes,
                          normalize_names, parse_pose_labels, point_records, validate_contract)
from preprocess import imread_unicode


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def runtime_identity():
    hostname=socket.gethostname();image_id=os.environ.get("KPTS_RUNTIME_IMAGE_ID")
    identity=Path(__file__).with_name("kpts_runtime_identity.json")
    if not image_id and identity.is_file():
        record=json.loads(identity.read_text())
        if hostname==record["container_id"][:12]:image_id=record["image_id"]
    return {"container_hostname":hostname,"runtime_image_id":image_id}


def _overlay(image, objects, boxes, keypoints, names, metrics, prediction_label="PT"):
    canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    green, red = (0,255,0), (0,0,255)
    def text(value, x, y, color, scale=0.55):
        width, height = canvas.shape[1], canvas.shape[0]
        (tw, th), base = cv2.getTextSize(value, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        x = max(2,min(int(x),max(2,width-tw-4)))
        y = max(th+3,min(int(y),height-base-3))
        cv2.rectangle(canvas,(x-2,y-th-3),(min(width-1,x+tw+2),y+base+2),(0,0,0),-1)
        cv2.putText(canvas,value,(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)
    for gi, obj in enumerate(objects):
        x1,y1,x2,y2 = map(int,obj["bbox"][:4])
        cv2.rectangle(canvas,(x1,y1),(x2,y2),green,2)
        text(f"GT G{gi+1} {names[obj['class_id']]}",x1,y1-6,green)
        for ki,(x,y,v) in enumerate(obj["keypoints"]):
            if v:
                cv2.circle(canvas,(round(x),round(y)),5,green,-1)
                text(f"G{gi+1} K{ki+1}",x+9,y-8,green,0.45)
    for pi, box in enumerate(boxes):
        x1,y1,x2,y2 = map(int,box[:4])
        cv2.rectangle(canvas,(x1,y1),(x2,y2),red,1)
        text(f"{prediction_label} P{pi+1} {names[int(box[5])]} {box[4]:.2f}",x1,y2+20,red)
        for ki,(x,y,q) in enumerate(keypoints[pi]):
            if np.isfinite([x,y,q]).all() and q>=0.5:
                cv2.drawMarker(canvas,(round(x),round(y)),red,cv2.MARKER_TILTED_CROSS,16,2)
                text(f"P{pi+1} K{ki+1} {q:.2f}",x+9,y+18,red,0.45)
    cv2.rectangle(canvas,(0,0),(canvas.shape[1]-1,74),(0,0,0),-1)
    text("GREEN=GT bbox/keypoints",10,22,green,0.6)
    text(f"RED={prediction_label} bbox/keypoints",650,22,red,0.6)
    text(f"KPTS v1 | TP={metrics['TP']} FP={metrics['FP']} FN={metrics['FN']} | conf>=0.25, keypoint q>=0.5",10,52,(255,255,255))
    return canvas


def _decode_pt_result(result, nc):
    """Normalize empty Ultralytics pose results without hiding nonempty corruption."""
    boxes = result.boxes.data.detach().cpu().numpy().tolist() if result.boxes is not None else []
    data = result.keypoints.data.detach().cpu().numpy() if result.keypoints is not None else None
    # Some Ultralytics versions wrap an empty (0, 6) pose tail as (1, 0, 6).
    # Accept it only when both the box list and keypoint storage are empty.
    if not boxes and (data is None or data.size == 0):
        return [], []
    keypoints = data.tolist() if data is not None else []
    if len(boxes) != len(keypoints) or any(len(k) != 2 or any(len(p) != 3 for p in k) for k in keypoints):
        raise ValueError("Missing/malformed predicted keypoints")
    if any(len(b) != 6 or not np.isfinite(b).all() or not 0 <= int(b[5]) < nc for b in boxes):
        raise ValueError("Invalid predicted box/class")
    return boxes, keypoints


def run_kpts_pt_eval(cfg):
    started = time.perf_counter()
    from kpts_contract import verify_inputs
    verify_inputs(cfg)
    contract = validate_contract(cfg.evaluation_contract, cfg.nc, cfg.imgsz, cfg.conf, cfg.iou, cfg.max_det)
    if cfg.input_channels != 1 or cfg.preprocess_mode != "passthrough":
        raise ValueError("KPTS v1 PT requires explicit existing Gray1 passthrough input")
    expected_names = normalize_names(contract["class_names"], cfg.nc)
    output = cfg.pt_eval_dir()
    partial = output.with_name(output.name+".partial")
    if output.exists() or partial.exists():
        raise FileExistsError("Use a new evaluation job; refusing to overwrite final/partial PT results")
    partial.mkdir(parents=True)
    (partial/"kpts_visualizations").mkdir()
    manifest_path = cfg.job_root/"input_manifest.json"
    if sha256(manifest_path) != contract["input_manifest_sha256"]:
        raise ValueError("Input manifest SHA-256 mismatch")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if sha256(cfg.model_pt) != contract["model_sha256"] or manifest["model_sha256"] != contract["model_sha256"]:
        raise ValueError("Model SHA-256 mismatch")
    if normalize_names(manifest["class_names"],cfg.nc) != expected_names:
        raise ValueError("Manifest and evaluation contract class order differ")
    images = list_test_images(cfg.test_images_dir)
    expected = {r["filename"]:r for r in manifest["test"]}
    if not expected or len(expected)!=len(manifest["test"]) or {p.name for p in images}!=set(expected):
        raise ValueError("Test image set differs from frozen manifest")
    if {p.stem for p in images}!={p.stem for p in cfg.test_labels_dir.glob("*.txt")}:
        raise ValueError("Test image/label pairing mismatch")
    gt_by_name = {}
    input_hashes = []
    for image in images:
        row=expected[image.name];label=cfg.test_labels_dir/(image.stem+".txt")
        image_sha,label_sha=sha256(image),sha256(label)
        if image_sha!=row["image_sha256"] or label_sha!=row["label_sha256"]:
            raise ValueError(f"Frozen input mismatch: {image.name}")
        gray=imread_unicode(image,flags=cv2.IMREAD_UNCHANGED)
        if gray.shape!=(1280,1280) or gray.dtype!=np.uint8:
            raise ValueError(f"Expected unmodified net1280 Gray1 PNG: {image.name}")
        gt_by_name[image.name]=parse_pose_labels(label,1280,1280,cfg.nc)
        input_hashes.append({"image":image.name,"image_sha256":image_sha,"label_sha256":label_sha})
    write_json(partial/"evaluation_contract.json",contract)
    write_json(partial/"input_identity.json",{"model_sha256":contract["model_sha256"],
               "input_manifest_sha256":contract["input_manifest_sha256"],"images":input_hashes})

    import torch
    import ultralytics
    from ultralytics import YOLO
    torch.set_num_threads(max(1,int(os.environ.get("PT_EVAL_THREADS","4"))))
    model=YOLO(str(cfg.model_pt))
    if normalize_names(model.names,cfg.nc)!=expected_names:
        raise ValueError("Checkpoint and dataset class order differ")
    if list(model.model.model[-1].kpt_shape)!=[2,3]:
        raise ValueError("Checkpoint does not emit the contracted two keypoints")
    model.model.eval().float().fuse(verbose=False)
    first=next(m for m in model.model.modules() if isinstance(m,torch.nn.Conv2d))
    if first.in_channels!=1:
        raise ValueError("Checkpoint input channels are not Gray1")
    probes=[]
    def check_tensor(module,args):
        x=args[0]
        if tuple(x.shape[1:])!=(1,1280,1280) or x.dtype!=torch.float32:
            raise ValueError(f"Unexpected inference tensor: {tuple(x.shape)} {x.dtype}")
        if not probes or (len(probes)<3 and list(x.shape)!=probes[-1]["shape"]):
            lo,hi=float(x.min()),float(x.max())
            if not np.isfinite([lo,hi]).all() or lo<0 or hi>1:
                raise ValueError("Input normalization mismatch")
            probes.append({"shape":list(x.shape),"dtype":str(x.dtype),"device":str(x.device),"min":lo,"max":hi})
    handle=first.register_forward_pre_hook(check_tensor)
    per_image=[];all_points=[];raw_records=[];legacy_metrics=[]
    batch_size=max(1,int(os.environ.get("PT_EVAL_BATCH_SIZE","2")))
    device=os.environ.get("PT_EVAL_DEVICE","0")
    for start in range(0,len(images),batch_size):
        paths=images[start:start+batch_size]
        planes=[imread_unicode(p,flags=cv2.IMREAD_UNCHANGED) for p in paths]
        results=model.predict(source=[p[:,:,None].copy() for p in planes],imgsz=cfg.imgsz,
                              conf=cfg.conf,iou=cfg.iou,max_det=cfg.max_det,batch=batch_size,
                              device=device,half=False,rect=False,augment=False,save=False,verbose=False)
        if len(results)!=len(paths):
            raise RuntimeError("Inference result count differs from image batch")
        for image,gray,result in zip(paths,planes,results):
            try:
                boxes, keypoints = _decode_pt_result(result, cfg.nc)
            except ValueError as exc:
                raise ValueError(f"{image.name}: {exc}") from exc
            objects=gt_by_name[image.name]
            gt_boxes=[o["bbox"] for o in objects]
            metrics=evaluate_image_pair(boxes,gt_boxes,cfg.nc,contract["match_iou"])
            pairs,fp,fn=match_detection_assignments(boxes,gt_boxes,contract["match_iou"])
            difficulty_match=re.search(r"_(easy|medium|hard|extreme)_",image.name)
            points=point_records(objects,keypoints,pairs,image=image.name,width=1280,height=1280,
                                 difficulty=difficulty_match[1] if difficulty_match else "unknown")
            all_points.extend(points)
            per_image.append({**metrics,"image":image.name})
            legacy_metrics.append(evaluate_image_pair(boxes,legacy_boxes(objects),cfg.nc,contract["match_iou"]))
            raw_records.append({"image":image.name,"pred_boxes":boxes,"pred_keypoints":[[[float(x) if np.isfinite(x) else None for x in p] for p in k] for k in keypoints],
                                "ground_truth":objects,"matches":[list(p) for p in pairs],
                                "false_positive_indices":fp,"false_negative_indices":fn,
                                "metrics":metrics,"keypoint_records":points})
            canvas=_overlay(gray,objects,boxes,keypoints,expected_names,metrics)
            ok,encoded=cv2.imencode(".png",canvas,[cv2.IMWRITE_PNG_COMPRESSION,3])
            if not ok:
                raise RuntimeError("Visualization encoding failed")
            target=partial/"kpts_visualizations"/image.name
            temp=target.with_name(target.name+".partial")
            encoded.tofile(temp);temp.rename(target)
        print(f"KPTS PT {min(start+batch_size,len(images))}/{len(images)}",flush=True)
    handle.remove()
    if not probes:
        raise RuntimeError("First-convolution input was not observed")
    bbox=aggregate_detection_metrics(per_image,cfg.nc)
    kp=aggregate_keypoints(all_points,expected_names)
    diagnostic=aggregate_detection_metrics(legacy_metrics,cfg.nc)
    summary={**bbox,"evaluation_profile":"kpts_pixel_v1","primary_metric":"keypoints",
             "bbox_metrics":bbox,"keypoint_metrics":kp,"evaluation_contract":contract,
             "evaluation_contract_sha256":canonical_sha256(contract),
             "metric_definitions":{"precision_recall_f1":"auxiliary bbox detection metrics",
                                   "pixel_error":"matched bbox center distance, NOT keypoint error",
                                   "mAP":"legacy mean(per-class precision*recall) proxy; NOT COCO/Pose mAP"},
             "compatibility_diagnostics":{"same_predictions_legacy_gt_bbox_metrics":diagnostic},
             "acceptance":{"functional_status":"PASS","business_geographic_semantics":"not_yet_verified_per_class",
                           "business_accuracy":"not_assessed_thresholds_pending","quantization":"not_run"}}
    write_json(partial/"summary.json",summary)
    write_json(partial/"per_image.json",per_image)
    write_json(partial/"predictions_and_ground_truth.json",raw_records)
    with (partial/"keypoints_per_point.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(all_points[0]) if all_points else ["image","keypoint","status"])
        writer.writeheader();writer.writerows(all_points)
    with (partial/"per_image.csv").open("w",encoding="utf-8-sig",newline="") as f:
        fields=["image","TP","FP","FN","precision","recall","f1"]
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        writer.writerows({k:r[k] for k in fields} for r in per_image)
    code_root=Path(__file__).resolve().parents[1]
    files=[Path(__file__),Path(__file__).with_name("kpts_metrics.py"),Path(__file__).with_name("job_config.py"),Path(__file__).with_name("kpts_contract.py"),code_root/"01_pt_eval.py"]
    write_json(partial/"run_metadata.json",{"finished_at":datetime.datetime.now(datetime.timezone.utc).isoformat(),
               "elapsed_seconds":time.perf_counter()-started,"scope":"PT reevaluation only",
               "model_sha256":sha256(cfg.model_pt),"input_manifest_sha256":sha256(manifest_path),
               "evaluation_contract_sha256":canonical_sha256(contract),"code_sha256":{p.name:sha256(p) for p in files},
               "torch":torch.__version__,"ultralytics":ultralytics.__version__,"batch_size":batch_size,
               "device":device,"first_conv_inputs":probes,
               "source_commit":os.environ.get("KPTS_SOURCE_COMMIT"),**runtime_identity()})
    if len(list((partial/"kpts_visualizations").glob("*.png")))!=len(images):
        raise RuntimeError("Incomplete visualization set")
    (partial/"VERIFIED").write_text(f"scope=PT_ONLY\nprofile=kpts_pixel_v1\nimages={len(images)}\nquantization=NOT_RUN\n",encoding="ascii")
    (partial/"SHA256SUMS").write_text("".join(f"{sha256(p)}  {p.relative_to(partial).as_posix()}\n" for p in sorted(partial.rglob("*")) if p.is_file() and p.name!="SHA256SUMS"),encoding="utf-8")
    verify_inputs(cfg)
    partial.rename(output)
    print("KPTS_SUMMARY",json.dumps({"bbox_TP":bbox["TP"],"bbox_FP":bbox["FP"],"bbox_FN":bbox["FN"],"keypoints":kp["overall"],"per_keypoint":kp["per_keypoint"]}),flush=True)
    return 0
