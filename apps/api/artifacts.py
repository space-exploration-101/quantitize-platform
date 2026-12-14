#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务指标、清单、评测样例图（JSON / 文件，带路径穿越保护）。"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import HTTPException
from fastapi.responses import FileResponse, PlainTextResponse

from apps.api._paths import setup_pipeline_imports

setup_pipeline_imports()

from bundle_inventory import format_bytes, inventory_job_dir, inventory_zip  # noqa: E402
from constants import IMAGE_EXTS  # noqa: E402
from job_config import JobConfig  # noqa: E402
from shared_datasets import load_registry  # noqa: E402
from eval_common import split_error_assignments  # noqa: E402

EVAL_NAMES = ("pt_eval", "onnx_fp32_eval", "onnx_fp16_eval", "onnx_eval", "fpga_input_roundtrip_eval", "fpga_eval")
CASE_SUBDIRS = ("error_cases", "success_cases", "kpts_visualizations")
_SAFE_FILENAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,255}$")
_IMAGE_MIME = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
}


def _load_json(path: Path) -> Optional[dict]:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def _attach_overlay_bust(cfg: JobConfig, eval_name: str, subdir: str, cases: list) -> list:
    out = []
    for case in cases:
        c = dict(case)
        name = c.get("overlay") or ""
        if name:
            op = cfg.results_dir / eval_name / subdir / name
            if op.is_file():
                c["overlay_v"] = int(op.stat().st_mtime)
        out.append(c)
    return out


def _load_overlay_cases(cfg: JobConfig, name: str, kind: str) -> list:
    data = _load_json(cfg.results_dir / name / f"{kind}_cases.json")
    if not data:
        return []
    return _attach_overlay_bust(cfg, name, f"{kind}_cases", data.get("cases", []))


def _load_error_groups(cfg: JobConfig, name: str) -> dict:
    empty: Dict[str, list] = {"class_error": [], "fp": [], "fn": []}
    data = _load_json(cfg.results_dir / name / "error_cases.json")
    if not data:
        return empty
    groups = data.get("groups")
    if groups:
        return {
            "class_error": _attach_overlay_bust(cfg, name, "error_cases", groups.get("class_error", [])),
            "fp": _attach_overlay_bust(cfg, name, "error_cases", groups.get("fp", [])),
            "fn": _attach_overlay_bust(cfg, name, "error_cases", groups.get("fn", [])),
        }
    for case in data.get("cases", []):
        if case.get("class_error", 0) > 0:
            empty["class_error"].append(case)
        if case.get("FP", 0) > 0:
            empty["fp"].append(case)
        if case.get("FN", 0) > 0:
            empty["fn"].append(case)
    return {
        "class_error": _attach_overlay_bust(cfg, name, "error_cases", empty["class_error"]),
        "fp": _attach_overlay_bust(cfg, name, "error_cases", empty["fp"]),
        "fn": _attach_overlay_bust(cfg, name, "error_cases", empty["fn"]),
    }


@lru_cache(maxsize=16)
def _saved_detection_diagnostics(path: str, mtime_ns: int, size: int, eval_iou: float) -> dict:
    """Count full saved predictions; classification errors are a subset of FP/FN."""
    records=json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(records,list) or not records:
        raise ValueError("No complete saved prediction records")
    counts={"TP":0,"FP":0,"FN":0,"class_error":0}
    image_counts={"class_error":0,"fp":0,"fn":0}
    samples={"class_error":[],"fp":[],"fn":[]}
    seen=set()
    for record in sorted(records,key=lambda r:r["image"]):
        image=record["image"]
        if image in seen:raise ValueError("Duplicate image in saved predictions")
        seen.add(image)
        boxes=record["pred_boxes"];gt=[o["bbox"] for o in record["ground_truth"]]
        tp,remaining_fp,remaining_fn,ce=split_error_assignments(boxes,gt,eval_iou)
        fp=len(remaining_fp)+len(ce);fn=len(remaining_fn)+len(ce)
        actual={"TP":len(tp),"FP":fp,"FN":fn}
        if any(record["metrics"][k]!=v for k,v in actual.items()):
            raise ValueError("Saved object counts disagree with full prediction records")
        for key,v in actual.items():counts[key]+=v
        counts["class_error"]+=len(ce)
        case={"image":image,"overlay":image,"TP":len(tp),"FP":fp,"FN":fn,"class_error":len(ce)}
        for key,has_issue in [("class_error",bool(ce)),("fp",fp>0),("fn",fn>0)]:
            if has_issue:
                image_counts[key]+=1
                if len(samples[key])<10:samples[key].append(case)
    return {"status":"complete","source":"full saved predictions; no new inference","counts":counts,
            "fp_excluding_class_errors":counts["FP"]-counts["class_error"],
            "fn_excluding_class_errors":counts["FN"]-counts["class_error"],
            "image_counts":image_counts,"sample_cases":samples,"n_images":len(seen)}


def detection_diagnostics(cfg: JobConfig,name: str,summary: Optional[dict]) -> dict:
    result={"status":"not_available","counts":{k:summary.get(k) if summary else None for k in ["TP","FP","FN"]},
            "class_error_count":None,"image_counts":None,"sample_cases":None,
            "legacy_samples_exported":(cfg.results_dir/name/"error_cases.json").is_file()}
    path=cfg.results_dir/name/"predictions_and_ground_truth.json"
    if not summary or summary.get("evaluation_profile")!="kpts_pixel_v1" or not path.is_file():return result
    try:
        stat=path.stat()
        full=_saved_detection_diagnostics(str(path),stat.st_mtime_ns,stat.st_size,summary["evaluation_contract"]["match_iou"])
        if full["n_images"]!=summary["n_images"] or any(full["counts"][k]!=summary[k] for k in ["TP","FP","FN"]):
            raise ValueError("Summary and raw predictions differ")
        return {**result,**full,"class_error_count":full["counts"]["class_error"]}
    except (OSError,ValueError,KeyError,TypeError) as error:
        return {**result,"status":"unavailable_or_inconsistent","reason":str(error)}


def eval_dataset_desc(cfg: JobConfig) -> dict:
    images_dir = cfg.test_images_dir
    labels_dir = cfg.test_labels_dir
    n_images = 0
    if images_dir.is_dir():
        n_images = len([p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS])

    inst: Counter = Counter()
    imgs_with: Counter = Counter()
    if labels_dir.is_dir():
        for lab in labels_dir.iterdir():
            if lab.suffix.lower() != ".txt":
                continue
            seen = set()
            for line in lab.read_text(encoding="utf-8", errors="replace").splitlines():
                parts = line.strip().split()
                if not parts:
                    continue
                try:
                    cid = int(float(parts[0]))
                except ValueError:
                    continue
                inst[cid] += 1
                seen.add(cid)
            for cid in seen:
                imgs_with[cid] += 1

    reg_meta: dict = {}
    if cfg.test_dataset_id:
        reg_meta = load_registry().get("test", {}).get(cfg.test_dataset_id, {}) or {}
    name_map = {int(k): str(v) for k, v in ((cfg.evaluation_contract or {}).get("class_names") or reg_meta.get("class_names") or {}).items()}
    class_rows = []
    for cid in sorted(set(inst) | set(range(cfg.nc))):
        class_rows.append(
            {
                "id": cid,
                "name": name_map.get(cid, f"class_{cid}"),
                "instances": int(inst.get(cid, 0)),
                "images": int(imgs_with.get(cid, 0)),
            }
        )
    n_eval = None
    for summary_name in EVAL_NAMES:
        sp = cfg.results_dir / summary_name / "summary.json"
        data = _load_json(sp)
        if data and data.get("n_images") is not None:
            n_eval = data.get("n_images")
            break

    return {
        "dataset_id": cfg.test_dataset_id or "(任务内测试集)",
        "dataset_name": reg_meta.get("display_name") or cfg.test_dataset_id or "未命名",
        "n_images": n_images,
        "n_eval": int(n_eval) if n_eval is not None else n_images,
        "nc": cfg.nc,
        "classes": class_rows,
        "cali_dataset_id": cfg.cali_dataset_id or "",
    }


def metrics_payload(cfg: JobConfig) -> dict[str, Any]:
    def load_summary(name: str) -> Optional[dict]:
        return _load_json(cfg.results_dir / name / "summary.json")

    roundtrip_name = "fpga_input_roundtrip_eval"
    roundtrip_summary = load_summary(roundtrip_name)
    if roundtrip_summary is None:
        roundtrip_name = "fpga_eval"
        roundtrip_summary = load_summary(roundtrip_name)

    stage_names = [("pt_eval", "PT FP32")]
    if cfg.fp32_baseline or (cfg.results_dir / "onnx_fp32_eval" / "summary.json").is_file():
        stage_names.append(("onnx_fp32_eval", "FP32 ONNX"))
    stage_names.extend([
        ("onnx_fp16_eval", "FP16 ONNX"),
        ("onnx_eval", "量化 ONNX"),
        (roundtrip_name, "软件输入回环"),
    ])
    stages=[]
    for letter, (key, title) in zip("ABCDE", stage_names):
        summary=load_summary(key)
        cases=[]
        if summary and summary.get("evaluation_profile")=="kpts_pixel_v1":
            cases=[{"image":p.name,"overlay":p.name} for p in sorted((cfg.results_dir/key/"kpts_visualizations").glob("*.png")) if p.is_file()]
        stages.append({"name":key,"label":f"{letter} · {title}","summary":summary,"cases":cases,"diagnostics":detection_diagnostics(cfg,key,summary)})
    return {
        "task_id": cfg.job_id,
        "display_name": cfg.display_name,
        "preprocess_mode": cfg.preprocess_mode,
        "onnx_device": cfg.onnx_device,
        "minmax_calibration": cfg.minmax_calibration,
        "pt": load_summary("pt_eval"),
        "onnx": load_summary("onnx_eval"),
        "fpga": roundtrip_summary,
        "fpga_eval_name": roundtrip_name,
        "pt_success": _load_overlay_cases(cfg, "pt_eval", "success"),
        "pt_errors": _load_error_groups(cfg, "pt_eval"),
        "onnx_errors": _load_error_groups(cfg, "onnx_eval"),
        "fpga_errors": _load_error_groups(cfg, roundtrip_name),
        "eval_data": eval_dataset_desc(cfg),
        "stages": stages,
        "evaluation_contract": cfg.evaluation_contract,
    }


def evaluation_data_response(cfg,eval_name,filename):
    allowed={"summary.json","evaluation_contract.json","keypoints_per_point.csv","per_image.csv","predictions_and_ground_truth.json","prediction_drift.json","run_metadata.json","SHA256SUMS"}
    if eval_name not in EVAL_NAMES or filename not in allowed:
        raise HTTPException(status_code=404,detail="unknown evaluation artifact")
    root=(cfg.results_dir/eval_name).resolve();path=(root/filename).resolve()
    if not path.is_relative_to(root) or not path.is_file():raise HTTPException(status_code=404,detail="evaluation artifact not found")
    return FileResponse(path,filename=filename,headers={"Cache-Control":"no-cache"})


def bundle_inventory_payload(cfg: JobConfig) -> dict[str, Any]:
    zp = cfg.bundle_zip_path()
    if zp.is_file():
        inv = inventory_zip(zp)
        source_label = f"zip: {zp.name}"
        has_zip = True
    else:
        inv = inventory_job_dir(
            cfg.job_root,
            onnx_name=cfg.onnx_name,
            deliverable_only=True,
            workspace_dir=cfg.workspace_dir,
            fpga_test_pack_dir=cfg.fpga_test_pack_dir,
        )
        source_label = "成果目录（zip 尚未生成）"
        has_zip = False
    for row in inv.get("by_top_level", []):
        row["size_h"] = format_bytes(row["bytes"])
    for row in inv.get("largest_files", []):
        row["size_h"] = format_bytes(row["bytes"])
    inv["total_h"] = format_bytes(inv.get("total_bytes", 0))
    inv["task_id"] = cfg.job_id
    inv["source_label"] = source_label
    inv["has_zip"] = has_zip
    return inv


def input_manifest_response(cfg: JobConfig):
    path = cfg.input_manifest_path
    if not path.is_file():
        raise HTTPException(status_code=404, detail="input_manifest 不存在")
    return PlainTextResponse(path.read_text(encoding="utf-8"), media_type="text/markdown; charset=utf-8")


def overlay_file_response(cfg: JobConfig, eval_name: str, subdir: str, filename: str) -> FileResponse:
    if eval_name not in EVAL_NAMES or subdir not in CASE_SUBDIRS:
        raise HTTPException(status_code=404, detail="unknown eval path")
    if not _SAFE_FILENAME.fullmatch(filename) or ".." in filename or "/" in filename or "\\" in filename:
        raise HTTPException(status_code=400, detail="invalid filename")
    root = (cfg.results_dir / eval_name / subdir).resolve()
    path = (root / filename).resolve()
    try:
        path.relative_to(root)
    except ValueError:
        raise HTTPException(status_code=400, detail="invalid filename")
    if not path.is_file():
        raise HTTPException(status_code=404, detail="image not found")
    media = _IMAGE_MIME.get(path.suffix.lower(), "application/octet-stream")
    return FileResponse(
        path,
        media_type=media,
        filename=path.name,
        headers={"Cache-Control": "no-cache, max-age=0, must-revalidate"},
    )
