"""Versioned pixel-keypoint evaluation. No torch/model or service side effects."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

PROFILE = "kpts_pixel_v1"
STANDARD_LABEL_SCHEMA = "yolo_pose_normalized_v1"


def canonical_sha256(value):
    def json_keys(item):
        if isinstance(item,dict):
            out={str(k):json_keys(v) for k,v in item.items()}
            if len(out)!=len(item):raise ValueError("Ambiguous JSON object keys")
            return out
        if isinstance(item,(list,tuple)):return [json_keys(v) for v in item]
        return item
    raw = json.dumps(json_keys(value), ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def normalize_names(names, nc):
    if not isinstance(names, dict):
        raise ValueError("class_names must be an explicit ID/name mapping")
    normalized = {int(k): str(v) for k, v in names.items()}
    if len(normalized) != len(names) or set(normalized) != set(range(nc)):
        raise ValueError("class_names IDs must equal 0..nc-1")
    if any(not v.strip() for v in normalized.values()) or len(set(normalized.values())) != nc:
        raise ValueError("class_names must be non-empty and unique")
    return normalized


def validate_contract(contract, nc, imgsz, conf, nms_iou, max_det):
    if not isinstance(contract, dict) or contract.get("profile") != PROFILE:
        raise ValueError("Unknown or missing keypoint evaluation profile")
    exact = {"schema_version": 1, "label_schema": STANDARD_LABEL_SCHEMA,
             "coordinate_space": "net1280_pixels", "kpt_shape": [2, 3],
             "keypoint_names": ["K1", "K2"], "association": "same_class_confidence_greedy_iou",
             "gt_eligible_visibility": [1, 2], "pred_keypoint_confidence": 0.5,
             "success_radii_px": [1, 2, 5], "match_iou": 0.5,
             "imgsz": 1280, "nc": nc, "conf": conf, "nms_iou": nms_iou,
             "max_det": max_det, "input_semantics": "gray1", "precision": "FP32"}
    for name, expected in exact.items():
        if contract.get(name) != expected:
            raise ValueError(f"KPTS v1 contract mismatch: {name}={contract.get(name)!r}, expected {expected!r}")
    if imgsz != 1280:
        raise ValueError("kpts_pixel_v1 requires existing net1280 images")
    if contract.get("keypoint_semantics_status") not in {"label_index_only_pending_geographic_definition", "verified"}:
        raise ValueError("keypoint semantics status must be explicitly recorded")
    normalize_names(contract.get("class_names"), nc)
    for key in ["model_sha256", "input_manifest_sha256"]:
        value = contract.get(key, "")
        if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError(f"Missing SHA-256 identity: {key}")
    if "label_wh_ref" in contract:
        raise ValueError("Standard normalized labels cannot apply legacy label_wh_ref")
    return contract


def parse_pose_labels(path, width, height, nc):
    """Keep bbox and both keypoints independent, preserving YOLO row order."""
    if width <= 0 or height <= 0:
        raise ValueError("Invalid image dimensions")
    result = []
    for line_no, raw in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        if not raw.strip():
            continue
        fields = raw.split()
        if len(fields) != 11:
            raise ValueError(f"{path}:{line_no}: expected 11 pose fields")
        cls = int(fields[0]); values = list(map(float, fields[1:]))
        if not 0 <= cls < nc or not all(math.isfinite(x) for x in values):
            raise ValueError(f"{path}:{line_no}: invalid class or nonfinite GT")
        cx, cy, w, h = values[:4]
        if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < w <= 1 and 0 < h <= 1):
            raise ValueError(f"{path}:{line_no}: invalid normalized bbox")
        edges = [cx-w/2, cy-h/2, cx+w/2, cy+h/2]
        if min(edges) < -1e-6 or max(edges) > 1+1e-6:
            raise ValueError(f"{path}:{line_no}: GT box outside image")
        keypoints = []
        for k in (4, 7):
            x, y, v = values[k:k+3]
            if v not in (0, 1, 2) or not (0 <= x <= 1 and 0 <= y <= 1):
                raise ValueError(f"{path}:{line_no}: invalid keypoint visibility/coordinates")
            keypoints.append([x*width, y*height, int(v)])
        result.append({"class_id": cls,
                       "bbox": [edges[0]*width, edges[1]*height, edges[2]*width, edges[3]*height, cls],
                       "keypoints": keypoints})
    return result


def legacy_boxes(objects):
    """Historical square-image rule, for explicit compatibility diagnostics only."""
    result = []
    for obj in objects:
        box = list(obj["bbox"])
        x, y, v = obj["keypoints"][0]
        if v:
            w, h = box[2]-box[0], box[3]-box[1]
            box = [x-w/2, y-h/2, x+w/2, y+h/2, obj["class_id"]]
        result.append(box)
    return result


def _number(value):
    return float(value) if value is not None and math.isfinite(float(value)) else None


def point_records(objects, pred_keypoints, pairs, *, image, width, height, difficulty="unknown"):
    """One record per GT slot. Invalid/missing predictions never receive zero error."""
    assignments = {int(gi): int(pi) for pi, gi, iou in pairs}
    if len(assignments) != len(pairs) or len({int(p) for p, g, i in pairs}) != len(pairs):
        raise ValueError("Associations must be one-to-one")
    records = []
    for gi, obj in enumerate(objects):
        box = obj["bbox"]
        fraction = (box[2]-box[0])*(box[3]-box[1])/(width*height)
        size_bin = "small_lt_1pct" if fraction < 0.01 else ("medium_1to10pct" if fraction < 0.1 else "large_ge_10pct")
        pi = assignments.get(gi)
        for ki, (gx, gy, visibility) in enumerate(obj["keypoints"]):
            rec = {"image": image, "gt_index": gi, "class_id": obj["class_id"],
                   "keypoint_index": ki, "keypoint": f"K{ki+1}", "visibility": visibility,
                   "eligible": visibility in (1, 2), "pred_index": pi,
                   "gt_x": gx, "gt_y": gy, "pred_x": None, "pred_y": None, "pred_confidence": None,
                   "l1_px": None, "l2_px": None, "difficulty": difficulty,
                   "gt_bbox_area_fraction": fraction, "size_bin": size_bin}
            if not rec["eligible"]:
                rec["status"] = "gt_not_evaluable"
            elif pi is None:
                rec["status"] = "unmatched_target"
            else:
                if pi >= len(pred_keypoints) or len(pred_keypoints[pi]) != 2 or len(pred_keypoints[pi][ki]) != 3:
                    raise ValueError("Missing or malformed model keypoint output")
                px, py, score = pred_keypoints[pi][ki]
                rec.update(pred_x=_number(px), pred_y=_number(py), pred_confidence=_number(score))
                if any(rec[k] is None for k in ("pred_x", "pred_y", "pred_confidence")):
                    rec["status"] = "nonfinite_prediction"
                elif score < 0.5:
                    rec["status"] = "low_confidence"
                else:
                    dx, dy = px-gx, py-gy
                    rec.update(status="valid", l1_px=abs(dx)+abs(dy), l2_px=math.hypot(dx, dy))
            records.append(rec)
    return records


def _percentile(values, probability):
    values = sorted(values)
    position = (len(values)-1)*probability
    lo, hi = math.floor(position), math.ceil(position)
    return values[lo] + (values[hi]-values[lo])*(position-lo)


def error_stats(values):
    if not values:
        return {"count": 0, "mean_px": None, "median_px": None, "p95_px": None, "max_px": None}
    return {"count": len(values), "mean_px": math.fsum(values)/len(values),
            "median_px": _percentile(values, 0.5), "p95_px": _percentile(values, 0.95), "max_px": max(values)}


def summarize_points(records):
    eligible = [r for r in records if r["eligible"]]
    valid = [r for r in eligible if r["status"] == "valid"]
    denominator = len(eligible)
    radii = {}
    for radius in (1, 2, 5):
        count = sum(r["l2_px"] <= radius for r in valid)
        radii[f"{radius}px"] = {"success_count": count, "gt_eligible_count": denominator,
                                 "rate": count/denominator if denominator else None}
    return {"gt_slots": len(records), "gt_eligible_count": denominator,
            "gt_not_evaluable_count": len(records)-denominator,
            "valid_prediction_count": len(valid),
            "coverage": len(valid)/denominator if denominator else None,
            "status_counts": dict(sorted(Counter(r["status"] for r in records).items())),
            "l1": error_stats([r["l1_px"] for r in valid]),
            "l2": error_stats([r["l2_px"] for r in valid]), "success_within": radii}


def aggregate_keypoints(records, class_names):
    def grouped(key):
        groups = defaultdict(list)
        for r in records:
            groups[str(r[key])].append(r)
        return {k: summarize_points(v) for k, v in sorted(groups.items())}
    per_class = {}
    for cls, name in sorted(class_names.items()):
        subset = [r for r in records if r["class_id"] == cls]
        per_class[str(cls)] = {"name": name, "overall": summarize_points(subset),
                               "per_keypoint": {k: summarize_points([r for r in subset if r["keypoint"] == k]) for k in ("K1", "K2")}}
    return {"profile": PROFILE, "coordinate_space": "net1280_pixels", "overall": summarize_points(records),
            "per_keypoint": {k: summarize_points([r for r in records if r["keypoint"] == k]) for k in ("K1", "K2")},
            "per_class": per_class, "by_visibility": grouped("visibility"),
            "by_difficulty": grouped("difficulty"), "by_bbox_size": grouped("size_bin"),
            "definitions": {"error_sample": "matched target, GT visibility>0, prediction score>=0.5 and finite coordinates",
                            "coverage_denominator": "all GT keypoints with visibility in [1,2], including unmatched targets",
                            "success_denominator": "same fixed eligible-GT denominator; unmatched/invalid predictions fail",
                            "empty_sample": "null statistics/rates with count=0; never zero-error pass",
                            "size_bins": "GT bbox area/image area: <1%, [1%,10%), >=10%"}}
