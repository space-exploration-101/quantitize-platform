#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""步骤 ④：为配套的 padding1280 测试集生成无黑边相机输入。"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import shutil
import sys
from pathlib import Path

_LIB = Path(__file__).resolve().parent / "_lib"
if str(_LIB) not in sys.path:
    sys.path.insert(0, str(_LIB))
from bootstrap import bootstrap_platform_script  # noqa: E402

QUANTITIZE_DIR = bootstrap_platform_script()
from script_registry import EngineScripts, PlatformScripts, engine_script, platform_script  # noqa: E402
from env import run_script  # noqa: E402
from job_config import JobConfig  # noqa: E402
from preprocess import (  # noqa: E402
    FPGA_CAMERA_SIZE, FPGA_ROUNDTRIP_GEOMETRY, NET1280_BORDER, imread_unicode, net1280_content,
    plane_color_to_gray, plane_passthrough,
)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def _convert_image(item: tuple[Path, Path | None, Path, Path, Path, str]) -> None:
    """Process one image in a worker; outputs are disjoint and deterministic."""
    img_path, camera_path, source_path, bin_path, side_path, preprocess_mode = item
    import cv2
    import numpy as np
    from png_bin_converter import bin_to_png, png_to_bin

    cv2.setNumThreads(1)
    image = imread_unicode(img_path, flags=cv2.IMREAD_UNCHANGED)
    to_gray = plane_passthrough if preprocess_mode == "passthrough" else plane_color_to_gray
    content = net1280_content(to_gray(image), img_path)
    if camera_path is not None:
        supplied = imread_unicode(camera_path, flags=cv2.IMREAD_UNCHANGED)
        if supplied.dtype != np.uint8 or not np.array_equal(supplied, content):
            raise ValueError(f"无黑边源图必须是 1000×1000 Gray1，并与测试图中央区域一致: {camera_path}")
        content = supplied
    ok, png = cv2.imencode(".png", content)
    if not ok:
        raise ValueError(f"无法保存无黑边源图: {source_path}")
    png.tofile(source_path)
    # The converter's diagnostic output is useful for the CLI but prohibitively
    # noisy for 840 worker jobs.  The parent prints bounded progress instead.
    with contextlib.redirect_stdout(io.StringIO()):
        png_to_bin(
            str(source_path), str(bin_path), target_size=FPGA_CAMERA_SIZE,
        )
        bin_to_png(
            str(bin_path), str(side_path), width=FPGA_CAMERA_SIZE, height=FPGA_CAMERA_SIZE,
        )


def list_test_images(images_dir: Path) -> list[Path]:
    return sorted(p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def _clean_generated_files(directory: Path) -> None:
    if not directory.is_dir():
        return
    for path in directory.iterdir():
        if path.is_file():
            path.unlink()


def board_labels(labels_1280: list[dict], manifest: list[dict]) -> list[dict]:
    """Match the board JSON schema using coordinates relative to the content window."""
    by_name = {record["image_name"]: record for record in labels_1280}
    records = []
    for source in manifest:
        labels = by_name[source["image_name"]]
        boxes, keypoints = [], []
        for index, box in enumerate(labels["boxes"]):
            cx = box["x_center_1280"] - NET1280_BORDER
            cy = box["y_center_1280"] - NET1280_BORDER
            w, h = box["width_1280"], box["height_1280"]
            cls = box["class_id"]
            boxes.append({"object_index": index, "class_id": cls, "x_center_1000": cx, "y_center_1000": cy,
                          "width_1000": w, "height_1000": h, "x1_1000": cx - w / 2, "y1_1000": cy - h / 2,
                          "x2_1000": cx + w / 2, "y2_1000": cy + h / 2})
        for index, points in enumerate(labels["keypoints"]):
            keypoints.append({"object_index": index, "class_id": boxes[index]["class_id"], "points": [
                {"keypoint_index": i, "keypoint_name": p["name"], "visibility": p["vis"],
                 "x_1000": p["x_1280"] - NET1280_BORDER if p["vis"] else p["x_1280"],
                 "y_1000": p["y_1280"] - NET1280_BORDER if p["vis"] else p["y_1280"]}
                for i, p in enumerate(points)
            ]})
        records.append({"image_number": source["index"] + 1, "image_name": Path(source["bin"]).name,
                        "image_source": source["image_name"], "boxes": boxes, "kpts": keypoints})
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description="生成 FPGA 测试包")
    parser.add_argument("--job-dir", required=True, type=Path)
    args = parser.parse_args()
    cfg = JobConfig.from_job_dir(args.job_dir)
    if cfg.evaluation_contract is not None:
        from kpts_contract import verify_inputs
        verify_inputs(cfg)
    images = list_test_images(cfg.test_images_dir)
    if len(images) < cfg.min_test_images:
        print(
            f"错误: 测试图 {len(images)} 张，少于要求 {cfg.min_test_images}",
            file=sys.stderr,
        )
        return 1
    if len({p.stem for p in images}) != len(images):
        raise ValueError("测试图片的文件名（不含后缀）必须唯一")

    pack = cfg.job_root / "fpga_test_pack"
    bins_dir = pack / "bins"
    side_dir = pack / "side_view"
    source_dir = pack / "source_1000"
    scripts_dir = pack / "scripts"
    config_dir = pack / "config"
    for d in (bins_dir, side_dir, source_dir, scripts_dir, config_dir):
        d.mkdir(parents=True, exist_ok=True)
    published_config = config_dir / "job_meta.json"
    published_config.unlink(missing_ok=True)
    for d in (bins_dir, side_dir, source_dir):
        _clean_generated_files(d)

    requested_workers = max(1, int(os.environ.get("FPGA_PACK_WORKERS", "8")))
    workers = min(requested_workers, len(images), os.cpu_count() or 1)
    work = []
    camera_dir = cfg.test_images_dir.parent / "fpga_images"
    for img_path in images:
        png_name = f"{img_path.stem}.png"
        camera_path = camera_dir / png_name
        work.append((img_path, camera_path if camera_path.is_file() else None, source_dir / png_name,
                     bins_dir / f"{img_path.stem}.bin", side_dir / png_name, cfg.preprocess_mode))
    if workers == 1:
        for item in work:
            _convert_image(item)
    else:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=workers) as pool:
            for _ in pool.map(_convert_image, work, chunksize=1):
                pass

    manifest_entries = []
    from kpts_pt_eval import sha256
    for idx, (img_path, camera_path, source_path, bin_path, side_path, _) in enumerate(work):
        label_path = cfg.test_labels_dir / f"{img_path.stem}.txt"
        manifest_entries.append(
            {
                "index": idx,
                "image_name": img_path.name,
                "source_image": str(img_path.relative_to(cfg.job_root)),
                "camera_source": str(camera_path.relative_to(cfg.job_root)) if camera_path else None,
                "source_1000": str(source_path.relative_to(pack)),
                "source_1000_sha256": sha256(source_path),
                "bin": str(bin_path.relative_to(pack)),
                "bin_sha256": sha256(bin_path),
                "side_view": str(side_path.relative_to(pack)),
                "label": str(label_path.relative_to(cfg.job_root)) if label_path.is_file() else None,
            }
        )
        if cfg.evaluation_contract is not None:
            from kpts_metrics import canonical_sha256
            manifest_entries[-1].update({"evaluation_contract_sha256":canonical_sha256(cfg.evaluation_contract),
                "source_image_sha256":sha256(img_path),"side_view_sha256":sha256(side_path)})
        if (idx + 1) % 50 == 0 or idx + 1 == len(work):
            print(f"  converted {idx + 1}/{len(work)}", flush=True)

    (pack / "manifest.json").write_text(
        json.dumps(manifest_entries, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # 标签 JSON
    labels_script = platform_script(PlatformScripts.YOLO_LABELS_TO_JSON)
    r = run_script(labels_script, ["--job-dir", str(cfg.job_root), "-o", str(pack / "labels_1280.json")])
    if r.returncode != 0:
        print(r.stderr, file=sys.stderr)
        return r.returncode
    labels_1280 = json.loads((pack / "labels_1280.json").read_text(encoding="utf-8"))
    (pack / "labels.json").write_text(
        json.dumps(board_labels(labels_1280, manifest_entries), indent=2, ensure_ascii=False), encoding="utf-8",
    )

    # 拷贝离线评估脚本（唯一测试脚本）
    eval_script = Path(__file__).resolve().parent / "eval_fpga_results.py"
    shutil.copy2(eval_script, scripts_dir / "eval_fpga_results.py")

    job_meta = {
        "job_id": cfg.job_id,
        "display_name": cfg.display_name,
        "onnx_name": cfg.onnx_name,
        "nc": cfg.nc,
        "imgsz": cfg.imgsz,
        "conf": cfg.conf,
        "iou": cfg.iou,
        "fpga_input_size": FPGA_CAMERA_SIZE,
        "roundtrip_geometry": FPGA_ROUNDTRIP_GEOMETRY,
        "test_image_count": len(images),
        "preprocess_mode": cfg.preprocess_mode,
        "input_channels": cfg.input_channels,
        "input_semantics": cfg.input_semantics,
        "model_input_shape": [1, cfg.input_channels, cfg.imgsz, cfg.imgsz],
    }
    (config_dir / "fpga_ddr_layout.json").write_text(
        json.dumps(
            {
                "bytes_per_row": 4096,
                "width": FPGA_CAMERA_SIZE,
                "height": FPGA_CAMERA_SIZE,
                "bit_depth": 12,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    readme = pack / "README.md"
    readme.write_text(
        "# FPGA 测试包\n\n"
        f"- 测试图数量: {len(images)}\n"
        f"- 预处理模式: `{cfg.preprocess_mode}`\n"
        f"- 模型输入 ABI: `[1,{cfg.input_channels},{cfg.imgsz},{cfg.imgsz}]` FP16 NCHW, `{cfg.input_semantics}`\n"
        "- 板测: `source_1000/` 无边灰度 PNG → 双线性放大到 2000×2000 → `bins/` packed-U12\n"
        "- 软件回环: `side_view/` 解包灰度图 → 2×2 平均降到 1000×1000 → 四周补 140 像素黑边\n"
        "- 板测标签: `labels.json`（1000 有效画面坐标）；软件评估标签: `labels_1280.json`\n"
        "- 离线评估:\n\n"
        "```bash\n"
        "python3 scripts/eval_fpga_results.py \\\n"
        "  --gt labels_1280.json \\\n"
        "  --pred /path/to/fpga_results_1280.json\n"
        "```\n",
        encoding="utf-8",
    )
    pending_config = published_config.with_suffix(".json.partial")
    pending_config.write_text(json.dumps(job_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    pending_config.replace(published_config)
    print(f"fpga_test_pack 已生成: {pack} ({len(images)} 张, workers={workers})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
