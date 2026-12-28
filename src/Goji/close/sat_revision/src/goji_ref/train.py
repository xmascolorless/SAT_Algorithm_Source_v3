"""02 训练（v2）：A0/A1/A3 三个臂，训练预算按各臂自己的基线折算。

预算口径：基线 A0 = 300 epoch × ceil(n_train/batch) 步；切片臂用同样步数，
epoch 由切片数量反算，保证"样本数 × 优化步数"可比。
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common_train import inspect_run_state

from preflight import load_split
from tilelib import (crop_labels, find_image, imread, label_file, read_yolo_label,
                     sample_tiles, to_xyxy)


def dataset_root(root, cls):
    """返回 ultralytics 可用的数据集根（含 images/ 与 labels/）。"""
    cand = os.path.join(root, cls)
    if os.path.isdir(os.path.join(cand, "images")):
        return cand
    return root


def build_tiles(root, split, cls, out_dir, k_train, k_val, size, seed, include_empty=False,
                empty_ratio=0.25):
    rng = np.random.default_rng(seed)
    stats = {"train": 0, "val": 0, "skipped": 0}
    for part, k in (("train", k_train), ("val", k_val)):
        img_dir = os.path.join(out_dir, "images", part)
        lb_dir = os.path.join(out_dir, "labels", part)
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lb_dir, exist_ok=True)
        for stem in split[cls][part]:
            img = imread(find_image(root, cls, part, stem))
            H, W = img.shape[:2]
            boxes = to_xyxy(read_yolo_label(label_file(root, cls, part, stem)), W, H)
            n_empty = int(round(k * empty_ratio)) if include_empty else 0
            picked, _ = sample_tiles(img, boxes, k, size, rng, include_empty=include_empty,
                                     n_empty=n_empty)
            if not picked:
                stats["skipped"] += 1
                continue
            for i, (x0, y0, x1, y1, rows) in enumerate(picked):
                name = "%s_t%02d" % (stem, i)
                cv2.imwrite(os.path.join(img_dir, name + ".jpg"),
                            img[y0:y1, x0:x1], [cv2.IMWRITE_JPEG_QUALITY, 95])
                with open(os.path.join(lb_dir, name + ".txt"), "w", encoding="utf-8") as f:
                    f.write("\n".join(rows) + "\n")
                stats[part] += 1
    return stats


def write_yaml(path, ds_root):
    y = ("path: %s\ntrain: images/train\nval: images/val\nnames:\n  0: goji\n"
         % os.path.abspath(ds_root))
    with open(path, "w", encoding="utf-8") as f:
        f.write(y)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--cls", default="close", choices=["close", "wide"])
    ap.add_argument("--arm", required=True, choices=["A0", "A1", "A3"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tiles-per-image", type=int, default=8)
    ap.add_argument("--tile-size", type=int, default=768)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workdir", default="work_scalealign")
    ap.add_argument("--project", default="runs_scalealign")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--dry-run", action="store_true",
                    help="只准备数据并打印训练计划，不实际训练")
    ap.add_argument("--model", default="yolov8n.pt", help="预训练权重（换检测器时用，如 yolov8s.pt / yolov10n.pt）")
    ap.add_argument("--tag-suffix", default="", help="附加到 run 名后缀，避免与既有实验重名")
    ap.add_argument("--a0-imgsz", type=int, default=640, help="A0 整图训练的输入尺寸（高分辨率基线用）")
    ap.add_argument("--include-empty", action="store_true",
                    help="切片训练时混入空切片，检验采样偏差")
    ap.add_argument("--empty-ratio", type=float, default=0.25,
                    help="混入空切片的比例（相对有目标切片数）")
    a = ap.parse_args()

    split = load_split(a.split)
    n_train = len(split[a.cls]["train"])
    base_steps = math.ceil(n_train / a.batch) * a.epochs
    os.makedirs(a.workdir, exist_ok=True)

    if a.arm == "A1":
        ds = os.path.join(a.workdir, "%s_tiles_%d%s" % (a.cls, a.tile_size,
                                                        "_bg" if a.include_empty else ""))
        if not os.path.isdir(os.path.join(ds, "images", "train")) or \
                not os.listdir(os.path.join(ds, "images", "train")):
            # 切片样本固定用 seed 42 生成：多种子实验只让权重初始化与顺序变化，
            # 数据分布保持一致，否则稳定性比较会混入"换了切片样本"这个因素。
            stats = build_tiles(a.data, split, a.cls, ds, a.tiles_per_image,
                                max(2, a.tiles_per_image // 2), a.tile_size, 42,
                                a.include_empty, a.empty_ratio)
            print("tiles built:", stats, flush=True)
        n_samples = len(os.listdir(os.path.join(ds, "images", "train")))
        steps_per_epoch = math.ceil(n_samples / a.batch)
        epochs = max(8, int(round(base_steps / steps_per_epoch)))
        imgsz = a.tile_size
    else:
        ds = dataset_root(a.data, a.cls)
        n_samples = n_train
        epochs = a.epochs
        imgsz = a.a0_imgsz if a.arm == "A0" else a.tile_size

    yml = write_yaml(os.path.join(a.workdir, "data_%s_%s.yaml" % (a.cls, a.arm)), ds)
    run_name = "%s_%s_s%d%s" % (a.arm, a.cls, a.seed, a.tag_suffix)
    info = {"arm": a.arm, "cls": a.cls, "seed": a.seed, "imgsz": imgsz,
            "epochs": epochs, "n_train_samples": n_samples,
            "base_steps": base_steps, "yaml": yml}
    print(json.dumps(info, ensure_ascii=False), flush=True)
    if a.dry_run:
        return

    run_dir = os.path.join(a.project, run_name)
    alternate_run_dir = os.path.join(a.project, "detect", run_name)
    existing_run = next((p for p in (run_dir, alternate_run_dir) if os.path.isdir(p)), run_dir)
    best_pt = os.path.join(existing_run, "weights", "best.pt")
    last_pt = os.path.join(existing_run, "weights", "last.pt")
    run_state = inspect_run_state(Path(existing_run), epochs)
    if run_state == "complete":
        print("verified complete fixed-epoch run; training skipped:", existing_run, flush=True)
    elif run_state == "resume":
        from ultralytics import YOLO
        # Resume only the same package-owned run; the wrapper verifies its frozen signature.
        YOLO(last_pt).train(resume=True)
    else:
        from ultralytics import YOLO
        YOLO(a.model).train(data=yml, imgsz=imgsz, epochs=epochs, batch=a.batch,
                            seed=a.seed, patience=0, project=a.project,
                            name=run_name, exist_ok=True, deterministic=True,
                            workers=2, verbose=True)

    found = None
    for base in (run_dir, os.path.join(a.project, "detect", run_name)):
        if os.path.isdir(base):
            found = base
            break
    info["run_dir"] = found or run_dir
    with open(os.path.join(a.workdir, "train_summary_%s.json" % run_name), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=1)
    print(json.dumps(info, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
