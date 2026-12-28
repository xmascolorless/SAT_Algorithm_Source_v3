"""03 双口径评估（v2）。

v2 修正：
- GT 取 to_xyxy 的 [1:5]（v1 误取 [:4]，把类别列当成 x1，不报错但指标全废）；
- predict 补 iou=0.45、max_det=5000（默认 300 会在密集图截断）；
- NMS 向量化（v1 为 Python 双重循环，单图可慢到分钟级）；
- 支持 --tile-imgsz，可复现第一轮"768 切片按 640 送入"的 7 倍口径。
"""
import argparse
import json
import os

import numpy as np

from metrics import evaluate_image, macro, pooled
from preflight import load_split
from tilelib import (adaptive_tiles, find_image, imread, label_file, read_yolo_label,
                     to_xyxy, uniform_tiles)


def nms(boxes, iou_thr=0.45):
    if not boxes:
        return []
    arr = np.asarray(boxes, dtype=float)
    order = np.argsort(-arr[:, 4])
    x1, y1, x2, y2 = arr[order, 0], arr[order, 1], arr[order, 2], arr[order, 3]
    areas = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    idx = np.arange(arr.shape[0])
    keep = []
    while idx.size:
        i = idx[0]
        keep.append(int(order[i]))
        if idx.size == 1:
            break
        rest = idx[1:]
        inter = (np.clip(np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]), 0, None)
                 * np.clip(np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]), 0, None))
        iou = inter / np.maximum(areas[i] + areas[rest] - inter, 1e-9)
        idx = rest[iou <= iou_thr]
    return [boxes[k] for k in keep]


def _predict(model, img, imgsz, conf, max_det, iou=0.45):
    r = model.predict(img, imgsz=imgsz, conf=conf, iou=iou, max_det=max_det, verbose=False)[0]
    return [[float(b.xyxy[0][0]), float(b.xyxy[0][1]), float(b.xyxy[0][2]),
             float(b.xyxy[0][3]), float(b.conf[0])] for b in r.boxes]


def predict_direct(model, img, imgsz, conf, max_det, nms_iou=0.45):
    return nms(_predict(model, img, imgsz, conf, max_det, nms_iou), nms_iou)


def predict_tiled(model, img, tile_size, tile_imgsz, overlap, adaptive, density_thr, conf,
                  max_det, nms_iou=0.45):
    H, W = img.shape[:2]
    tiles = (adaptive_tiles(img, tile_size, overlap, density_thr) if adaptive
             else uniform_tiles(H, W, tile_size, overlap))
    acc = []
    for (x0, y0, x1, y1) in tiles:
        crop = img[y0:y1, x0:x1]
        if crop.size == 0:
            continue
        for b in _predict(model, crop, tile_imgsz, conf, max_det, nms_iou):
            b[0] += x0
            b[1] += y0
            b[2] += x0
            b[3] += y0
            acc.append(b)
    return nms(acc, nms_iou), len(tiles)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--cls", default="close", choices=["close", "wide"])
    ap.add_argument("--part", default="test")
    ap.add_argument("--mode", required=True, choices=["direct", "uniform", "adaptive"])
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--tile-size", type=int, default=768)
    ap.add_argument("--tile-imgsz", type=int, default=0, help="切片送入尺寸，默认等于 tile-size")
    ap.add_argument("--overlap", type=float, default=0.25)
    ap.add_argument("--density-thr", type=float, default=0.15)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--max-det", type=int, default=5000)
    ap.add_argument("--nms-iou", type=float, default=0.45,
                    help="跨片/整图 NMS 的 IoU 阈值（默认 0.45，可与 SAHI 的 NMM 做敏感性对照）")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--scope-px", type=float, default=45.0)
    a = ap.parse_args()

    from ultralytics import YOLO
    split = load_split(a.split)
    names = split[a.cls][a.part]
    model = YOLO(a.weights)
    tile_imgsz = a.tile_imgsz or a.tile_size

    records, slices = [], []
    for stem in names:
        img = imread(find_image(a.data, a.cls, a.part, stem))
        H, W = img.shape[:2]
        gt = [b[1:5] for b in to_xyxy(read_yolo_label(label_file(a.data, a.cls, a.part, stem)), W, H)]
        if a.mode == "direct":
            pred, n_sl = predict_direct(model, img, a.imgsz, a.conf, a.max_det, a.nms_iou), 0
        else:
            pred, n_sl = predict_tiled(model, img, a.tile_size, tile_imgsz, a.overlap,
                                       a.mode == "adaptive", a.density_thr, a.conf, a.max_det,
                                       a.nms_iou)
        slices.append(n_sl)
        out = evaluate_image(pred, gt, scope_px=a.scope_px)
        records.append({"image": stem,
                        "per_image": {"full": out["full"], "ge45": out["ge45"]},
                        "arrays": out["arrays"]})

    summary = {"mode": a.mode, "cls": a.cls, "part": a.part,
               "weights": os.path.abspath(a.weights), "imgsz": a.imgsz,
               "tile_size": a.tile_size, "tile_imgsz": tile_imgsz,
               "nms_iou": a.nms_iou,
               "n_images": len(records),
               "slices_mean": float(np.mean(slices)) if slices else 0.0}
    for cal in ("full", "ge45"):
        summary[cal] = {"pooled_ap50": pooled(records, cal),
                        "macro_ap50": macro(records, cal),
                        "n_gt": sum(r["per_image"][cal]["n_gt"] for r in records)}
    os.makedirs(a.outdir, exist_ok=True)
    tag = a.tag or ("%s_%s_%s" % (a.mode, a.cls, os.path.basename(os.path.dirname(a.weights))))
    path = os.path.join(a.outdir, tag + ".json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "records": records}, f, ensure_ascii=False)
    print(json.dumps(summary, ensure_ascii=False, indent=1), flush=True)
    print("saved", path, flush=True)


if __name__ == "__main__":
    main()
