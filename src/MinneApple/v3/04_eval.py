"""Evaluate every trained arm on the validation and test splits.

Whole-image arms resize the frame to the arm input; tile arms cut overlapping
tiles at inference, run the tile model, map boxes back and merge them with NMS.
The score threshold is fitted on validation by counting error and applied
unchanged to test. Reported quantities: pooled AP at 0.5, per-image counting
MAPE, and the object size the arm sees at its input.
"""
import argparse
import json
import math
from pathlib import Path

from PIL import Image

from common import iou, read_list, read_yolo


def nms(boxes, scores, thr=0.45):
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    keep = []
    while order:
        i = order.pop(0)
        keep.append(i)
        order = [j for j in order if iou(boxes[i], boxes[j]) <= thr]
    return keep


def predict_whole(model, paths, imgsz, conf=0.001):
    out = {}
    for chunk in [paths[i:i + 8] for i in range(0, len(paths), 8)]:
        res = model.predict([str(p) for p in chunk], imgsz=imgsz, conf=conf, iou=0.45, verbose=False)
        for p, r in zip(chunk, res):
            boxes = r.boxes.xyxy.cpu().numpy().tolist() if r.boxes is not None else []
            scores = r.boxes.conf.cpu().numpy().tolist() if r.boxes is not None else []
            out[str(p)] = list(zip(boxes, scores))
    return out


def predict_tiles(model, paths, tile, overlap, conf=0.001):
    stride = max(1, int(round(tile * (1.0 - overlap))))
    out = {}
    for p in paths:
        with Image.open(p) as im:
            W, H = im.size
            crops, offsets = [], []
            y = 0
            while True:
                y0 = min(y, max(0, H - tile))
                x = 0
                while True:
                    x0 = min(x, max(0, W - tile))
                    crops.append(im.crop((x0, y0, min(W, x0 + tile), min(H, y0 + tile))))
                    offsets.append((x0, y0))
                    if x0 + tile >= W:
                        break
                    x += stride
                if y0 + tile >= H:
                    break
                y += stride
        res = model.predict(crops, imgsz=tile, conf=conf, iou=0.45, verbose=False)
        boxes, scores = [], []
        for off, r in zip(offsets, res):
            if r.boxes is None:
                continue
            for b, s in zip(r.boxes.xyxy.cpu().numpy().tolist(), r.boxes.conf.cpu().numpy().tolist()):
                boxes.append([b[0] + off[0], b[1] + off[1], b[2] + off[0], b[3] + off[1]])
                scores.append(s)
        keep = nms(boxes, scores) if boxes else []
        out[str(p)] = [(boxes[i], scores[i]) for i in keep]
    return out


def ground_truth(paths):
    out = {}
    for p in paths:
        with Image.open(p) as im:
            W, H = im.size
        out[str(p)] = read_yolo(p, W, H)
    return out


def ap50(preds, gts):
    items = []
    for img, lst in preds.items():
        for box, score in lst:
            items.append((score, img, box))
    items.sort(key=lambda x: -x[0])
    used = {k: set() for k in gts}
    tp = []
    for score, img, box in items:
        best, arg = 0.0, -1
        for i, g in enumerate(gts[img]):
            if i in used[img]:
                continue
            v = iou(box, g)
            if v > best:
                best, arg = v, i
        if best >= 0.5:
            used[img].add(arg)
            tp.append(1)
        else:
            tp.append(0)
    npos = sum(len(v) for v in gts.values())
    if npos == 0 or not tp:
        return 0.0
    ctp = 0
    rec, prec = [], []
    for k, t in enumerate(tp, 1):
        ctp += t
        rec.append(ctp / npos)
        prec.append(ctp / k)
    grid = [i / 100.0 for i in range(101)]
    out = 0.0
    for g in grid:
        p = max([pr for pr, rc in zip(prec, rec) if rc >= g] or [0.0])
        out += p
    return out / len(grid)


def mape_at(preds, gts, thr):
    errs, rows = [], []
    for img, g in gts.items():
        if not g:
            continue
        pred = sum(1 for _, s in preds.get(img, []) if s >= thr)
        errs.append(abs(pred - len(g)) / len(g))
        rows.append({"image": img, "gt": len(g), "pred": pred})
    return (100.0 * sum(errs) / len(errs) if errs else float("nan")), rows


def box_short_edges(paths):
    """Every annotated box as (short edge in px, image width, image height)."""
    rows = []
    for p in paths:
        with Image.open(p) as im:
            W, H = im.size
        for x1, y1, x2, y2 in read_yolo(p, W, H):
            rows.append((min(x2 - x1, y2 - y1), W, H))
    return rows


def median(values):
    v = sorted(values)
    n = len(v)
    if not n:
        return 0.0
    if n % 2:
        return v[n // 2]
    return 0.5 * (v[n // 2 - 1] + v[n // 2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--work", default=None)
    ap.add_argument("--only", default=None)
    ap.add_argument("--out", default="results",
                    help="sub-directory of the work dir for the result files")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    dataset = Path(cfg["paths"]["dataset"])
    work = Path(args.work or cfg["paths"]["work"])
    val_paths = read_list(dataset / "val.txt")
    test_paths = read_list(dataset / "test.txt")
    gts_val, gts_test = ground_truth(val_paths), ground_truth(test_paths)
    boxes = box_short_edges(val_paths + test_paths)

    from ultralytics import YOLO

    outdir = work / args.out
    outdir.mkdir(parents=True, exist_ok=True)
    grid = []
    t = cfg["threshold"]["low"]
    while t <= cfg["threshold"]["high"] + 1e-9:
        grid.append(round(t, 3))
        t += cfg["threshold"]["step"]

    for arm in cfg["arms"]:
        if args.only and arm["name"] != args.only:
            continue
        if arm["mode"] == "whole":
            scaled = [s * arm["imgsz"] / float(max(W, H)) for s, W, H in boxes]
        else:
            scaled = [s * arm["imgsz"] / float(max(min(arm["imgsz"], W), min(arm["imgsz"], H)))
                      for s, W, H in boxes]
        obj_px = median(scaled)
        print("%s: median short edge at input %.1f px over %d boxes" % (arm["name"], obj_px, len(boxes)))
        for seed in arm["seeds"]:
            weights = work / "runs" / ("%s_s%d" % (arm["name"], seed)) / "weights" / "best.pt"
            if not weights.exists():
                print("missing weights: %s" % weights)
                continue
            model = YOLO(str(weights))
            if arm["mode"] == "whole":
                pv = predict_whole(model, val_paths, arm["imgsz"])
                pt = predict_whole(model, test_paths, arm["imgsz"])
            else:
                pv = predict_tiles(model, val_paths, arm["imgsz"], cfg["train"]["overlap"])
                pt = predict_tiles(model, test_paths, arm["imgsz"], cfg["train"]["overlap"])

            best_thr, best_err = None, None
            for thr in grid:
                e, _ = mape_at(pv, gts_val, thr)
                if best_err is None or e < best_err:
                    best_thr, best_err = thr, e
            mape_test, rows = mape_at(pt, gts_test, best_thr)
            result = {
                "arm": arm["name"],
                "mode": arm["mode"],
                "imgsz": arm["imgsz"],
                "seed": seed,
                "object_px_at_input": round(obj_px, 1),
                "threshold": best_thr,
                "mape_val": round(best_err, 2),
                "mape_test": round(mape_test, 2),
                "ap50_test": round(ap50(pt, gts_test), 3),
                "n_test": len(test_paths),
                "counts": rows,
            }
            (outdir / ("%s_s%d.json" % (arm["name"], seed))).write_text(json.dumps(result, indent=1), encoding="utf-8")
            print("%-10s s%-5d obj %5.1f px  thr %.2f  AP50 %.3f  MAPE %.1f%%" % (
                arm["name"], seed, obj_px, best_thr, result["ap50_test"], result["mape_test"]))


if __name__ == "__main__":
    main()
