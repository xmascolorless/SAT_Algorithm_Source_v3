"""CitDet 外部验证管线（单文件，自带审计/转换/训练/评估/判定）。

目的：在外部农业数据集上检验"训练-推理尺度一致才有效"这条规律。

子命令：
  audit    扫描原始目录，报告分辨率与目标尺寸分布，并给出是否适用的判定
  prepare  COCO -> YOLO 转换 + 按组划分（防视频帧泄漏），产出 yolo_dataset/ 与 split.json
  train    A0（整图 640）/ A1（768 切片）
  eval     direct / tile 两种推理
  verify   按预注册判据逐条判定
  all      audit -> prepare -> train A0/A1 -> 四次评估 -> verify -> 打包

设计约束：
- 内部一律用 xyxy 表示框，杜绝"类别列混进坐标"这一类错误；
- 划分按组进行：同一前缀（或连续 N 帧）整体落入同一 split，避免近重复泄漏；
- 所有路径以 --work 为根，脚本可放在任意位置。
"""
import argparse
import glob
import json
import math
import os
import random
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

from common_train import inspect_run_state

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


# ---------------------------------------------------------------- 基础工具
def imread(path):
    import cv2
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError("cannot read image: %s" % path)
    return img


def iou_matrix(pred, gt):
    if len(pred) == 0 or len(gt) == 0:
        return np.zeros((len(pred), len(gt)))
    p = np.asarray(pred, dtype=float)[:, :4]
    g = np.asarray(gt, dtype=float)[:, :4]
    ix1 = np.maximum(p[:, None, 0], g[None, :, 0])
    iy1 = np.maximum(p[:, None, 1], g[None, :, 1])
    ix2 = np.minimum(p[:, None, 2], g[None, :, 2])
    iy2 = np.minimum(p[:, None, 3], g[None, :, 3])
    inter = (np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None))
    ap = np.clip(p[:, 2] - p[:, 0], 0, None) * np.clip(p[:, 3] - p[:, 1], 0, None)
    ag = np.clip(g[:, 2] - g[:, 0], 0, None) * np.clip(g[:, 3] - g[:, 1], 0, None)
    return np.where(ap[:, None] + ag[None, :] - inter > 0,
                    inter / np.maximum(ap[:, None] + ag[None, :] - inter, 1e-9), 0.0)


def greedy_match(pred, gt, thr):
    if len(pred) == 0 or len(gt) == 0:
        return []
    order = np.argsort([-p[4] for p in pred])
    M = iou_matrix(pred, gt)
    taken = np.zeros(len(gt), dtype=bool)
    assigned = np.full(len(pred), -1, dtype=int)
    for pi in order:
        row = M[pi].copy()
        row[taken] = -1.0
        j = int(row.argmax())
        if row[j] >= thr:
            taken[j] = True
            assigned[pi] = j
    return assigned.tolist()


def ap_all_points(tp, n_gt):
    if n_gt == 0 or len(tp) == 0:
        return 0.0
    tp = np.asarray(tp, dtype=bool)
    ctp, cfp = np.cumsum(tp), np.cumsum(~tp)
    rec = ctp / float(n_gt)
    prec = ctp / np.maximum(ctp + cfp, 1e-9)
    for i in range(len(prec) - 2, -1, -1):
        prec[i] = max(prec[i], prec[i + 1])
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def nms(boxes, thr=0.45):
    if not boxes:
        return []
    arr = np.asarray(boxes, dtype=float)
    order = np.argsort(-arr[:, 4])
    arr = arr[order]
    x1, y1, x2, y2 = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
    areas = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    idx = np.arange(len(arr))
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
        idx = rest[iou <= thr]
    return [boxes[k] for k in keep]


def uniform_tiles(H, W, size, overlap=0.25):
    stride = max(1, int(round(size * (1.0 - overlap))))
    xs, ys = [], []
    x = 0
    while True:
        xs.append(min(x, max(0, W - size)))
        if x + size >= W:
            break
        x += stride
    y = 0
    while True:
        ys.append(min(y, max(0, H - size)))
        if y + size >= H:
            break
        y += stride
    return [(x, y, min(x + size, W), min(y + size, H)) for y in ys for x in xs]


def clip_boxes(boxes, x0, y0, x1, y1, min_edge=2.0):
    out = []
    for (a, b, c, d) in boxes:
        cx, cy = (a + c) / 2.0, (b + d) / 2.0
        if not (x0 <= cx < x1 and y0 <= cy < y1):
            continue
        a2, b2 = max(a, x0), max(b, y0)
        c2, d2 = min(c, x1), min(d, y1)
        if c2 - a2 < min_edge or d2 - b2 < min_edge:
            continue
        out.append((a2 - x0, b2 - y0, c2 - x0, d2 - y0))
    return out


# ---------------------------------------------------------------- COCO 读取
def find_coco(raw):
    js = [p for p in glob.glob(os.path.join(raw, "**", "*.json"), recursive=True)
          if "annotation" in os.path.basename(p).lower() or "coco" in os.path.basename(p).lower()]
    if not js:
        js = glob.glob(os.path.join(raw, "**", "*.json"), recursive=True)
    if not js:
        raise FileNotFoundError("no annotation json under %s" % raw)
    best, best_n = None, -1
    for p in js:
        try:
            d = json.load(open(p, encoding="utf-8"))
        except Exception:
            continue
        if isinstance(d, dict) and "images" in d and "annotations" in d:
            n = len(d["annotations"])
            if n > best_n:
                best, best_n = p, n
    if best is None:
        raise ValueError("no COCO-style json (needs images + annotations) under %s" % raw)
    return best


def load_coco(raw):
    ann_path = find_coco(raw)
    d = json.load(open(ann_path, encoding="utf-8"))
    base = os.path.dirname(ann_path)
    imgs = {}
    for im in d["images"]:
        p = os.path.join(base, im["file_name"])
        if not os.path.exists(p):
            for cand in glob.glob(os.path.join(raw, "**", os.path.basename(im["file_name"])),
                                  recursive=True):
                p = cand
                break
        imgs[im["id"]] = {"path": p, "w": im.get("width"), "h": im.get("height"),
                          "name": os.path.splitext(os.path.basename(im["file_name"]))[0]}
    boxes = {k: [] for k in imgs}
    dropped = 0
    for a in d["annotations"]:
        if a.get("image_id") not in imgs:
            continue
        x, y, w, h = a["bbox"]
        if w <= 1 or h <= 1 or a.get("iscrowd") == 1:
            dropped += 1
            continue
        boxes[a["image_id"]].append((x, y, x + w, y + h))
    items = []
    for k, im in imgs.items():
        if not os.path.exists(im["path"]) or not boxes[k]:
            continue
        items.append({"id": k, "path": im["path"], "name": im["name"], "boxes": boxes[k]})
    return items, {"annotations": ann_path, "n_images": len(items), "dropped": dropped}


def split_by_block(names, block, seed):
    """按文件名排序后每 block 张归为一组，整组进同一 split。"""
    srt = sorted(names)
    groups = {}
    for i, n in enumerate(srt):
        groups.setdefault("blk_%04d" % (i // block), []).append(n)
    return _assign_groups(groups, seed)


def tree_key(name):
    """从文件名解析"树"标识，避免同一棵树跨 split。

    CitDet 命名形如：
      FTP-6-60-41_Fruit-Yield-Front-Picture_1_2021-11-09-01-30-03
      Bingo_Plot36_Plant2_TreeFront
    同一棵树的正面/背面、不同日期的重复拍摄都归为同一组。
    """
    parts = name.split("_")
    if parts[0].upper().startswith("FTP"):
        return parts[0]
    if parts[0].lower() == "bingo" and len(parts) >= 3:
        return "_".join(parts[:3])
    # 认不出树号时按"每张图自成一组"处理：保证不产生跨 split 泄漏，
    # 代价是同树图片可能被分到两边（宁可保守，不能反过来）。
    return name


def split_by_tree(names, seed):
    groups = {}
    for n in names:
        groups.setdefault(tree_key(n), []).append(n)
    return _assign_groups(groups, seed)


def _assign_groups(groups, seed):
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    n = len(keys)
    n_tr = int(round(0.70 * n))
    n_va = int(round(0.18 * n))
    out = {"train": [], "val": [], "test": []}
    for j, k in enumerate(keys):
        part = "train" if j < n_tr else ("val" if j < n_tr + n_va else "test")
        out[part].extend(groups[k])
    return out


# ---------------------------------------------------------------- audit
def cmd_audit(a):
    items, meta = load_coco(a.raw)
    edges, nbox, widths = [], [], []
    for it in items:
        img = imread(it["path"])
        H, W = img.shape[:2]
        widths.append(max(H, W))
        for (x1, y1, x2, y2) in it["boxes"]:
            edges.append(min(x2 - x1, y2 - y1))
        nbox.append(len(it["boxes"]))
    edges = np.asarray(edges, float)
    rep = {
        "annotation": meta["annotations"], "n_images": len(items),
        "n_boxes": int(edges.size), "dropped_ann": meta["dropped"],
        "native_median_edge": round(float(np.median(edges)), 2),
        "native_p10_edge": round(float(np.percentile(edges, 10)), 2),
        "long_side_median": int(np.median(widths)),
        "boxes_per_image_median": float(np.median(nbox)),
        "boxes_per_image_p90": float(np.percentile(nbox, 90)),
        "median_edge_at_640": round(float(np.median(edges)) * 640.0 / float(np.median(widths)), 2),
    }
    ok_res = rep["long_side_median"] >= a.min_side
    ok_edge = rep["native_median_edge"] >= a.min_edge
    rep["criterion"] = {"long_side_median>=%d" % a.min_side: ok_res,
                        "native_median_edge>=%.0f" % a.min_edge: ok_edge}
    rep["status"] = "PASS" if (ok_res and ok_edge) else "FAIL"
    json.dump(rep, open(os.path.join(a.work, "audit.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    if rep["status"] != "PASS":
        print("\n该数据集的分辨率或目标尺度不满足外部验证条件："
              "640 缩图后目标会太小——这恰恰说明它考验的是别的东西，不适合用来检验本规律。")
    return 0 if rep["status"] == "PASS" else 1


# ---------------------------------------------------------------- prepare
def link_or_copy(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst):
        return "exists"
    try:
        os.link(src, dst)
        return "link"
    except Exception:
        import shutil
        shutil.copy2(src, dst)
        return "copy"


def resolve_img(work, part, name):
    for ext in IMG_EXTS:
        p = os.path.join(work, "dataset", "images", part, name + ext)
        if os.path.exists(p):
            return p
    raise FileNotFoundError("image not found for %s/%s" % (part, name))


def cmd_prepare(a):
    items, _ = load_coco(a.raw)
    by_name = {it["name"]: it for it in items}
    if a.group == "tree":
        split = split_by_tree(list(by_name), a.seed)
    else:
        split = split_by_block(list(by_name), a.block, a.seed)
    ds = os.path.join(a.work, "dataset")
    counts = {}
    for part, names in split.items():
        counts[part] = len(names)
        os.makedirs(os.path.join(ds, "images", part), exist_ok=True)
        os.makedirs(os.path.join(ds, "labels", part), exist_ok=True)
        for nm in names:
            it = by_name[nm]
            img = imread(it["path"])
            H, W = img.shape[:2]
            ext = os.path.splitext(it["path"])[1].lower()
            if ext not in IMG_EXTS:
                ext = ".jpg"
            dst = os.path.join(ds, "images", part, nm + ext)
            link_or_copy(it["path"], dst)
            rows = []
            for (x1, y1, x2, y2) in it["boxes"]:
                cx, cy = (x1 + x2) / 2.0 / W, (y1 + y2) / 2.0 / H
                bw, bh = (x2 - x1) / W, (y2 - y1) / H
                if 0 < bw <= 1 and 0 < bh <= 1:
                    rows.append("0 %.6f %.6f %.6f %.6f" % (cx, cy, bw, bh))
            with open(os.path.join(ds, "labels", part, nm + ".txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(rows) + ("\n" if rows else ""))
    yaml = os.path.join(ds, "data.yaml")
    with open(yaml, "w", encoding="utf-8") as f:
        f.write("path: %s\ntrain: images/train\nval: images/val\nnames:\n  0: fruit\n"
                % os.path.abspath(ds))
    overlap = len({tree_key(x) for x in split["test"]} & {tree_key(x) for x in split["train"]})
    json.dump({"split": split, "counts": counts, "seed": a.seed, "block": a.block,
               "group": a.group, "tree_overlap_train_test": overlap},
              open(os.path.join(a.work, "split.json"), "w"), ensure_ascii=False)
    print("split:", counts, "group=%s seed=%d" % (a.group, a.seed))
    print("train∩test 同树数：%d %s" % (overlap, "(OK)" if overlap == 0 else "(存在泄漏风险)"))
    if overlap:
        print("警告：仍有同树跨 split，请改用 --group tree 或检查文件名规则。")
    return 0


def cmd_leakcheck(a):
    d = json.load(open(os.path.join(a.work, "split.json"), encoding="utf-8"))["split"]
    tr = {tree_key(x) for x in d["train"]}
    va = {tree_key(x) for x in d["val"]}
    te = {tree_key(x) for x in d["test"]}
    n_te = len(d["test"])
    leak_img = sum(1 for x in d["test"] if tree_key(x) in tr)
    rep = {"trees": {"train": len(tr), "val": len(va), "test": len(te)},
           "tree_overlap_train_test": len(tr & te),
           "test_images_sharing_tree_with_train": leak_img,
           "test_images": n_te,
           "ratio": round(leak_img / max(1, n_te), 4)}
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    json.dump(rep, open(os.path.join(a.work, "leakcheck.json"), "w"), ensure_ascii=False, indent=1)
    return 0 if leak_img == 0 else 1


# ---------------------------------------------------------------- tiles
def build_tiles(work, k_train, k_val, size, seed):
    import cv2
    split = json.load(open(os.path.join(work, "split.json"), encoding="utf-8"))["split"]
    rng = np.random.default_rng(seed)
    out_dir = os.path.join(work, "tiles_%d" % size)
    stats = {}
    for part, k in (("train", k_train), ("val", k_val)):
        os.makedirs(os.path.join(out_dir, "images", part), exist_ok=True)
        os.makedirs(os.path.join(out_dir, "labels", part), exist_ok=True)
        stats[part] = 0
        for nm in split[part]:
            p = resolve_img(work, part, nm)
            img = imread(p)
            H, W = img.shape[:2]
            lab = os.path.join(work, "dataset", "labels", part, nm + ".txt")
            boxes = []
            for line in open(lab, encoding="utf-8"):
                v = line.split()
                if len(v) < 5:
                    continue
                cx, cy, bw, bh = map(float, v[1:5])
                boxes.append(((cx - bw / 2) * W, (cy - bh / 2) * H,
                              (cx + bw / 2) * W, (cy + bh / 2) * H))
            grid = uniform_tiles(H, W, size, 0.25)
            order = rng.permutation(len(grid))
            taken = 0
            for gi in order:
                if taken >= k:
                    break
                x0, y0, x1, y1 = grid[gi]
                cl = clip_boxes(boxes, x0, y0, x1, y1)
                if not cl:
                    continue
                name = "%s_t%02d" % (nm, taken)
                cv2.imwrite(os.path.join(out_dir, "images", part, name + ".jpg"),
                            img[y0:y1, x0:x1], [cv2.IMWRITE_JPEG_QUALITY, 95])
                tw, th = x1 - x0, y1 - y0
                rows = ["0 %.6f %.6f %.6f %.6f" % ((a + c) / 2 / tw, (b + d) / 2 / th,
                                                   (c - a) / tw, (d - b) / th)
                        for (a, b, c, d) in cl]
                with open(os.path.join(out_dir, "labels", part, name + ".txt"), "w",
                          encoding="utf-8") as f:
                    f.write("\n".join(rows) + "\n")
                stats[part] += 1
                taken += 1
    yaml = os.path.join(out_dir, "data.yaml")
    with open(yaml, "w", encoding="utf-8") as f:
        f.write("path: %s\ntrain: images/train\nval: images/val\nnames:\n  0: fruit\n"
                % os.path.abspath(out_dir))
    return out_dir, yaml, stats


# ---------------------------------------------------------------- 训练
def cmd_train(a):
    split = json.load(open(os.path.join(a.work, "split.json"), encoding="utf-8"))["split"]
    n_tr = len(split["train"])
    base_steps = math.ceil(n_tr / a.batch) * a.epochs
    if a.arm == "A1":
        if not os.path.isdir(os.path.join(a.work, "tiles_%d" % a.tile, "images", "train")) or \
                not os.listdir(os.path.join(a.work, "tiles_%d" % a.tile, "images", "train")):
            _, yaml, stats = build_tiles(a.work, a.tiles_per_image, max(1, a.tiles_per_image // 2),
                                         a.tile, a.seed)
            print("tiles built:", stats)
        else:
            yaml = os.path.join(a.work, "tiles_%d" % a.tile, "data.yaml")
        n_samples = len(os.listdir(os.path.join(a.work, "tiles_%d" % a.tile, "images", "train")))
        epochs = max(5, int(round(base_steps / math.ceil(n_samples / a.batch))))
        imgsz = a.imgsz or a.tile
    else:
        yaml = os.path.join(a.work, "dataset", "data.yaml")
        n_samples = n_tr
        epochs = a.epochs
        imgsz = a.imgsz or 640
    info = {"arm": a.arm, "imgsz": imgsz, "epochs": epochs, "n_samples": n_samples,
            "base_steps": base_steps, "yaml": yaml, "seed": a.seed}
    print("plan:", json.dumps(info, ensure_ascii=False))
    if a.dry_run:
        return 0
    from ultralytics import YOLO
    name = "%s_s%d%s" % (a.arm, a.seed, a.suffix)
    run_dir = os.path.join(a.work, "runs", name)
    alt_run_dir = os.path.join(a.work, "runs", "detect", name)
    existing_run = next((p for p in (run_dir, alt_run_dir) if os.path.isdir(p)), run_dir)
    best_pt = os.path.join(existing_run, "weights", "best.pt")
    last_pt = os.path.join(existing_run, "weights", "last.pt")
    run_state = inspect_run_state(Path(existing_run), epochs)
    if run_state == "complete":
        print("verified complete fixed-epoch run; training skipped:", existing_run, flush=True)
    elif run_state == "resume":
        # Resume only the same package-owned run; Ultralytics restores saved args/epoch.
        YOLO(last_pt).train(resume=True)
    else:
        YOLO(a.model).train(data=yaml, imgsz=imgsz, epochs=epochs, batch=a.batch, seed=a.seed,
                            patience=0, project=os.path.join(a.work, "runs"), name=name,
                            exist_ok=True, deterministic=True, workers=2, verbose=True)
    info["run_dir"] = os.path.join(a.work, "runs", name)
    json.dump(info, open(os.path.join(a.work, "train_summary_%s.json" % name), "w"),
              ensure_ascii=False, indent=1)
    return 0


def weights_of(work, arm, seed):
    for p in (os.path.join(work, "runs", "%s_s%d" % (arm, seed), "weights", "best.pt"),
              os.path.join(work, "runs", "detect", "%s_s%d" % (arm, seed), "weights", "best.pt")):
        if os.path.exists(p):
            return p
    return None


# ---------------------------------------------------------------- 评估
def predict_direct(model, img, imgsz, conf, max_det):
    r = model.predict(img, imgsz=imgsz, conf=conf, iou=0.45, max_det=max_det, verbose=False)[0]
    return nms([[float(b.xyxy[0][0]), float(b.xyxy[0][1]), float(b.xyxy[0][2]),
                 float(b.xyxy[0][3]), float(b.conf[0])] for b in r.boxes], 0.45)


def predict_tile(model, img, size, imgsz, conf, max_det):
    H, W = img.shape[:2]
    acc = []
    tiles = uniform_tiles(H, W, size, 0.25)
    for (x0, y0, x1, y1) in tiles:
        crop = img[y0:y1, x0:x1]
        if crop.size == 0:
            continue
        for b in model.predict(crop, imgsz=imgsz, conf=conf, iou=0.45, max_det=max_det,
                               verbose=False)[0].boxes:
            acc.append([float(b.xyxy[0][0]) + x0, float(b.xyxy[0][1]) + y0,
                        float(b.xyxy[0][2]) + x0, float(b.xyxy[0][3]) + y0, float(b.conf[0])])
    return nms(acc, 0.45), len(tiles)


def eval_image(pred, gt):
    out = {}
    for iou in (0.5, 0.75):
        assign = greedy_match(pred, gt, iou)
        flags = np.array([x >= 0 for x in assign], dtype=bool) if assign else np.zeros(0, bool)
        order = np.argsort([-p[4] for p in pred]) if pred else []
        out["ap%.2f" % iou] = ap_all_points(flags[order], len(gt)) if len(flags) else 0.0
        if iou == 0.5:
            out["scores"] = [pred[i][4] for i in order] if pred else []
            out["tp"] = flags[order].tolist() if len(flags) else []
    out["n_gt"] = len(gt)
    out["n_pred"] = len(pred)
    return out


def cmd_eval(a):
    from ultralytics import YOLO
    split = json.load(open(os.path.join(a.work, "split.json"), encoding="utf-8"))["split"]
    names = split[a.part]
    model = YOLO(a.weights)
    recs, slices = [], []
    for nm in names:
        p = resolve_img(a.work, a.part, nm)
        img = imread(p)
        H, W = img.shape[:2]
        gt = []
        for line in open(os.path.join(a.work, "dataset", "labels", a.part, nm + ".txt"), encoding="utf-8"):
            v = line.split()
            if len(v) < 5:
                continue
            cx, cy, bw, bh = map(float, v[1:5])
            gt.append(((cx - bw / 2) * W, (cy - bh / 2) * H,
                       (cx + bw / 2) * W, (cy + bh / 2) * H))
        if a.mode == "direct":
            pred, ns = predict_direct(model, img, a.imgsz, a.conf, a.max_det), 0
        else:
            pred, ns = predict_tile(model, img, a.tile, a.tile, a.conf, a.max_det)
        slices.append(ns)
        recs.append({"image": nm, **eval_image(pred, gt)})
    n_gt = sum(r["n_gt"] for r in recs)
    scores, tps = [], []
    for r in recs:
        scores += r["scores"]
        tps += r["tp"]
    order = np.argsort(-np.asarray(scores)) if scores else []
    summary = {"mode": a.mode, "part": a.part, "n_images": len(recs), "n_gt": n_gt,
               "ap50_pooled": ap_all_points(np.asarray(tps, bool)[order], n_gt) if scores else 0.0,
               "ap50_macro": float(np.mean([r["ap0.50"] for r in recs])) if recs else 0.0,
               "ap75_macro": float(np.mean([r["ap0.75"] for r in recs])) if recs else 0.0,
               "slices_mean": float(np.mean(slices)) if slices else 0.0,
               "weights": a.weights, "imgsz": a.imgsz, "tile": a.tile}
    os.makedirs(os.path.join(a.work, "results"), exist_ok=True)
    json.dump({"summary": summary, "records": recs},
              open(os.path.join(a.work, "results", a.tag + ".json"), "w"), ensure_ascii=False)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


# ---------------------------------------------------------------- 判定
def _res(work, tag):
    p = os.path.join(work, "results", tag + ".json")
    return json.load(open(p, encoding="utf-8"))["summary"] if os.path.exists(p) else None


def cmd_verify(a):
    audit = json.load(open(os.path.join(a.work, "audit.json"), encoding="utf-8")) \
        if os.path.exists(os.path.join(a.work, "audit.json")) else None
    a0 = _res(a.work, "EXT_A0_direct")
    a1 = _res(a.work, "EXT_A1_tile")
    a0t = _res(a.work, "EXT_A0_tile")
    a1d = _res(a.work, "EXT_A1_direct")
    rows, ok_all = [], True

    def add(name, detail, ok):
        nonlocal ok_all
        ok_all &= bool(ok)
        rows.append((name, detail, "PASS" if ok else "FAIL"))

    if audit:
        add("E1 数据集适配", "长边中位 %s px，原生中位框 %.2f px，缩到 640 后约 %.2f px"
            % (audit.get("long_side_median"), audit.get("native_median_edge"),
               audit.get("median_edge_at_640")), audit.get("status") == "PASS")
    if a0:
        add("E2 基线训练可用", "A0 全图 640：AP@0.5=%.4f" % a0["ap50_pooled"],
            a0["ap50_pooled"] >= 0.40)
    if a0 and a1:
        d = a1["ap50_pooled"] - a0["ap50_pooled"]
        add("E3 切片对齐优于全图", "A1 %.4f − A0 %.4f = %+.4f" % (a1["ap50_pooled"], a0["ap50_pooled"], d),
            d >= 0.10)
    if a0t and a1:
        d = a1["ap50_pooled"] - a0t["ap50_pooled"]
        add("E4 训练对齐不可省", "A1 %.4f − （A0 权重+切片推理）%.4f = %+.4f"
            % (a1["ap50_pooled"], a0t["ap50_pooled"], d), d >= 0.10)
    if a1d and a1:
        d = a1["ap50_pooled"] - a1d["ap50_pooled"]
        add("E5 推理对齐不可省", "A1 %.4f − （A1 权重+整图推理）%.4f = %+.4f"
            % (a1["ap50_pooled"], a1d["ap50_pooled"], d), d >= 0.10)

    print("\n[判定] 外部验证预注册条目：")
    for n, d, s in rows:
        print("  %-22s %-56s %s" % (n, d, s))
    n_pass = sum(1 for _, _, s in rows if s == "PASS")
    print("[判定] %d/%d 成立 —— %s" % (n_pass, len(rows),
                                     "外部验证通过" if ok_all else "未通过，需按失败分支处理"))
    json.dump({"rows": [{"name": n, "detail": d, "status": s} for n, d, s in rows],
               "n_pass": n_pass, "n_total": len(rows), "passed": ok_all},
              open(os.path.join(a.work, "verify.json"), "w"), ensure_ascii=False, indent=1)
    return 0 if ok_all else 1


# ---------------------------------------------------------------- all
def sh(cmd, log):
    print("[run] %s" % os.path.basename(log))
    with open(log, "w", encoding="utf-8", errors="replace") as f:
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        print("[FAIL] %s" % log)
        print("\n".join(open(log, encoding="utf-8", errors="replace").read()
                        .strip().splitlines()[-12:]))
    return p.returncode == 0


def cmd_all(a):
    me = os.path.abspath(__file__)
    py = sys.executable
    os.makedirs(os.path.join(a.work, "logs"), exist_ok=True)
    J = lambda *x: os.path.join(a.work, "logs", *x)

    # 第一步：数据侧（审计 + 划分），先于任何训练
    data_steps = []
    if not os.path.exists(os.path.join(a.work, "audit.json")):
        data_steps.append(("audit", [py, me, "audit", "--raw", a.raw, "--work", a.work]))
    if not os.path.exists(os.path.join(a.work, "split.json")):
        data_steps.append(("prepare", [py, me, "prepare", "--raw", a.raw, "--work", a.work,
                                       "--block", str(a.block), "--seed", str(a.seed),
                                       "--group", a.group]))
    for name, cmd in data_steps:
        if not sh(cmd, J(name + ".log")):
            return 1

    # 复用旧工作目录时 split.json 已存在、prepare 会被跳过；
    # 这里在训练前强制复核同树重叠，避免"重跑"其实沿用了带泄漏的旧划分。
    sp_path = os.path.join(a.work, "split.json")
    sp = json.load(open(sp_path, encoding="utf-8"))
    tr = {tree_key(x) for x in sp["split"]["train"]}
    leak = sum(1 for x in sp["split"]["test"] if tree_key(x) in tr)
    if leak:
        print("[STOP] 当前划分有 %d/%d 张测试图与训练集同树（group=%s）。"
              % (leak, len(sp["split"]["test"]), sp.get("group", "unknown")))
        print("       请换一个新的 --work 目录（例如 citdet_work_tree）重跑，"
              "或先删除该目录下的 split.json，让脚本重新按树划分。")
        return 3

    # 第二步：训练
    train_steps = []
    if not weights_of(a.work, "A0", a.seed):
        train_steps.append(("train_A0", [py, me, "train", "--work", a.work, "--arm", "A0",
                                         "--seed", str(a.seed), "--batch", str(a.batch),
                                         "--epochs", str(a.epochs)]))
    if not weights_of(a.work, "A1", a.seed):
        train_steps.append(("train_A1", [py, me, "train", "--work", a.work, "--arm", "A1",
                                         "--seed", str(a.seed), "--batch", str(a.batch),
                                         "--epochs", str(a.epochs), "--tile", str(a.tile),
                                         "--tiles-per-image", str(a.tiles_per_image)]))
    for name, cmd in train_steps:
        if not sh(cmd, J(name + ".log")):
            return 1

    # 第三步：训练完成后再定位权重，否则全新目录会取到 None
    w0, w1 = weights_of(a.work, "A0", a.seed), weights_of(a.work, "A1", a.seed)
    if not w0 or not w1:
        print("[FAIL] 训练结束仍找不到权重：A0=%s A1=%s" % (w0, w1))
        return 1
    evals = [
        ("EXT_A0_direct", w0, "direct", 640),
        ("EXT_A1_tile", w1, "tile", a.tile),
        ("EXT_A0_tile", w0, "tile", a.tile),
        ("EXT_A1_direct", w1, "direct", a.tile),
    ]
    steps2 = []
    for tag, w, mode, imgsz in evals:
        if not os.path.exists(os.path.join(a.work, "results", tag + ".json")):
            steps2.append((tag, [py, me, "eval", "--work", a.work, "--weights", w,
                                 "--mode", mode, "--imgsz", str(imgsz),
                                 "--tile", str(a.tile), "--tag", tag]))
    for name, cmd in steps2:
        if not sh(cmd, J(name + ".log")):
            return 1
    # 判定结果不影响"流程是否成功"：负结果也是有效结果，判定写在 verify.json 里
    cmd_verify(a)
    out = os.path.join(a.work, time.strftime("deliver_citdet_%Y%m%d_%H%M.zip"))
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in glob.glob(os.path.join(a.work, "*.json")) + \
                glob.glob(os.path.join(a.work, "results", "*.json")) + \
                glob.glob(os.path.join(a.work, "train_summary_*.json")) + \
                glob.glob(os.path.join(a.work, "logs", "*.log")):
            z.write(p, os.path.relpath(p, a.work))
    print("[pack] %s (%d files)" % (out, len(z.namelist())))
    return 0


# ---------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description="CitDet external validation pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("audit")
    p.add_argument("--raw", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--min-side", type=int, default=3000)
    p.add_argument("--min-edge", type=float, default=25.0)

    p = sub.add_parser("prepare")
    p.add_argument("--raw", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--block", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--group", default="tree", choices=["tree", "block"],
                   help="分组方式：tree=按树整组（默认，防泄漏）；block=按连续 N 张")

    p = sub.add_parser("leakcheck")
    p.add_argument("--work", required=True)

    p = sub.add_parser("train")
    p.add_argument("--work", required=True)
    p.add_argument("--arm", required=True, choices=["A0", "A1"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--tile", type=int, default=768)
    p.add_argument("--tiles-per-image", type=int, default=4)
    p.add_argument("--model", default="yolov8n.pt")
    p.add_argument("--imgsz", type=int, default=0, help="0 keeps the original 640 (A0) or tile size (A1)")
    p.add_argument("--suffix", default="", help="appended to the run name, e.g. _r2048")
    p.add_argument("--dry-run", action="store_true")

    p = sub.add_parser("eval")
    p.add_argument("--work", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--mode", required=True, choices=["direct", "tile"])
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--tile", type=int, default=768)
    p.add_argument("--part", default="test")
    p.add_argument("--conf", type=float, default=0.001)
    p.add_argument("--max-det", type=int, default=5000)
    p.add_argument("--tag", required=True)

    p = sub.add_parser("verify")
    p.add_argument("--work", required=True)

    p = sub.add_parser("all")
    p.add_argument("--raw", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--block", type=int, default=5)
    p.add_argument("--group", default="tree", choices=["tree", "block"])
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--tile", type=int, default=768)
    p.add_argument("--tiles-per-image", type=int, default=4)

    a = ap.parse_args()
    os.makedirs(getattr(a, "work", "."), exist_ok=True)
    return {"audit": cmd_audit, "prepare": cmd_prepare, "train": cmd_train,
            "eval": cmd_eval, "verify": cmd_verify, "all": cmd_all,
            "leakcheck": cmd_leakcheck}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
