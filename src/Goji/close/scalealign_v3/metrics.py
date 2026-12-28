"""双口径评估（v2）：全量 / >=45px 子集，pooled 与 macro 两种估计量。

v2 修正：>=45px 判定改用 min(w, h)，与论文及划分文件定义一致（v1 误用 max）。
"""
import numpy as np


def iou_matrix(pred, gt):
    if len(pred) == 0 or len(gt) == 0:
        return np.zeros((len(pred), len(gt)))
    p = np.asarray(pred, dtype=float)
    g = np.asarray(gt, dtype=float)
    ix1 = np.maximum(p[:, None, 0], g[None, :, 0])
    iy1 = np.maximum(p[:, None, 1], g[None, :, 1])
    ix2 = np.minimum(p[:, None, 2], g[None, :, 2])
    iy2 = np.minimum(p[:, None, 3], g[None, :, 3])
    iw = np.clip(ix2 - ix1, 0, None)
    ih = np.clip(iy2 - iy1, 0, None)
    inter = iw * ih
    ap = np.clip(p[:, 2] - p[:, 0], 0, None) * np.clip(p[:, 3] - p[:, 1], 0, None)
    ag = np.clip(g[:, 2] - g[:, 0], 0, None) * np.clip(g[:, 3] - g[:, 1], 0, None)
    union = ap[:, None] + ag[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def greedy_match(pred, gt, thr):
    if len(pred) == 0:
        return [], []
    if len(gt) == 0:
        return [], [-1] * len(pred)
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
    return [int(j) for j in np.where(taken)[0]], assigned.tolist()


def ap_all_points(tp_flags, n_gt):
    if n_gt == 0:
        return float("nan")
    if len(tp_flags) == 0:
        return 0.0
    tp_flags = np.asarray(tp_flags, dtype=bool)
    tp = np.cumsum(tp_flags)
    fp = np.cumsum(~tp_flags)
    recall = tp / float(n_gt)
    precision = tp / np.maximum(tp + fp, 1e-9)
    for i in range(len(precision) - 2, -1, -1):
        precision[i] = max(precision[i], precision[i + 1])
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def _clean(pred):
    out = []
    for p in pred:
        x1, y1, x2, y2 = float(p[0]), float(p[1]), float(p[2]), float(p[3])
        if x2 <= x1 or y2 <= y1:
            continue
        out.append([x1, y1, x2, y2, float(p[4])])
    return out


def evaluate_image(pred, gt, iou_lo=0.50, iou_hi=0.95, iou_step=0.05, scope_px=45.0):
    pred = _clean(pred)
    gt = [list(map(float, g[:4])) for g in gt]
    _, full_assign = greedy_match(pred, gt, 0.50)
    gt_edge = [min(g[2] - g[0], g[3] - g[1]) for g in gt]
    out_of_scope_pred = set()
    for pi, gj in enumerate(full_assign):
        if gj >= 0 and gt_edge[gj] < scope_px:
            out_of_scope_pred.add(pi)

    res = {}
    for name, keep_idx in (
        ("full", list(range(len(gt)))),
        ("ge45", [i for i, e in enumerate(gt_edge) if e >= scope_px]),
    ):
        gts = [gt[i] for i in keep_idx]
        preds = pred if name == "full" else [p for i, p in enumerate(pred) if i not in out_of_scope_pred]
        scores = np.asarray([p[4] for p in preds], dtype=float)
        order = np.argsort(-scores) if len(scores) else np.zeros(0, dtype=int)
        aps, ap50, flags50 = [], float("nan"), np.zeros(0, dtype=bool)
        thr = iou_lo
        while thr <= iou_hi + 1e-9:
            if len(gts) == 0 or len(preds) == 0:
                aps.append(0.0)
                if abs(thr - 0.50) < 1e-9:
                    ap50, flags50 = 0.0, np.zeros(len(preds), dtype=bool)
                thr += iou_step
                continue
            _, assign = greedy_match(preds, gts, thr)
            flags = np.array([a >= 0 for a in assign], dtype=bool)
            aps.append(ap_all_points(flags[order], len(gts)))
            if abs(thr - 0.50) < 1e-9:
                ap50, flags50 = aps[-1], flags
            thr += iou_step
        n_tp50 = int(flags50.sum()) if len(flags50) else 0
        res[name] = {
            "ap50": ap50,
            "ap50_95": float(np.mean(aps)) if aps else float("nan"),
            "n_gt": len(gts),
            "n_pred": len(preds),
            "tp50": n_tp50,
            "recall": n_tp50 / float(len(gts)) if gts else 0.0,
            "precision": n_tp50 / float(len(preds)) if preds else 0.0,
        }
        res.setdefault("arrays", {})[name] = {
            "scores": scores[order].tolist(),
            "tp": (flags50[order].tolist() if len(flags50) else []),
        }
    return res


def pooled(records, caliber):
    all_gt = sum(r["per_image"][caliber]["n_gt"] for r in records)
    scores, tps = [], []
    for r in records:
        im = r["arrays"][caliber]
        scores.extend(im["scores"])
        tps.extend(im["tp"])
    if not scores or all_gt == 0:
        return float("nan")
    order = np.argsort(-np.asarray(scores))
    return ap_all_points(np.asarray(tps, dtype=bool)[order], all_gt)


def macro(records, caliber):
    vals = [r["per_image"][caliber]["ap50"] for r in records]
    vals = [v for v in vals if not np.isnan(v)]
    return float(np.mean(vals)) if vals else float("nan")


def bootstrap_delta(rec_a, rec_b, caliber, mode="macro", n_boot=10000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(rec_a)
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if mode == "macro":
            a = np.mean([rec_a[i]["per_image"][caliber]["ap50"] for i in idx])
            b = np.mean([rec_b[i]["per_image"][caliber]["ap50"] for i in idx])
            deltas.append(a - b)
        else:
            deltas.append(pooled([rec_a[i] for i in idx], caliber)
                          - pooled([rec_b[i] for i in idx], caliber))
    arr = np.asarray(deltas, dtype=float)
    arr = arr[~np.isnan(arr)]
    return float(np.mean(arr)), float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))
