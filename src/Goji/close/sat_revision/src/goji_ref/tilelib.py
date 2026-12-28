"""切片几何与标签工具（v2：并入 v3 全部修补）。

相对 v1 的修正：
- 支持 yolo_dataset/<cls>/images/<part> 与扁平 yolo_dataset/images/<part> 两种布局；
- 边长口径统一为 min(w, h)，与论文 boxes_ge45px 定义一致；
- 标签裁剪规则不变：目标框中心落在切片内才保留。
"""
import os

import cv2
import numpy as np

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def imread(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError("cannot read image: %s" % path)
    return img


def part_dirs(root, cls, part):
    """返回 (images_dir, labels_dir)。先试两分类布局，再退回扁平布局。"""
    cands = [os.path.join(root, cls), root]
    for base in cands:
        img_dir = os.path.join(base, "images", part)
        lb_dir = os.path.join(base, "labels", part)
        if os.path.isdir(img_dir):
            return img_dir, lb_dir
    raise FileNotFoundError(
        "no images dir for cls=%s part=%s under %s (tried %s)" % (cls, part, root, cands))


def find_image(root, cls, part, stem):
    img_dir, _ = part_dirs(root, cls, part)
    for ext in IMG_EXTS:
        p = os.path.join(img_dir, stem + ext)
        if os.path.exists(p):
            return p
    raise FileNotFoundError("image not found: %s (%s)" % (stem, img_dir))


def label_file(root, cls, part, stem):
    """与 find_image 同一套布局解析，避免手工拼路径拼错层级。"""
    _, lb_dir = part_dirs(root, cls, part)
    return os.path.join(lb_dir, stem + ".txt")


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


def red_mask(img, downscale=0.1):
    h, w = img.shape[:2]
    if downscale != 1.0:
        img = cv2.resize(img, (max(1, int(w * downscale)), max(1, int(h * downscale))),
                         interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hh, ss, vv = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    return (((hh <= 15) | (hh >= 165)) & (ss > 90) & (vv > 50)).astype(np.uint8)


def adaptive_tiles(img, size, overlap=0.25, density_threshold=0.15, return_density=False):
    H, W = img.shape[:2]
    grid = uniform_tiles(H, W, size, overlap)
    mask = red_mask(img, downscale=1.0)
    integral = cv2.integral(mask)
    dens = []
    for (x0, y0, x1, y1) in grid:
        area = max(1, (y1 - y0) * (x1 - x0))
        s = integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0]
        dens.append(float(s) / area)
    mean_d = float(np.mean(dens)) if dens else 0.0
    if mean_d <= 0:
        kept = grid
    else:
        thr = density_threshold * mean_d
        kept = [g for g, d in zip(grid, dens) if d >= thr]
        if len(kept) < 0.6 * len(grid):
            kept = grid
    if return_density:
        return kept, dens, mean_d
    return kept


def read_yolo_label(path):
    boxes = []
    if not os.path.exists(path):
        return boxes
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 5:
                continue
            boxes.append((int(float(parts[0])), float(parts[1]), float(parts[2]),
                          float(parts[3]), float(parts[4])))
    return boxes


def to_xyxy(boxes, W, H):
    """返回 (cls, x1, y1, x2, y2) 五元组；评估侧必须取 [1:5]，不能取 [:4]。"""
    out = []
    for (c, cx, cy, bw, bh) in boxes:
        w, h = bw * W, bh * H
        out.append((c, cx * W - w / 2.0, cy * H - h / 2.0, cx * W + w / 2.0, cy * H + h / 2.0))
    return out


def edge_px(boxes_xyxy):
    """论文口径：边长取 min(w, h)。"""
    return [min(d - a, e - b) for (_, a, b, d, e) in boxes_xyxy]


def crop_labels(boxes_xyxy, x0, y0, x1, y1, min_edge=2.0):
    tw, th = x1 - x0, y1 - y0
    rows = []
    for (c, a, b, d, e) in boxes_xyxy:
        cx, cy = (a + d) / 2.0, (b + e) / 2.0
        if not (x0 <= cx < x1 and y0 <= cy < y1):
            continue
        a2, b2 = max(a, x0), max(b, y0)
        d2, e2 = min(d, x1), min(e, y1)
        if (d2 - a2) < min_edge or (e2 - b2) < min_edge:
            continue
        rows.append("%d %.6f %.6f %.6f %.6f" % (
            c, ((a2 + d2) / 2.0 - x0) / tw, ((b2 + e2) / 2.0 - y0) / th,
            (d2 - a2) / tw, (e2 - b2) / th))
    return rows


def sample_tiles(img, boxes_xyxy, k, size, rng, overlap=0.25, include_empty=False,
                 n_empty=0):
    """抽取 k 个切片。

    include_empty=True 时，空切片（无标注框）也参与抽取，用于检验
    "训练只喂有目标切片"带来的分布偏差。
    """
    H, W = img.shape[:2]
    grid = uniform_tiles(H, W, size, overlap)
    picked = []
    empties = []
    for idx in rng.permutation(len(grid)):
        x0, y0, x1, y1 = grid[idx]
        rows = crop_labels(boxes_xyxy, x0, y0, x1, y1)
        if rows and len(picked) < k:
            picked.append((x0, y0, x1, y1, rows))
        elif not rows and include_empty and len(empties) < n_empty:
            empties.append((x0, y0, x1, y1, []))
        if len(picked) >= k and len(empties) >= (n_empty if include_empty else 0):
            break
    if include_empty:
        picked = picked + empties
    return picked, len(grid)
