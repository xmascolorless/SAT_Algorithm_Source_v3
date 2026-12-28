"""Shared helpers for dataset paths and YOLO labels."""
import math
from pathlib import Path


def read_list(path):
    """Read an image list, resolving relative entries from the list's directory."""
    list_path = Path(path).expanduser().resolve()
    rows = []
    for line in list_path.read_text(encoding="utf-8").splitlines():
        entry = line.strip()
        if not entry:
            continue
        image_path = Path(entry).expanduser()
        if not image_path.is_absolute():
            image_path = list_path.parent / image_path
        rows.append(image_path.resolve())
    return rows


def label_path(image_path):
    image_path = Path(image_path)
    candidates = [image_path.with_suffix(".txt")]
    parts = list(image_path.parts)
    for index in range(len(parts) - 1, -1, -1):
        if parts[index] == "images":
            label_parts = parts.copy()
            label_parts[index] = "labels"
            candidates.append(Path(*label_parts).with_suffix(".txt"))
            break
    candidates.append(
        image_path.parent.parent / "labels" / (image_path.stem + ".txt")
    )
    return next((candidate for candidate in candidates if candidate.is_file()), None)


def read_yolo(image_path, W, H):
    lab = label_path(image_path)
    if lab is None:
        raise FileNotFoundError(f"No YOLO label file found for {image_path}")
    boxes = []
    for line_number, line in enumerate(lab.read_text(encoding="utf-8").splitlines(), 1):
        q = line.split()
        if not q:
            continue
        if len(q) != 5:
            raise ValueError(f"{lab}:{line_number}: expected 5 YOLO fields, found {len(q)}")
        class_id, cx, cy, w, h = (float(v) for v in q)
        values = (class_id, cx, cy, w, h)
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"{lab}:{line_number}: non-finite YOLO value")
        if class_id != 0 or not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < w <= 1 and 0 < h <= 1):
            raise ValueError(f"{lab}:{line_number}: invalid single-class normalized YOLO box")
        boxes.append(((cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H))
    return boxes


def write_yolo(path, boxes, W, H):
    rows = []
    for x1, y1, x2, y2 in boxes:
        w = max(1.0, x2 - x1)
        h = max(1.0, y2 - y1)
        rows.append("%d %.6f %.6f %.6f %.6f" % (0, (x1 + w / 2) / W, (y1 + h / 2) / H, w / W, h / H))
    Path(path).write_text(chr(10).join(rows) + (chr(10) if rows else ""), encoding="utf-8")


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0
