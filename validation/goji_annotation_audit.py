#!/usr/bin/env python3
"""Recalculate the Goji v2 image-space box-size and annotation-quality summary."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
EXPECTED_COUNTS = {"close": 115, "wide": 45}
EXPECTED_TOTAL_BOXES = 69_564


def image_names(node: Any) -> list[str]:
    if isinstance(node, list):
        names = []
        for item in node:
            value = item if isinstance(item, str) else next(
                item[key] for key in ("name", "stem", "file", "image", "id")
                if key in item
            )
            names.append(Path(str(value)).stem)
        return names
    if isinstance(node, dict):
        for key in ("images", "names", "files", "items", "list"):
            if isinstance(node.get(key), list):
                return image_names(node[key])
    raise ValueError("Unsupported split entry; expected image names.")


def index_files(directory: Path, extensions: set[str]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for path in directory.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in extensions:
            continue
        if path.stem in result:
            raise ValueError(f"Duplicate file stem in {directory}: {path.stem}")
        result[path.stem] = path
    return result


def read_labels(path: Path) -> np.ndarray:
    rows: list[tuple[int, float, float, float, float]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"{path}:{line_no}: expected five YOLO fields.")
        try:
            cls = int(fields[0])
            cx, cy, width, height = map(float, fields[1:])
        except ValueError as exc:
            raise ValueError(f"{path}:{line_no}: invalid YOLO field.") from exc
        if cls != 0 or not all(math.isfinite(v) for v in (cx, cy, width, height)):
            raise ValueError(f"{path}:{line_no}: expected finite single-class coordinates.")
        if width <= 0 or height <= 0:
            raise ValueError(f"{path}:{line_no}: non-positive box width or height.")
        rows.append((cls, cx, cy, width, height))
    return np.asarray(rows, dtype=np.float64).reshape((-1, 5))


def max_pairwise_iou(boxes: np.ndarray) -> float:
    if len(boxes) < 2:
        return 0.0
    maximum = 0.0
    for i in range(len(boxes) - 1):
        left = np.maximum(boxes[i, :2], boxes[i + 1 :, :2])
        right = np.minimum(boxes[i, 2:], boxes[i + 1 :, 2:])
        wh = np.maximum(0.0, right - left)
        intersection = wh[:, 0] * wh[:, 1]
        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        others = boxes[i + 1 :]
        areas = (others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1])
        union = area_i + areas - intersection
        ious = np.divide(
            intersection, union, out=np.zeros_like(intersection), where=union > 0
        )
        if ious.size:
            maximum = max(maximum, float(np.max(ious)))
    return maximum


def audit(dataset_root: Path, split_path: Path) -> dict[str, Any]:
    split = json.loads(split_path.read_text(encoding="utf-8"))
    image_index = index_files(dataset_root / "images", IMAGE_EXTENSIONS)
    label_index = index_files(dataset_root / "labels", {".txt"})
    names_by_class: dict[str, set[str]] = {}
    for cls in ("close", "wide"):
        names = [
            name
            for part in ("train", "val", "test")
            for name in image_names(split[cls][part])
        ]
        if len(names) != EXPECTED_COUNTS[cls] or len(set(names)) != len(names):
            raise ValueError(f"{cls}: split roster count or uniqueness check failed.")
        names_by_class[cls] = set(names)
    all_names = names_by_class["close"] | names_by_class["wide"]
    if len(all_names) != 160 or names_by_class["close"] & names_by_class["wide"]:
        raise ValueError("The released split must partition 160 images into close and wide.")
    if set(image_index) != all_names or set(label_index) != all_names:
        raise ValueError(
            "Image/label files do not exactly match the split: "
            f"images={len(image_index)}, labels={len(label_index)}, expected={len(all_names)}."
        )

    edges_by_class: dict[str, list[float]] = {"close": [], "wide": []}
    quality = {
        "n_degenerate": 0,
        "n_out_of_frame": 0,
        "max_normalized_frame_excess": 0.0,
        "n_short_edge_below_5_px": 0,
        "min_short_edge_px": float("inf"),
        "max_pairwise_within_image_iou": 0.0,
        "short_edge_below_5_by_class": {"close": 0, "wide": 0},
    }
    total_boxes = 0

    for cls, names in names_by_class.items():
        for name in sorted(names):
            image = cv2.imread(str(image_index[name]), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Could not read image: {image_index[name]}")
            height, width = image.shape[:2]
            labels = read_labels(label_index[name])
            total_boxes += len(labels)

            cx, cy, box_w, box_h = labels[:, 1:].T
            x1 = (cx - box_w / 2) * width
            y1 = (cy - box_h / 2) * height
            x2 = (cx + box_w / 2) * width
            y2 = (cy + box_h / 2) * height
            degenerate = (x2 <= x1) | (y2 <= y1)
            quality["n_degenerate"] += int(np.count_nonzero(degenerate))

            edges = np.minimum(box_w * width, box_h * height)
            edges_by_class[cls].extend(edges.tolist())
            quality["n_short_edge_below_5_px"] += int(np.count_nonzero(edges < 5))
            quality["short_edge_below_5_by_class"][cls] += int(np.count_nonzero(edges < 5))
            quality["min_short_edge_px"] = min(
                quality["min_short_edge_px"], float(np.min(edges))
            )

            excess = np.maximum.reduce(
                (
                    -x1 / width,
                    -y1 / height,
                    (x2 - width) / width,
                    (y2 - height) / height,
                    np.zeros_like(x1),
                )
            )
            outside = excess > 0
            quality["n_out_of_frame"] += int(np.count_nonzero(outside))
            if excess.size:
                quality["max_normalized_frame_excess"] = max(
                    quality["max_normalized_frame_excess"], float(np.max(excess))
                )
            boxes = np.column_stack((x1, y1, x2, y2))
            quality["max_pairwise_within_image_iou"] = max(
                quality["max_pairwise_within_image_iou"],
                max_pairwise_iou(boxes),
            )

    all_edges = np.asarray(
        edges_by_class["close"] + edges_by_class["wide"], dtype=np.float64
    )
    def stats(values: list[float]) -> dict[str, float | int]:
        array = np.asarray(values, dtype=np.float64)
        return {
            "n_boxes": int(array.size),
            "median_short_edge_px": float(np.median(array)),
            "p10_short_edge_px": float(np.percentile(array, 10)),
            "mean_short_edge_px": float(np.mean(array)),
            "share_short_edge_below_45_pct": float(np.mean(array < 45) * 100),
        }

    quality["min_short_edge_px"] = float(quality["min_short_edge_px"])
    return {
        "status": "PASS",
        "dataset_doi": "10.17632/v769gwmvdw.2",
        "n_images": len(all_names),
        "n_boxes": total_boxes,
        "all_images": stats(edges_by_class["close"] + edges_by_class["wide"]),
        "classes": {cls: stats(values) for cls, values in edges_by_class.items()},
        "annotation_quality": quality,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument(
        "--split",
        type=Path,
        default=Path("data/splits/dataset_split_by_class.json"),
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = audit(args.dataset_root.resolve(), args.split.resolve())
    rendered = json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
