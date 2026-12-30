#!/usr/bin/env python3
"""Recalculate CitDet pooled AP50 from the retained S4 detections.

Run from any working directory with NumPy installed:
    python paper_reconstruction/recalculate_citdet_s4.py

The script validates the six route-by-seed groups and compares recalculated
values with the reported pooled AP50 values in Supplementary Data S2. It does
not run model inference or training.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.CitDet.tree_grouped.citdet import ap_all_points  # noqa: E402


DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "supplementary"
DEFAULT_DETECTIONS = (
    DEFAULT_DATA_DIR / "Supplementary_Data_S4_CitDet_test_detection_records.csv"
)
DEFAULT_SUMMARY = DEFAULT_DATA_DIR / "Supplementary_Data_S2_CitDet_three_seed_metrics.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detections", type=Path, default=DEFAULT_DETECTIONS)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    return parser.parse_args()


def read_summary(path: Path) -> dict[tuple[str, int], dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    required = {
        "dataset",
        "route",
        "seed",
        "test_pooled_ap50",
        "test_images",
        "test_ground_truth_boxes",
    }
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"Unexpected or empty S2 summary file: {path}")
    if any(row["dataset"] != "CitDet" for row in rows):
        raise ValueError("S2 contains a row whose dataset is not CitDet.")
    keys = [(row["route"], int(row["seed"])) for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("S2 contains duplicate route-seed rows.")
    return {(row["route"], int(row["seed"])): row for row in rows}


def read_detections(path: Path):
    required = {
        "route",
        "seed",
        "image_order",
        "image_id",
        "n_ground_truth",
        "n_detections",
        "detection_rank",
        "confidence",
        "tp_at_iou_0_5",
    }
    groups = defaultdict(lambda: {"images": {}, "scores": [], "tp": []})
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"Unexpected S4 columns in: {path}")
        for line_number, row in enumerate(reader, start=2):
            key = (row["route"], int(row["seed"]))
            group = groups[key]
            image_id = row["image_id"]
            image_order = int(row["image_order"])
            n_gt = int(row["n_ground_truth"])
            n_det = int(row["n_detections"])
            rank = int(row["detection_rank"])

            image = group["images"].setdefault(
                image_id,
                {
                    "image_order": image_order,
                    "n_ground_truth": n_gt,
                    "n_detections": n_det,
                    "rows": 0,
                },
            )
            expected = (image["image_order"], image["n_ground_truth"], image["n_detections"])
            observed = (image_order, n_gt, n_det)
            if expected != observed:
                raise ValueError(
                    f"Inconsistent image metadata at {path}:{line_number}: {image_id}"
                )
            image["rows"] += 1

            if n_det == 0:
                if rank != 0 or row["confidence"] or row["tp_at_iou_0_5"]:
                    raise ValueError(
                        f"Invalid zero-detection sentinel at {path}:{line_number}"
                    )
                continue

            if not row["confidence"] or row["tp_at_iou_0_5"] not in {"0", "1"}:
                raise ValueError(f"Missing score/TP flag at {path}:{line_number}")
            group["scores"].append(float(row["confidence"]))
            group["tp"].append(row["tp_at_iou_0_5"] == "1")

    return groups


def main() -> int:
    args = parse_args()
    summary = read_summary(args.summary)
    groups = read_detections(args.detections)
    if set(groups) != set(summary):
        missing = sorted(set(summary) - set(groups))
        extra = sorted(set(groups) - set(summary))
        raise ValueError(f"Route-seed groups differ; missing={missing}, extra={extra}")

    common_roster = None
    results = []
    for key in sorted(summary):
        group = groups[key]
        images = group["images"]
        summary_row = summary[key]
        expected_n = int(summary_row["test_images"])
        expected_gt = int(summary_row["test_ground_truth_boxes"])
        if len(images) != expected_n:
            raise ValueError(f"{key}: expected {expected_n} images, found {len(images)}")
        roster = set(images)
        if common_roster is None:
            common_roster = roster
        elif roster != common_roster:
            raise ValueError(f"{key}: test-image roster differs from the other runs")
        if sum(meta["n_ground_truth"] for meta in images.values()) != expected_gt:
            raise ValueError(f"{key}: ground-truth total differs from S2")
        for image_id, meta in images.items():
            if meta["rows"] != max(meta["n_detections"], 1):
                raise ValueError(
                    f"{key}, {image_id}: detection-row count does not match n_detections"
                )

        scores = np.asarray(group["scores"], dtype=float)
        tp = np.asarray(group["tp"], dtype=bool)
        if len(scores) != len(tp):
            raise ValueError(f"{key}: score and TP arrays differ in length")
        order = np.argsort(-scores)
        recalculated = ap_all_points(tp[order], expected_gt)
        reported = float(summary_row["test_pooled_ap50"])
        passed = round(recalculated, 4) == round(reported, 4)
        results.append((key, recalculated, reported, passed))

    print("route,seed,recalculated_ap50,reported_ap50,rounded_to_4dp")
    for (route, seed), recalculated, reported, passed in results:
        print(f"{route},{seed},{recalculated:.10f},{reported:.10f},{'PASS' if passed else 'FAIL'}")
    failed = [key for key, _, _, passed in results if not passed]
    if failed:
        print(f"Mismatch at four decimal places: {failed}", file=sys.stderr)
        return 1
    print(f"PASS: {len(results)} route-seed AP50 values match S2 at four decimals.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
