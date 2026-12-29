#!/usr/bin/env python3
"""Build fold-calibrated OOF counts from the released raw counts and factors."""
from __future__ import annotations

import csv
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
CAL_DIR = Path(__file__).resolve().parent
INPUT_DIR = ROOT / "validation" / "table_a2_reanalysis" / "input"
FACTORS_PATH = CAL_DIR / "fold_validation_calibration_factors.csv"
OUTPUT_PATH = CAL_DIR / "oof_counts_raw_and_validation_calibrated.csv"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    factors = read_csv(FACTORS_PATH)
    factor_map: dict[tuple[str, int], dict[str, float]] = {}
    for row in factors:
        arm = row["arm"].strip()
        fold = int(row["fold"])
        key = (arm, fold)
        if key in factor_map:
            raise ValueError(f"duplicate calibration factor: {key}")
        gt_sum = int(row["validation_gt_sum"])
        pred_sum = int(row["validation_pred_sum_at_threshold"])
        factor = float(row["multiplicative_factor_gt_over_pred"])
        threshold = float(row["threshold"])
        calculated_factor = gt_sum / pred_sum if pred_sum else math.nan
        if (
            not math.isfinite(factor)
            or factor <= 0
            or not math.isfinite(threshold)
            or gt_sum <= 0
            or pred_sum <= 0
            or not math.isclose(factor, calculated_factor, rel_tol=0, abs_tol=1e-12)
        ):
            raise ValueError(f"invalid calibration factor or threshold: {key}")
        factor_map[key] = {"factor": factor, "threshold": threshold}

    result: list[dict[str, str]] = []
    route_rosters: dict[str, dict[str, tuple[int, int]]] = {}
    input_files = {
        "whole2048": INPUT_DIR / "goji_oof_counts_whole2048.csv",
        "tile1024": INPUT_DIR / "goji_oof_counts_tile1024.csv",
    }
    for arm, path in input_files.items():
        roster: dict[str, tuple[int, int]] = {}
        for row in read_csv(path):
            image = row["image"].strip()
            fold = int(row["fold"])
            gt = int(row["gt"])
            pred = float(row["pred"])
            threshold = float(row["threshold"])
            key = (arm, fold)
            if key not in factor_map:
                raise ValueError(f"missing validation factor for {key}")
            factor_record = factor_map[key]
            if not math.isclose(threshold, factor_record["threshold"], rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"threshold mismatch for {arm}/{fold}/{image}")
            if image in roster:
                raise ValueError(f"duplicate OOF image: {arm}/{image}")
            if gt < 0 or pred < 0 or not math.isfinite(pred):
                raise ValueError(f"invalid count: {arm}/{fold}/{image}")
            calibrated = pred * factor_record["factor"]
            if gt == 0:
                raw_ape = calibrated_ape = ""
            else:
                raw_ape = f"{abs(pred - gt) / gt * 100:.12g}"
                calibrated_ape = f"{abs(calibrated - gt) / gt * 100:.12g}"
            roster[image] = (gt, fold)
            result.append(
                {
                    "arm": arm,
                    "fold": str(fold),
                    "image": image,
                    "gt": str(gt),
                    "raw_pred": f"{pred:.12g}",
                    "threshold": f"{threshold:.12g}",
                    "validation_factor": f"{factor_record['factor']:.12g}",
                    "calibrated_pred": f"{calibrated:.12g}",
                    "raw_per_image_ape_pct": raw_ape,
                    "calibrated_per_image_ape_pct": calibrated_ape,
                }
            )
        route_rosters[arm] = roster

    if route_rosters["whole2048"] != route_rosters["tile1024"]:
        raise ValueError("whole-image and tiled OOF rosters, GT counts, folds, or thresholds differ")
    expected_factors = {
        (arm, fold)
        for arm in input_files
        for fold in {record[1] for record in route_rosters[arm].values()}
    }
    if expected_factors != set(factor_map):
        raise ValueError("calibration-factor rows do not exactly match the five-fold OOF inputs")

    fields = [
        "arm",
        "fold",
        "image",
        "gt",
        "raw_pred",
        "threshold",
        "validation_factor",
        "calibrated_pred",
        "raw_per_image_ape_pct",
        "calibrated_per_image_ape_pct",
    ]
    with OUTPUT_PATH.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)
    print(
        f"PASS: wrote {len(result)} rows for {len(route_rosters['whole2048'])} "
        f"paired OOF images and {len(factor_map)} route-fold calibration factors."
    )


if __name__ == "__main__":
    main()
