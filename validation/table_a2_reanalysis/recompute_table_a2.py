#!/usr/bin/env python3
"""Deterministic, conditional cluster-bootstrap reanalysis for Appendix Table A2."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


QUARTILES = {
    "Q1": lambda gt: gt <= 69,
    "Q2": lambda gt: (gt >= 70) & (gt <= 149),
    "Q3": lambda gt: (gt >= 150) & (gt <= 268),
    "Q4": lambda gt: gt >= 269,
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_route(path: Path) -> dict[str, dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"image", "gt", "pred", "fold", "threshold"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: missing required columns {sorted(required - set(reader.fieldnames or []))}")
        rows: dict[str, dict[str, Any]] = {}
        for line, row in enumerate(reader, 2):
            image = row["image"].strip()
            if not image or image in rows:
                raise ValueError(f"{path}:{line}: blank or duplicate image id {image!r}")
            gt = int(row["gt"])
            pred = float(row["pred"])
            fold = int(row["fold"])
            threshold = float(row["threshold"])
            if gt < 0 or not math.isfinite(pred) or not math.isfinite(threshold):
                raise ValueError(f"{path}:{line}: non-finite or invalid count/threshold")
            rows[image] = {"image": image, "gt": gt, "pred": pred, "fold": fold, "threshold": threshold}
    return rows


def read_clusters(path: Path, image_ids: set[str]) -> dict[str, str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    cluster_map: dict[str, str] = {}
    for i, component in enumerate(data["clusters"], 1):
        if len(component) < 2:
            raise ValueError("near_dup_clusters.json should contain only multi-image components")
        for image in component:
            if image not in image_ids:
                continue
            if image in cluster_map:
                raise ValueError(f"image occurs in more than one near-duplicate component: {image}")
            cluster_map[image] = f"component_{i:03d}"
    for image in image_ids:
        cluster_map.setdefault(image, f"singleton::{image}")
    return cluster_map


def validate_roster(
    whole: dict[str, dict[str, Any]],
    tiled: dict[str, dict[str, Any]],
    fold_path: Path,
    cluster_map: dict[str, str],
) -> tuple[list[int], dict[int, dict[str, list[str]]]]:
    if set(whole) != set(tiled):
        raise ValueError("whole/tiled image rosters differ")
    for image in whole:
        a, b = whole[image], tiled[image]
        if (a["gt"], a["fold"]) != (b["gt"], b["fold"]):
            raise ValueError(f"whole/tiled GT or fold mismatch for {image}")
    folds_obj = json.loads(fold_path.read_text(encoding="utf-8"))
    declared: list[str] = []
    fold_rosters: dict[int, set[str]] = {}
    for fold in folds_obj["folds"]:
        fold_id = int(fold["fold"])
        test = [str(x) for x in fold["test"]]
        if len(test) != len(set(test)):
            raise ValueError(f"duplicate image in frozen test roster for fold {fold_id}")
        fold_rosters[fold_id] = set(test)
        declared.extend(test)
    if len(declared) != len(set(declared)):
        raise ValueError("frozen outer test rosters overlap; expected an OOF partition")
    if set(declared) != set(whole):
        raise ValueError("OOF roster differs from the union of frozen outer test rosters")
    folds = sorted({int(row["fold"]) for row in whole.values()})
    if folds != sorted(fold_rosters):
        raise ValueError("fold ids in OOF CSV do not match frozen fold roster")
    groups_by_fold: dict[int, dict[str, list[str]]] = {}
    for fold_id in folds:
        observed = sorted(image for image, row in whole.items() if int(row["fold"]) == fold_id)
        if set(observed) != fold_rosters[fold_id]:
            raise ValueError(f"fold {fold_id}: OOF images differ from frozen test roster")
        groups: dict[str, list[str]] = defaultdict(list)
        for image in observed:
            groups[cluster_map[image]].append(image)
        # A connected component must not be split across held-out folds.
        for group_id, images in groups.items():
            if any(int(whole[x]["fold"]) != fold_id for x in images):
                raise ValueError(f"near-duplicate group crosses OOF folds: {group_id}")
        groups_by_fold[fold_id] = {
            group_id: sorted(images) for group_id, images in sorted(groups.items())
        }
    for group_id in set(cluster_map.values()):
        assigned = {
            int(whole[image]["fold"])
            for image in whole
            if cluster_map[image] == group_id
        }
        if len(assigned) != 1:
            raise ValueError(f"near-duplicate component crosses OOF folds: {group_id}")
    return folds, groups_by_fold


def regression(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    xbar = float(np.mean(x))
    ybar = float(np.mean(y))
    denom = float(np.sum((x - xbar) ** 2))
    if denom <= 0:
        raise ValueError("OLS undefined: annotated counts have zero variance")
    slope = float(np.sum((x - xbar) * (y - ybar)) / denom)
    return slope, float(ybar - slope * xbar)


def measures(rows: list[dict[str, Any]]) -> dict[str, float]:
    gt = np.asarray([r["gt"] for r in rows], dtype=np.float64)
    pred = np.asarray([r["pred"] for r in rows], dtype=np.float64)
    slope, intercept = regression(gt, pred)
    result = {"slope": slope, "intercept": intercept}
    for name, selector in QUARTILES.items():
        mask = selector(gt)
        if not np.any(mask) or np.sum(gt[mask]) <= 0:
            raise ValueError(f"empty or zero-denominator quartile {name} in bootstrap sample")
        result[name] = float(100.0 * np.sum(pred[mask] - gt[mask]) / np.sum(gt[mask]))
    return result


def write_csv(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=Path(__file__).parent / "input")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "output")
    args = parser.parse_args()
    src = args.input_dir.resolve()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    p_whole = src / "goji_oof_counts_whole2048.csv"
    p_tiled = src / "goji_oof_counts_tile1024.csv"
    p_clusters = src / "near_dup_clusters.json"
    p_folds = src / "folds_goji_close_v1.json"

    whole = read_route(p_whole)
    tiled = read_route(p_tiled)
    cluster_map = read_clusters(p_clusters, set(whole))
    folds, groups = validate_roster(whole, tiled, p_folds, cluster_map)
    n_per_fold = {
        str(f): {
            "images": sum(len(xs) for xs in groups[f].values()),
            "cluster_units": len(groups[f]),
            "multi_image_units": sum(len(xs) > 1 for xs in groups[f].values()),
        }
        for f in folds
    }
    observed = {
        "whole": measures([whole[k] for k in sorted(whole)]),
        "tiled": measures([tiled[k] for k in sorted(tiled)]),
    }

    rng = np.random.Generator(np.random.PCG64(20261223))
    metric_names = ["slope", "intercept", "Q1", "Q2", "Q3", "Q4"]
    samples: dict[str, list[list[float]]] = {
        route: [] for route in ("whole", "tiled")
    }
    boot_rows: list[list[Any]] = []
    for replicate in range(1, 10001):
        sampled_ids: list[str] = []
        for fold_id in folds:
            group_ids = list(groups[fold_id])
            choices = rng.integers(0, len(group_ids), size=len(group_ids))
            for choice in choices:
                sampled_ids.extend(groups[fold_id][group_ids[int(choice)]])
        for route, data in (("whole", whole), ("tiled", tiled)):
            vals = measures([data[image] for image in sampled_ids])
            samples[route].append([vals[k] for k in metric_names])
            boot_rows.append(
                [replicate, route, *(f"{vals[k]:.12g}" for k in metric_names)]
            )

    summary_rows: list[list[Any]] = []
    for route in ("whole", "tiled"):
        array = np.asarray(samples[route], dtype=np.float64)
        for j, metric in enumerate(metric_names):
            lo, hi = np.percentile(array[:, j], [2.5, 97.5], method="linear")
            point = observed[route][metric]
            n = len(whole)
            if metric.startswith("Q"):
                n = sum(QUARTILES[metric](np.asarray([whole[k]["gt"] for k in whole], dtype=np.int64)))
            summary_rows.append([route, metric, f"{point:.12g}", f"{lo:.12g}", f"{hi:.12g}", n])

    write_csv(
        out / "table_a2_recomputed.csv",
        ["route", "measure", "point_estimate", "ci95_lower", "ci95_upper", "n_images"],
        summary_rows,
    )
    write_csv(
        out / "bootstrap_replicates.csv",
        ["replicate", "route", *metric_names],
        boot_rows,
    )
    input_hashes = {
        p.name: sha256(p) for p in (p_whole, p_tiled, p_clusters, p_folds)
    }
    summary = {
        "analysis": "Goji close-range out-of-fold count analysis",
        "n_images": len(whole),
        "n_folds": len(folds),
        "fold_group_counts": n_per_fold,
        "n_mult_image_components_in_oof": sum(
            len(v) > 1
            for fold_groups in groups.values()
            for v in fold_groups.values()
        ),
        "point_estimates": observed,
        "bootstrap": {
            "replicates": 10000,
            "seed": 20261223,
            "bit_generator": "NumPy PCG64",
            "percentile_method": "linear",
            "paired_routes": True,
            "same_cluster_unit_count_per_fold": True,
        },
        "input_sha256": input_hashes,
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "uncertainty": "Intervals are conditional on the five fitted fold models.",
    }
    (out / "table_a2_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
