from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

from common import json_read, json_write, package_root

THRESHOLDS = [round(x, 2) for x in np.arange(0.02, 0.941, 0.01)]


def mape(actual: list[int], predicted: list[int]) -> float:
    a = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    keep = a > 0
    if not np.any(keep):
        return float("nan")
    return float(np.mean(np.abs(p[keep] - a[keep]) / a[keep]) * 100)


def load_goji(path: Path) -> list[dict[str, Any]]:
    doc = json_read(path)
    out = []
    for r in doc["records"]:
        out.append({
            "image": r["image"],
            "gt": int(r["per_image"]["full"]["n_gt"]),
            "scores": [float(x) for x in r["arrays"]["full"]["scores"]],
        })
    return out


def load_citdet(path: Path) -> tuple[list[dict[str, Any]], dict]:
    doc = json_read(path)
    out = []
    for r in doc["records"]:
        out.append({
            "image": r["image"],
            "gt": int(r["n_gt"]),
            "scores": [float(x) for x in r["scores"]],
        })
    return out, doc["summary"]


def counts_at(rows: list[dict[str, Any]], threshold: float) -> list[int]:
    return [sum(score > threshold for score in r["scores"]) for r in rows]


def fit_threshold(val_rows: list[dict[str, Any]]) -> tuple[float, float]:
    actual = [r["gt"] for r in val_rows]
    best = None
    for threshold in THRESHOLDS:
        err = mape(actual, counts_at(val_rows, threshold))
        candidate = (err, threshold)
        if best is None or candidate < best:
            best = candidate
    assert best is not None
    return float(best[1]), float(best[0])


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def classify_paired_ap_differences(
    differences: list[float], margin: float, t_critical_df4: float
) -> dict[str, Any]:
    vals = np.asarray(differences, dtype=float)
    if vals.shape != (5,) or not np.all(np.isfinite(vals)):
        raise ValueError("预设 Goji 配对 AP 判定要求五个有限的外层折差值")
    mean = float(np.mean(vals))
    sd = float(np.std(vals, ddof=1))
    half_width = float(t_critical_df4) * sd / math.sqrt(5)
    ci = [mean - half_width, mean + half_width]
    if mean >= margin and ci[0] > 0:
        classification = "whole2048_directional"
    elif mean <= -margin and ci[1] < 0:
        classification = "tile1024_directional"
    elif ci[0] >= -margin and ci[1] <= margin:
        classification = "compatible_with_prespecified_margin_not_formal_equivalence"
    else:
        classification = "inconclusive"
    return {
        "orientation": "whole2048 minus tile1024",
        "fold_level_values": vals.tolist(),
        "mean": mean,
        "sd": sd,
        "student_t_95_ci_df4": ci,
        "pre_specified_margin": float(margin),
        "classification": classification,
        "interpretation": "The margin compatibility label is not a formal equivalence claim.",
    }


def goji_cv_summary(output: Path) -> dict:
    parameters = json_read(package_root() / "analysis_parameters.json")
    cv_rule = parameters["goji_grouped_cross_validation"]
    root = output / "goji_cv"
    fold_doc = json_read(root / "fold_metrics.json")
    per_fold_rows, oof_by_arm = [], {"whole2048": [], "tile1024": []}
    expected_test = {}
    seen_oof: dict[str, int] = {}
    for fold in fold_doc["folds"]:
        expected_test[int(fold["fold"])] = set(fold["test_images"])
        for arm in ("whole2048", "tile1024"):
            val_path = root / "results" / f"fold{fold['fold']:02d}_{arm}_val.json"
            test_path = root / "results" / f"fold{fold['fold']:02d}_{arm}_test.json"
            val_rows, test_rows = load_goji(val_path), load_goji(test_path)
            if len({r["image"] for r in val_rows}) != len(val_rows):
                raise ValueError(f"Goji fold {fold['fold']} {arm} validation 有重复图像")
            test_names = [r["image"] for r in test_rows]
            if len(set(test_names)) != len(test_names) or set(test_names) != expected_test[int(fold["fold"])]:
                raise ValueError(f"Goji fold {fold['fold']} {arm} test 图像集合与冻结折分不一致")
            if any(r["gt"] <= 0 for r in val_rows + test_rows):
                raise ValueError(f"Goji fold {fold['fold']} {arm} 出现非正 GT 图像，MAPE 口径不成立")
            threshold, val_error = fit_threshold(val_rows)
            test_counts = counts_at(test_rows, threshold)
            test_actual = [r["gt"] for r in test_rows]
            test_err = mape(test_actual, test_counts)
            total_gt = sum(test_actual)
            total_pred = sum(test_counts)
            per_fold_rows.append({
                "fold": fold["fold"],
                "arm": arm,
                "threshold_fit_on_fold_validation": threshold,
                "validation_image_mape_pct": round(val_error, 6),
                "test_image_mape_pct": round(test_err, 6),
                "test_image_n": len(test_rows),
                "test_gt_boxes": total_gt,
                "test_predicted_count_sum": total_pred,
                "test_aggregate_signed_error_pct": round((total_pred - total_gt) / total_gt * 100, 6)
                if total_gt else None,
                "test_pooled_ap50": fold["arms"][arm]["test"]["pooled_ap50"],
                "test_macro_ap50": fold["arms"][arm]["test"]["macro_ap50"],
                "fold_test_partition_sha256": __import__("hashlib").sha256(
                    "\n".join(sorted(r["image"] for r in test_rows)).encode()
                ).hexdigest(),
            })
            for row, count in zip(test_rows, test_counts):
                seen_oof[row["image"]] = seen_oof.get(row["image"], 0) + 1
                oof_by_arm[arm].append({"image": row["image"], "gt": row["gt"], "pred": count,
                                        "fold": fold["fold"], "threshold": threshold})
    if len(seen_oof) != 115 or any(count != 2 for count in seen_oof.values()):
        raise ValueError(
            "Goji OOF test 必须由五折×两臂覆盖恰好 115 张图像，每张图像在每臂中测试一次"
        )
    write_csv(root / "goji_threshold_transfer_by_fold.csv", per_fold_rows)

    fold_differences = [
        float(fold["arms"]["whole2048"]["test"]["pooled_ap50"])
        - float(fold["arms"]["tile1024"]["test"]["pooled_ap50"])
        for fold in fold_doc["folds"]
    ]
    ap_decision = classify_paired_ap_differences(
        fold_differences,
        float(cv_rule["decision_margin_ap"]),
        float(cv_rule["two_sided_95_t_critical_df4"]),
    )
    ap_decision["pre_specified_interpretation"] = cv_rule["interpretation"]

    all_metrics = {}
    seed = 20261223
    rng = np.random.default_rng(seed)
    n = len(oof_by_arm["whole2048"])
    subset_ids = {
        k: [rng.choice(n, size=k, replace=False) for _ in range(3000)]
        for k in range(1, 11)
    }
    for arm, rows in oof_by_arm.items():
        actual = [r["gt"] for r in rows]
        predicted = [r["pred"] for r in rows]
        n = len(rows)
        reg = np.polyfit(np.asarray(actual, float), np.asarray(predicted, float), 1)
        aggregation = []
        matrix = np.asarray([[r["gt"], r["pred"]] for r in rows], dtype=float)
        for k in range(1, 11):
            vals = []
            for ids in subset_ids[k]:
                gt = float(matrix[ids, 0].sum())
                pred = float(matrix[ids, 1].sum())
                vals.append(abs(pred - gt) / gt * 100 if gt else float("nan"))
            arr = np.asarray(vals, dtype=float)
            aggregation.append({
                "k_images": k,
                "mean_image_set_absolute_error_pct": float(np.nanmean(arr)),
                "median_image_set_absolute_error_pct": float(np.nanmedian(arr)),
                "p2_5_pct": float(np.nanpercentile(arr, 2.5)),
                "p97_5_pct": float(np.nanpercentile(arr, 97.5)),
                "share_within_10pct": float(np.nanmean(arr <= 10) * 100),
            })
        all_metrics[arm] = {
            "n_out_of_fold_test_images": n,
            "image_mape_pct": mape(actual, predicted),
            "total_gt": sum(actual),
            "total_predicted": sum(predicted),
            "pooled_signed_error_pct": (sum(predicted) - sum(actual)) / sum(actual) * 100,
            "test_only_regression_predicted_vs_annotated": {
                "slope": float(reg[0]),
                "intercept": float(reg[1]),
                "n": n,
                "interpretation": "descriptive OOF image-level linear fit; not a field-yield calibration",
            },
            "image_set_simulation": {
                "description": "3000 random image subsets without replacement from out-of-fold test predictions; image-set aggregation only, not field blocks",
                "seed": seed,
                "paired_subsets_across_routes": True,
                "by_k": aggregation,
            },
        }
        write_csv(root / f"goji_oof_counts_{arm}.csv", rows)
    return {
        "folds": per_fold_rows,
        "paired_pooled_ap50_difference": ap_decision,
        "out_of_fold": all_metrics,
    }


def tree_key(name: str) -> str:
    parts = name.split("_")
    if parts[0].upper().startswith("FTP"):
        return parts[0]
    if parts[0].lower() == "bingo" and len(parts) >= 3:
        return "_".join(parts[:3])
    return name


def tree_aggregate(rows: list[dict], counts: list[int]) -> dict[str, tuple[int, int]]:
    sums: dict[str, list[int]] = {}
    for row, pred in zip(rows, counts):
        group = tree_key(row["image"])
        sums.setdefault(group, [0, 0])
        sums[group][0] += int(row["gt"])
        sums[group][1] += int(pred)
    return {k: (v[0], v[1]) for k, v in sums.items()}


def bootstrap_tree_diff(whole: dict, tiled: dict, seed: int = 20261223, n_boot: int = 10000):
    trees = sorted(set(whole) & set(tiled))
    if not trees:
        return None
    diff = np.asarray([
        abs(tiled[t][1] - tiled[t][0]) / tiled[t][0] * 100
        - abs(whole[t][1] - whole[t][0]) / whole[t][0] * 100
        for t in trees if whole[t][0] > 0 and tiled[t][0] > 0
    ], dtype=float)
    rng = np.random.default_rng(seed)
    samples = rng.choice(diff, size=(n_boot, len(diff)), replace=True).mean(axis=1)
    return {
        "unit": "CitDet tree group",
        "n_tree_groups": int(len(diff)),
        "mean_tiled_minus_whole_tree_mape_pct": float(diff.mean()),
        "percentile_95_ci": [float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))],
        "bootstrap_repetitions": n_boot,
        "seed": seed,
    }


def citdet_summary(output: Path) -> dict:
    pkg = package_root()
    work = output / "citdet_seed_extension"
    ref = pkg / "reference" / "citdet_seed42"
    result_map = {
        ("whole2048", 42, "val"): ref / "whole2048_val_seed42.json",
        ("whole2048", 42, "test"): ref / "whole2048_test_seed42.json",
        ("tile768", 42, "val"): ref / "tile768_val_seed42.json",
        ("tile768", 42, "test"): ref / "tile768_test_seed42.json",
    }
    for arm in ("whole2048", "tile768"):
        for seed in (123, 2024):
            for part in ("val", "test"):
                result_map[(arm, seed, part)] = work / "results" / f"{arm}_{part}_s{seed}.json"
    detailed = []
    per_arm_seed = {}
    predictions_by_seed = {}
    for arm in ("whole2048", "tile768"):
        for seed in (42, 123, 2024):
            val_rows, val_summary = load_citdet(result_map[(arm, seed, "val")])
            test_rows, test_summary = load_citdet(result_map[(arm, seed, "test")])
            threshold, val_error = fit_threshold(val_rows)
            val_counts = counts_at(val_rows, threshold)
            test_counts = counts_at(test_rows, threshold)
            test_actual = [r["gt"] for r in test_rows]
            test_error = mape(test_actual, test_counts)
            per_arm_seed.setdefault(arm, []).append({
                "seed": seed,
                "validation_threshold": threshold,
                "validation_mape_pct": val_error,
                "test_mape_pct": test_error,
                "pooled_ap50_test": test_summary.get("ap50_pooled", test_summary.get("ap50_pooled", 0)),
                "macro_ap50_test": test_summary.get("ap50_macro", 0),
                "test_n_images": test_summary["n_images"],
                "test_n_gt": test_summary["n_gt"],
            })
            detailed.append({
                "dataset": "CitDet",
                "arm": arm,
                "seed": seed,
                "validation_threshold": threshold,
                "validation_image_mape_pct": val_error,
                "test_image_mape_pct": test_error,
                "test_pooled_ap50": test_summary.get("ap50_pooled"),
                "test_macro_ap50": test_summary.get("ap50_macro"),
                "test_n_images": test_summary["n_images"],
                "test_n_gt": test_summary["n_gt"],
            })
            if seed not in predictions_by_seed:
                predictions_by_seed[seed] = {}
            predictions_by_seed[seed][arm] = tree_aggregate(test_rows, test_counts)
    pooled_results = {}
    for arm, rows in per_arm_seed.items():
        ap_values = [r["pooled_ap50_test"] for r in rows]
        mape_values = [r["test_mape_pct"] for r in rows]
        pooled_results[arm] = {
            "seeds": rows,
            "pooled_ap50_mean": float(np.mean(ap_values)),
            "pooled_ap50_sd": float(np.std(ap_values, ddof=1)),
            "test_image_mape_mean_pct": float(np.mean(mape_values)),
            "test_image_mape_sd_pct": float(np.std(mape_values, ddof=1)),
        }
    tree_boot = {}
    for seed, arms in predictions_by_seed.items():
        if "whole2048" in arms and "tile768" in arms:
            tree_boot[str(seed)] = bootstrap_tree_diff(arms["whole2048"], arms["tile768"])
    return {
        "per_seed_rows": detailed,
        "three_seed_summary": pooled_results,
        "paired_tree_error_bootstrap": tree_boot,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", required=True)
    a = ap.parse_args()
    output = Path(a.output_dir).expanduser().resolve()
    goji = goji_cv_summary(output)
    citdet = citdet_summary(output)
    result = {
        "analysis": "Goji grouped cross-validation and CitDet seed comparison.",
        "goji_grouped_cv": goji,
        "citdet_seed_extension": citdet,
    }
    json_write(output / "analysis_summary.json", result)
    write_csv(output / "citdet_count_transfer_by_arm_seed.csv", citdet["per_seed_rows"])
    write_csv(output / "goji_cv_count_transfer_by_fold.csv", goji["folds"])
    print(f"[SUMMARY] Wrote {output / 'analysis_summary.json'}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as e:
        print(f"[FAIL-STOP][SUMMARY] {type(e).__name__}: {e}", file=sys.stderr)
        raise SystemExit(2)
