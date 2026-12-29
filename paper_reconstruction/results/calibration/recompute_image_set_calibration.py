from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
CAL_DIR = HERE
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--output",
    type=Path,
    default=HERE / "independent_reaggregation.csv",
    help="CSV output path (defaults to the archived summary location).",
)
args = parser.parse_args()
with (HERE / "oof_counts_raw_and_validation_calibrated.csv").open(encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))
with (HERE / "paired_subset_draws.csv").open(encoding="utf-8-sig") as f:
    draw_rows = list(csv.DictReader(f))
draws = {}
for row in draw_rows:
    draws.setdefault(int(row["k"]), []).append(row["images"].split(";"))
out = []
for arm in sorted({r["arm"] for r in rows}):
    pool = [r for r in rows if r["arm"] == arm]
    lookup = {r["image"]: r for r in pool}
    for state, pred_key in [
        ("uncalibrated", "raw_pred"),
        ("validation_calibrated", "calibrated_pred"),
    ]:
        for k, sets in sorted(draws.items()):
            signed = []
            for images in sets:
                gt = sum(float(lookup[x]["gt"]) for x in images)
                pred = sum(float(lookup[x][pred_key]) for x in images)
                signed.append((pred - gt) / gt * 100)
            signed = np.asarray(signed)
            absolute = np.abs(signed)
            out.append({
                "arm": arm,
                "calibration": state,
                "k": k,
                "mean_mape_pct": round(float(absolute.mean()), 8),
                "mean_signed_bias_pct": round(float(signed.mean()), 8),
                "sd_signed_bias_pct": round(float(signed.std(ddof=1)), 8),
                "absolute_error_p2_5_pct": round(float(np.percentile(absolute, 2.5)), 8),
                "absolute_error_p97_5_pct": round(float(np.percentile(absolute, 97.5)), 8),
                "within_abs_10_pct": round(float(np.mean(absolute <= 10) * 100), 8),
            })
fields = list(out[0])
args.output.parent.mkdir(parents=True, exist_ok=True)
with args.output.open("w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
    w.writeheader()
    w.writerows(out)

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

summary_rows: dict[str, dict[str, object]] = {}
for arm in sorted({r["arm"] for r in rows}):
    pool = [r for r in rows if r["arm"] == arm]
    raw_mape = float(
        np.mean(
            [
                abs(float(r["raw_pred"]) - float(r["gt"])) / float(r["gt"]) * 100
                for r in pool
                if float(r["gt"]) > 0
            ]
        )
    )
    calibrated_mape = float(
        np.mean(
            [
                abs(float(r["calibrated_pred"]) - float(r["gt"]))
                / float(r["gt"])
                * 100
                for r in pool
                if float(r["gt"]) > 0
            ]
        )
    )
    arm_subsets = {
        f"{row['calibration']}_k{row['k']}": row
        for row in out
        if row["arm"] == arm
    }
    summary_rows[arm] = {
        "per_image_mape_uncalibrated_pct": raw_mape,
        "per_image_mape_validation_calibrated_pct": calibrated_mape,
        "subset_summaries": arm_subsets,
    }

expected = {(arm, calibration, k) for arm in ("whole2048", "tile1024")
            for calibration in ("uncalibrated", "validation_calibrated")
            for k in (4, 8, 10)}
observed = {(row["arm"], row["calibration"], row["k"]) for row in out}
if expected != observed:
    raise RuntimeError(f"expected 12 arm/calibration/k outputs; got {len(observed)}")
if any(len(sets) != 3000 for sets in draws.values()):
    raise RuntimeError("each requested subset size must contain 3000 frozen draws")
if any(len([r for r in rows if r["arm"] == arm]) != 115 for arm in ("whole2048", "tile1024")):
    raise RuntimeError("each route must contain 115 out-of-fold images")

files_for_hash = [
    CAL_DIR / "analysis_contract.json",
    CAL_DIR / "fold_validation_calibration_factors.csv",
    CAL_DIR / "oof_counts_raw_and_validation_calibrated.csv",
    CAL_DIR / "paired_subset_draws.csv",
]
summary = {
    "training_and_inference_code_commit": "773e7262b12de8fe52e31482f08405107be14a83",
    "pool_size": 115,
    "draws_per_k": 3000,
    "k_values": [4, 8, 10],
    "seed": 20261223,
    "resampling_unit": "Image subsets; the draws overlap and are not independent field samples.",
    "rows": summary_rows,
    "input_sha256": {path.name: sha256(path) for path in files_for_hash},
}
summary_path = CAL_DIR / "summary.json"
summary_path.write_text(
    json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
)
print(f"PASS: wrote {len(out)} arm/calibration/k summaries to {args.output}")
print(f"PASS: wrote fold-calibration and subset summary to {summary_path}")
