from __future__ import annotations
import argparse
import csv
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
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
with args.output.open("w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(out)
print(f"Wrote {len(out)} arm/calibration/k summaries to {args.output}")
