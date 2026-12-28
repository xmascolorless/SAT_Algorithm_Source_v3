"""Check that each configured MinneApple run completed its planned epoch count."""
import argparse
import csv
import json
import math
from pathlib import Path

from common import read_list


def epochs_for(steps, n_images, batch, minimum=1):
    per_epoch = max(1, math.ceil(n_images / float(batch)))
    return max(minimum, int(round(steps / float(per_epoch))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--work", default=None)
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    dataset = Path(cfg["paths"]["dataset"])
    work = Path(args.work or cfg["paths"]["work"])
    runs = work / "runs"

    rows, failed, missing = [], 0, 0
    for arm in cfg["arms"]:
        if arm["mode"] == "tile":
            data = work / ("tiles_%d" % arm["imgsz"]) / "data.yaml"
        else:
            data = dataset / "data.yaml"
        list_path = data.parent / "train.txt"
        if not list_path.exists():
            print("SKIP %-10s train list not found: %s" % (arm["name"], list_path))
            continue
        planned = epochs_for(cfg["train"]["steps"], len(read_list(list_path)), arm["batch"])

        for seed in arm["seeds"]:
            name = "%s_s%d" % (arm["name"], seed)
            csv_path = runs / name / "results.csv"
            best = runs / name / "weights" / "best.pt"
            if not csv_path.exists():
                rows.append(("MISSING", name, planned, None, None))
                missing += 1
                continue
            recs = list(csv.DictReader(open(csv_path, encoding="utf-8")))
            ran = len(recs)
            best_ep = int(float(max(recs, key=lambda r: float(r["metrics/mAP50(B)"]))["epoch"]))
            ok = ran >= planned - 1 and best.exists()
            if not ok:
                failed += 1
            rows.append(("PASS" if ok else "FAIL", name, planned, ran, best_ep))

    print("%-8s %-18s %8s %8s %10s" % ("status", "run", "planned", "ran", "best_ep"))
    for status, name, planned, ran, best_ep in rows:
        print("%-8s %-18s %8d %8s %10s" % (status, name, planned,
                                           "n/a" if ran is None else ran,
                                           "n/a" if best_ep is None else best_ep))
    if failed:
        print("\n%d run(s) did not complete the planned schedule; their weights are not "
              "comparable with arms that did. Re-run them before evaluating." % failed)
    if missing:
        print("%d run(s) have no results.csv yet." % missing)
    if not failed and not missing:
        print("\nall runs completed their planned schedule")
    return 1 if (failed or missing) else 0


if __name__ == "__main__":
    raise SystemExit(main())
