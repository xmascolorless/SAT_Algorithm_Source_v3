"""Train the arms listed in config.json.

Whole-image arms train on the prepared images; tile arms train on the tiles cut by
02_tiles.py. Completed arms with a best checkpoint are skipped.
"""
import argparse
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
    ap.add_argument("--only", default=None, help="train a single arm by name")
    ap.add_argument("--work", default=None, help="override the work directory")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    dataset = Path(cfg["paths"]["dataset"])
    work = Path(args.work or cfg["paths"]["work"])
    runs = work / "runs"
    runs.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO

    for arm in cfg["arms"]:
        if args.only and arm["name"] != args.only:
            continue
        if arm["mode"] == "tile":
            data = work / ("tiles_%d" % arm["imgsz"]) / "data.yaml"
            if not data.exists():
                print("skip %s: %s not found, run 02_tiles.py --tile %d first" % (arm["name"], data, arm["imgsz"]))
                continue
        else:
            data = dataset / "data.yaml"

        n_train = len(read_list(data.parent / "train.txt"))
        epochs = epochs_for(cfg["train"]["steps"], n_train, arm["batch"])
        # Early stopping is disabled by setting patience to the full schedule:
        # a run that stops at epoch 77 of 200 trains on a fraction of the budget
        # and is no longer comparable with an arm that ran to the end.
        patience = cfg["train"].get("patience", "epochs")
        patience = epochs if patience in ("epochs", None) else int(patience)

        for seed in arm["seeds"]:
            name = "%s_s%d" % (arm["name"], seed)
            run_dir = runs / name
            best = runs / name / "weights" / "best.pt"
            if best.exists():
                csv_path = run_dir / "results.csv"
                rows = []
                if csv_path.is_file():
                    import csv as _csv
                    with csv_path.open(encoding="utf-8", newline="") as handle:
                        rows = list(_csv.DictReader(handle))
                if len(rows) >= epochs:
                    print("done already: %s (%d epochs)" % (name, len(rows)))
                    continue
                raise RuntimeError(
                    "Incomplete run detected for %s (%d/%d epochs). "
                    "Use a new work directory before restarting this run."
                    % (name, len(rows), epochs)
                )
            if run_dir.exists() and any(run_dir.iterdir()):
                raise RuntimeError(
                    "Run directory exists without a complete best checkpoint: %s. "
                    "Use a new work directory before restarting this run."
                    % run_dir
                )
            print("training %s: imgsz %d, batch %d, epochs %d, patience %d, n_train %d"
                  % (name, arm["imgsz"], arm["batch"], epochs, patience, n_train))
            model = YOLO(cfg["train"]["weights"])
            model.train(
                data=str(data),
                imgsz=arm["imgsz"],
                batch=arm["batch"],
                epochs=epochs,
                patience=patience,
                seed=seed,
                project=str(runs),
                name=name,
                exist_ok=True,
                workers=4,
                verbose=True,
            )
            csv_path = runs / name / "results.csv"
            if csv_path.exists():
                import csv as _csv
                rows = list(_csv.DictReader(open(csv_path, encoding="utf-8")))
                best_ep = max(rows, key=lambda r: float(r["metrics/mAP50(B)"]))["epoch"]
                print("finished %s: ran %d of %d epochs, best epoch %s"
                      % (name, len(rows), epochs, best_ep))
            else:
                print("finished %s (no results.csv)" % name)


if __name__ == "__main__":
    main()
