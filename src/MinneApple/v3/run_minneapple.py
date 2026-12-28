"""Prepare tiles, train the configured MinneApple arms, and evaluate them."""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def run(command):
    print("+", " ".join(map(str, command)), flush=True)
    subprocess.run(command, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, help="Prepared MinneApple YOLO dataset")
    parser.add_argument("--work", required=True, help="Directory for tiles, checkpoints, and results")
    parser.add_argument(
        "--config",
        default=None,
        help="JSON configuration (default: config.json alongside this script)",
    )
    args = parser.parse_args()

    here = Path(__file__).resolve().parent
    dataset = Path(args.dataset).expanduser().resolve()
    work = Path(args.work).expanduser().resolve()
    config_path = Path(args.config).expanduser().resolve() if args.config else here / "config.json"
    work.mkdir(parents=True, exist_ok=True)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["paths"] = {"dataset": str(dataset), "work": str(work)}
    effective_config = work / "config_effective.json"
    effective_config.write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    if not (dataset / "data.yaml").is_file():
        raise FileNotFoundError(f"Missing {dataset / 'data.yaml'}")
    run([
        sys.executable, str(here / "00_preflight.py"),
        "--dataset", str(dataset),
        "--roster-dir", str(here.parents[2] / "data" / "splits" / "minneapple"),
        "--output", str(work / "input_check.json"),
    ])

    run([
        sys.executable, str(here / "01_dupcheck.py"),
        "--dataset", str(dataset),
        "--max-hamming", str(config.get("dup", {}).get("max_hamming", 6)),
        "--size", str(config.get("dup", {}).get("hash_size", 16)),
        "--out", str(work / "dupcheck.json"),
    ])
    tile_sizes = sorted({int(arm["imgsz"]) for arm in config["arms"] if arm["mode"] == "tile"})
    for tile_size in tile_sizes:
        run([sys.executable, str(here / "02_tiles.py"), "--dataset", str(dataset),
             "--work", str(work), "--tile", str(tile_size),
             "--overlap", str(config["train"]["overlap"])])
    run([sys.executable, str(here / "03_train.py"), "--config", str(effective_config), "--work", str(work)])
    run([sys.executable, str(here / "06_run_audit.py"), "--config", str(effective_config), "--work", str(work)])
    results = work / "results"
    run([sys.executable, str(here / "04_eval.py"), "--config", str(effective_config),
         "--work", str(work), "--out", str(results)])
    run([sys.executable, str(here / "09_same_size.py"), "--results", str(results)])


if __name__ == "__main__":
    main()
