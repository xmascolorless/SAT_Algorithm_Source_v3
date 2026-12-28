#!/usr/bin/env python3
"""Rebuild the manuscript's six figure assets from this repository."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("paper_reconstruction/output"),
        help="Directory for the six figures and plotting-input CSVs.",
    )
    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    output = args.output_dir if args.output_dir.is_absolute() else repo_root / args.output_dir
    output.mkdir(parents=True, exist_ok=True)

    for script_name in ("rebuild_figures_2_4.py", "rebuild_figures_5_6.py"):
        subprocess.run(
            [
                sys.executable,
                str(repo_root / "paper_reconstruction" / script_name),
                "--repo-root",
                str(repo_root),
                "--output-dir",
                str(output),
            ],
            cwd=repo_root,
            check=True,
        )

    figure1 = repo_root / "paper_reconstruction" / "assets" / "Figure_1.png"
    if not figure1.is_file():
        raise FileNotFoundError(figure1)
    shutil.copyfile(figure1, output / "Figure_1.png")

    expected = [output / f"Figure_{number}.png" for number in range(1, 7)]
    missing = [str(path) for path in expected if not path.is_file() or path.stat().st_size == 0]
    if missing:
        raise FileNotFoundError(f"Missing/empty figure outputs: {missing}")
    print("PASS: all six Figure_1.png–Figure_6.png files are present.")
    print("PASS: Figures 2–6 were regenerated from the released result inputs.")
    print("NOTE: Figure 1 is the fixed manuscript asset in paper_reconstruction/assets.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
