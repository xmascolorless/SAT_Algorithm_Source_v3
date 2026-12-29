#!/usr/bin/env python3
"""Rebuild manuscript Figures 2–4 and their numeric plotting inputs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.family": "DejaVu Sans"})


GOJI = Path("paper_reconstruction/results/goji")
CITDET = Path("paper_reconstruction/results/citdet")
OOF = Path("validation/table_a2_reanalysis/input")

INK = "#20262D"
BLUE = "#4C91BA"
CORAL = "#E47B6F"
GRID = "#D8E1E8"


def read_json(root: Path, rel: Path) -> dict[str, Any]:
    path = root / rel
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected an object in {rel}")
    return data


def goji_ap50(root: Path, filename: str) -> float:
    data = read_json(root, GOJI / filename)
    summary = data.get("summary", {})
    if (
        summary.get("part") != "test"
        or summary.get("n_images") != 14
        or summary.get("full", {}).get("n_gt") != 3244
    ):
        raise ValueError(f"Unexpected Goji split/count in {filename}")
    return float(summary["full"]["pooled_ap50"])


def citdet_ap50(root: Path, filename: str) -> float:
    data = read_json(root, CITDET / filename)
    summary = data.get("summary", {})
    if summary.get("part") != "test" or summary.get("n_images") != 63:
        raise ValueError(f"Unexpected CitDet test split/count in {filename}")
    return float(summary["ap50_pooled"])


def write_rows(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_matrix(
    matrix: np.ndarray,
    x_labels: list[str],
    y_labels: list[str],
    output: Path,
    bold_cells: set[tuple[int, int]],
    *,
    x_axis_label: str,
    y_axis_label: str,
    colorbar_label: str,
    vmin: float,
    vmax: float,
    figsize: tuple[float, float],
) -> None:
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("white")
    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    image = ax.imshow(matrix, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(x_labels)), x_labels)
    ax.set_yticks(range(len(y_labels)), y_labels)
    ax.set_xlabel(x_axis_label, color=INK, fontsize=12)
    ax.set_ylabel(y_axis_label, color=INK, fontsize=12)
    ax.tick_params(labelsize=10, colors=INK)
    for spine in ax.spines.values():
        spine.set_color("#30343B")
        spine.set_linewidth(1.1)
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            value = matrix[row, col]
            if np.isfinite(value):
                text_color = "white" if value < 0.48 else "black"
                ax.text(
                    col,
                    row,
                    f"{value:.3f}",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=12,
                    fontweight="bold" if (row, col) in bold_cells else "normal",
                )
    colorbar = fig.colorbar(image, ax=ax, shrink=0.98)
    colorbar.set_label(colorbar_label, color=INK, fontsize=11)
    colorbar.ax.tick_params(colors=INK, labelsize=9)
    fig.savefig(output, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def rebuild_figure2(root: Path, output: Path) -> list[dict[str, Any]]:
    rows = [
        ("whole 640", "direct 640", "G0_direct_close.json", 0, 0),
        ("whole 640", "tiled 768", "G0_uniform_close.json", 0, 3),
        ("whole 768", "direct 768", "A3_direct.json", 1, 1),
        ("whole 768", "tiled 768", "A3_uniform.json", 1, 3),
        ("tiled 768", "direct 768", "A1_direct768.json", 2, 1),
        ("tiled 768", "tiled 768", "A1_uniform.json", 2, 3),
        ("tiled 768", "tiled 1024", "A1_tile1024.json", 2, 4),
        ("tiled 1024", "direct 1024", "T1024_direct1024.json", 3, 2),
        ("tiled 1024", "tiled 1024", "T1024_uniform.json", 3, 4),
    ]
    matrix = np.full((4, 5), np.nan)
    audit: list[dict[str, Any]] = []
    for training, inference, filename, r, c in rows:
        value = goji_ap50(root, filename)
        matrix[r, c] = value
        audit.append(
            {
                "training_regime": training,
                "inference_regime": inference,
                "pooled_ap50": f"{value:.12f}",
                "source_file": (GOJI / filename).as_posix(),
            }
        )
    plot_matrix(
        matrix,
        ["direct\n640", "direct\n768", "direct\n1024", "tiled\n768", "tiled\n1024"],
        ["whole 640", "whole 768", "tiled 768", "tiled 1024"],
        output / "Figure_2.png",
        {(0, 0), (1, 1), (2, 3), (3, 4)},
        x_axis_label="Inference regime",
        y_axis_label="Training regime",
        colorbar_label="pooled AP@0.5",
        vmin=0.2,
        vmax=0.9,
        figsize=(8.3, 5.5),
    )
    write_rows(
        output / "figure_2_rebuild_data.csv",
        ["training_regime", "inference_regime", "pooled_ap50", "source_file"],
        audit,
    )
    return audit


def rebuild_figure3(root: Path, output: Path) -> list[dict[str, Any]]:
    route_specs = [
        ("Whole-image 2048", OOF / "goji_oof_counts_whole2048.csv", BLUE),
        ("Tiled 1024", OOF / "goji_oof_counts_tile1024.csv", CORAL),
    ]
    parsed: list[dict[str, Any]] = []
    seen_names: dict[str, set[str]] = {}
    fig, ax = plt.subplots(figsize=(8.4, 4.8), constrained_layout=True)
    maxima = 0
    for route, rel, color in route_specs:
        with (root / rel).open(encoding="utf-8-sig", newline="") as handle:
            records = list(csv.DictReader(handle))
        names = {row["image"] for row in records}
        if len(records) != 115 or len(names) != 115:
            raise ValueError(f"{route} input must contain 115 unique images.")
        seen_names[route] = names
        values = [(int(r["gt"]), int(r["pred"])) for r in records]
        x = [v[0] for v in values]
        y = [v[1] for v in values]
        maxima = max(maxima, max(x), max(y))
        ax.scatter(x, y, s=34, alpha=0.76, color=color, edgecolors="white",
                   linewidths=0.35, label=route, zorder=3)
        for row in records:
            parsed.append(
                {
                    "route": route,
                    "image": row["image"],
                    "gt": row["gt"],
                    "pred": row["pred"],
                    "fold": row["fold"],
                    "threshold": row["threshold"],
                    "source_file": rel.as_posix(),
                }
            )
    if seen_names[route_specs[0][0]] != seen_names[route_specs[1][0]]:
        raise ValueError("The two Goji OOF routes do not cover the same images.")
    upper = max(900, int(np.ceil(maxima / 50) * 50))
    ax.plot([0, upper], [0, upper], linestyle="--", color="#27384A",
            linewidth=1.5, label="Identity", zorder=2)
    ax.set_xlim(0, upper)
    ax.set_ylim(0, upper)
    ax.set_xlabel("Annotated visible fruit per image")
    ax.set_ylabel("Predicted detections per image")
    ax.set_title("Close-range Goji: five-fold out-of-fold counts (n = 115)")
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(output / "Figure_3.png", dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    write_rows(
        output / "figure_3_rebuild_data.csv",
        ["route", "image", "gt", "pred", "fold", "threshold", "source_file"],
        parsed,
    )
    return parsed


def rebuild_figure4(root: Path, output: Path) -> list[dict[str, Any]]:
    rows = [
        ("whole 640", "direct 640", "EXT_A0_direct.json", 0, 0),
        ("whole 640", "tiled 768", "EXT_A0_tile.json", 0, 1),
        ("tiled 768", "direct 640", "EXT_A1_direct.json", 1, 0),
        ("tiled 768", "tiled 768", "EXT_A1_tile.json", 1, 1),
    ]
    matrix = np.full((2, 2), np.nan)
    audit: list[dict[str, Any]] = []
    for training, inference, filename, r, c in rows:
        value = citdet_ap50(root, filename)
        matrix[r, c] = value
        audit.append(
            {
                "training_regime": training,
                "inference_regime": inference,
                "pooled_ap50": f"{value:.12f}",
                "source_file": (CITDET / filename).as_posix(),
            }
        )
    plot_matrix(
        matrix,
        ["direct 640", "tiled 768"],
        ["whole 640", "tiled 768"],
        output / "Figure_4.png",
        {(0, 0), (1, 1)},
        x_axis_label="Inference",
        y_axis_label="Training",
        colorbar_label="pooled AP@0.5",
        vmin=0.3,
        vmax=0.9,
        figsize=(9.7, 5.5),
    )
    write_rows(
        output / "figure_4_rebuild_data.csv",
        ["training_regime", "inference_regime", "pooled_ap50", "source_file"],
        audit,
    )
    return audit


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    root = args.repo_root.resolve()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    figure2 = rebuild_figure2(root, output)
    figure3 = rebuild_figure3(root, output)
    figure4 = rebuild_figure4(root, output)
    print(f"PASS: Figure 2 rebuilt from {len(figure2)} Goji result summaries.")
    print("PASS: Figure 3 rebuilt from 115 paired OOF image records per route.")
    print(f"PASS: Figure 4 rebuilt from {len(figure4)} CitDet result summaries.")
    print(f"PASS: outputs written to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
