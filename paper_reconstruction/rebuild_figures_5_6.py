#!/usr/bin/env python3
"""Rebuild the revised manuscript's Figures 5 and 6 from archived JSON outputs.

This script performs no training or inference. It reads the checked result files
from the public SAT source repository and writes publication-ready PNGs plus a
small data audit table.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


GOJI_RESULTS = Path("paper_reconstruction/results/goji")
MINNEAPPLE_RESULTS = Path("paper_reconstruction/results/minneapple")

BLUE = "#245B85"
RED = "#C4493A"
GRID = "#D9DEE3"
TEXT = "#20262D"


def read_json(repo_root: Path, relative_path: Path) -> dict[str, Any]:
    path = repo_root / relative_path
    if not path.is_file():
        raise FileNotFoundError(f"Required archived result is missing: {relative_path}")
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {relative_path}")
    return value


def goji_summary(repo_root: Path, filename: str) -> tuple[dict[str, Any], str]:
    relative = GOJI_RESULTS / filename
    data = read_json(repo_root, relative)
    summary = data.get("summary")
    if not isinstance(summary, dict):
        raise ValueError(f"Missing summary object in {relative}")
    if summary.get("part") != "test" or summary.get("n_images") != 14:
        raise ValueError(f"Unexpected Goji split/sample count in {relative}")
    if summary.get("full", {}).get("n_gt") != 3244:
        raise ValueError(f"Unexpected Goji annotation count in {relative}")
    return summary, relative.as_posix()


def mean_sd(values: list[float]) -> tuple[float, float]:
    if len(values) < 2:
        raise ValueError("At least two seed values are required for mean ± SD.")
    return statistics.mean(values), statistics.stdev(values)


def goji_points(repo_root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    whole_image_specs = [
        (640, "G0_direct_close.json"),
        (768, "A0_direct768.json"),
        (1024, "A0_direct1024.json"),
        (1280, "A0_direct1280.json"),
        (2048, "A0_direct2048.json"),
    ]
    whole_image: list[dict[str, Any]] = []
    for size, filename in whole_image_specs:
        summary, source = goji_summary(repo_root, filename)
        if summary.get("mode") != "direct" or summary.get("imgsz") != size:
            raise ValueError(f"Unexpected whole-image configuration in {source}")
        whole_image.append(
            {
                "route": "Whole-image",
                "configuration_px": size,
                "input_mpx": size * size / 1_000_000,
                "ap50_mean": float(summary["full"]["pooled_ap50"]),
                "ap50_sd": 0.0,
                "n_seeds": 1,
                "source_files": source,
            }
        )

    tiled_768_summary, tiled_768_source = goji_summary(repo_root, "A1_uniform.json")
    if tiled_768_summary.get("mode") != "uniform" or tiled_768_summary.get("tile_size") != 768:
        raise ValueError("A1_uniform.json is not the expected tiled-768 test result.")
    tiled_768_crops = float(tiled_768_summary["slices_mean"])
    tiled_768 = {
        "route": "Tiled",
        "configuration_px": 768,
        "input_mpx": tiled_768_crops * 768 * 768 / 1_000_000,
        "ap50_mean": float(tiled_768_summary["full"]["pooled_ap50"]),
        "ap50_sd": 0.0,
        "n_seeds": 1,
        "source_files": tiled_768_source,
    }

    tiled_1024_files = [
        "T1024_b4.json",
        "T1024_b4_s123.json",
        "T1024_b4_s2024.json",
    ]
    tiled_1024_summaries = [goji_summary(repo_root, name) for name in tiled_1024_files]
    tiled_1024_values = [float(item[0]["full"]["pooled_ap50"]) for item in tiled_1024_summaries]
    tiled_1024_mean, tiled_1024_sd = mean_sd(tiled_1024_values)
    tiled_1024_first = tiled_1024_summaries[0][0]
    if any(
        item.get("mode") != "uniform"
        or item.get("tile_size") != 1024
        or item.get("slices_mean") != 35
        for item, _ in tiled_1024_summaries
    ):
        raise ValueError("The tiled-1024 seed files do not share the expected configuration.")
    tiled_1024 = {
        "route": "Tiled",
        "configuration_px": 1024,
        "input_mpx": 35 * 1024 * 1024 / 1_000_000,
        "ap50_mean": tiled_1024_mean,
        "ap50_sd": tiled_1024_sd,
        "n_seeds": 3,
        "source_files": ";".join(source for _, source in tiled_1024_summaries),
    }

    whole_2048_files = [
        "A0_direct2048.json",
        "A0_direct2048_s123.json",
        "A0_direct2048_s2024.json",
    ]
    whole_2048_summaries = [goji_summary(repo_root, name) for name in whole_2048_files]
    whole_2048_values = [float(item[0]["full"]["pooled_ap50"]) for item in whole_2048_summaries]
    whole_2048_mean, whole_2048_sd = mean_sd(whole_2048_values)
    whole_2048 = {
        "route": "Whole-image",
        "configuration_px": 2048,
        "input_mpx": 2048 * 2048 / 1_000_000,
        "ap50_mean": whole_2048_mean,
        "ap50_sd": whole_2048_sd,
        "n_seeds": 3,
        "source_files": ";".join(source for _, source in whole_2048_summaries),
    }
    return whole_image + [tiled_768, tiled_1024], [whole_2048, tiled_1024]


def minneapple_points(repo_root: Path) -> list[dict[str, Any]]:
    arms = [
        ("whole640", "whole"),
        ("whole1024", "whole"),
        ("whole1280", "whole"),
        ("whole1536", "whole"),
        ("whole2048", "whole"),
        ("tile768", "tile"),
    ]
    seeds = [42, 123, 2024]
    rows: list[dict[str, Any]] = []
    for arm, mode in arms:
        files = [f"{arm}_s{seed}.json" for seed in seeds]
        entries: list[tuple[dict[str, Any], str]] = []
        for filename in files:
            relative = MINNEAPPLE_RESULTS / filename
            data = read_json(repo_root, relative)
            if data.get("mode") != mode or data.get("n_test") != 331:
                raise ValueError(f"Unexpected MinneApple test configuration in {relative}")
            entries.append((data, relative.as_posix()))
        input_sizes = {float(data["object_px_at_input"]) for data, _ in entries}
        if len(input_sizes) != 1:
            raise ValueError(f"Seed files disagree on input object size for {arm}")
        values = [float(data["ap50_test"]) for data, _ in entries]
        ap_mean, ap_sd = mean_sd(values)
        rows.append(
            {
                "route": "Whole-image" if mode == "whole" else "Tiled",
                "arm": arm,
                "object_edge_px": input_sizes.pop(),
                "ap50_mean": ap_mean,
                "ap50_sd": ap_sd,
                "n_seeds": 3,
                "source_files": ";".join(source for _, source in entries),
            }
        )
    return rows


def style_axes(ax: Any) -> None:
    ax.grid(True, color=GRID, linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=TEXT, labelsize=9)
    for spine in ax.spines.values():
        spine.set_color("#77818A")
        spine.set_linewidth(0.8)


def plot_figure5(
    panel_a: list[dict[str, Any]],
    panel_b: list[dict[str, Any]],
    output_path: Path,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.labelcolor": TEXT,
            "text.color": TEXT,
            "axes.titleweight": "bold",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.8), constrained_layout=True)
    whole = [row for row in panel_a if row["route"] == "Whole-image"]
    tiled = [row for row in panel_a if row["route"] == "Tiled"]

    ax = axes[0]
    ax.scatter(
        [r["input_mpx"] for r in whole],
        [r["ap50_mean"] for r in whole],
        color=BLUE,
        marker="o",
        s=38,
        label="Whole-image configurations",
        zorder=3,
    )
    for row in whole:
        ax.annotate(
            str(row["configuration_px"]),
            (row["input_mpx"], row["ap50_mean"]),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            color=BLUE,
            fontsize=8,
        )
    for row in tiled:
        ax.errorbar(
            row["input_mpx"],
            row["ap50_mean"],
            yerr=row["ap50_sd"] if row["n_seeds"] > 1 else None,
            fmt="s",
            color=RED,
            ecolor=RED,
            markersize=6,
            capsize=3,
            elinewidth=1.2,
            linestyle="none",
            label=(
                "Tiled configurations"
                if row is tiled[0]
                else "_nolegend_"
            ),
            zorder=4,
        )
        ax.annotate(
            str(row["configuration_px"]),
            (row["input_mpx"], row["ap50_mean"]),
            xytext=(5, 2),
            textcoords="offset points",
            ha="left",
            color=RED,
            fontsize=8,
        )
    ax.set_xscale("log")
    ax.set_xlim(0.28, 60)
    ax.set_ylim(0.58, 0.91)
    ax.set_title("A. Separate configurations")
    ax.set_xlabel("Network-input tensor pixels per source image (M; log scale)")
    ax.set_ylabel("Pooled AP@0.5")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    style_axes(ax)

    ax = axes[1]
    for row in panel_b:
        color = BLUE if row["route"] == "Whole-image" else RED
        marker = "o" if row["route"] == "Whole-image" else "s"
        ax.errorbar(
            row["input_mpx"],
            row["ap50_mean"],
            yerr=row["ap50_sd"],
            fmt=marker,
            color=color,
            ecolor=color,
            markersize=6,
            capsize=4,
            elinewidth=1.3,
            linestyle="none",
            label=f"{row['route']} {row['configuration_px']}",
            zorder=4,
        )
    ax.set_xscale("log")
    ax.set_xlim(2.2, 60)
    ax.set_ylim(0.83, 0.885)
    x_positions = [row["input_mpx"] for row in panel_b]
    ax.set_xticks(x_positions, [f"{x:.2f}" for x in x_positions])
    ax.minorticks_off()
    ax.set_title("B. Nominal-budget test comparison")
    ax.set_xlabel("Network-input tensor pixels per source image (M; log scale)")
    ax.set_ylabel("Pooled AP@0.5")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    style_axes(ax)
    fig.suptitle("Resolution and budget-matched route comparison", fontsize=12, fontweight="bold")
    fig.savefig(output_path, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def plot_figure6(points: list[dict[str, Any]], output_path: Path) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.labelcolor": TEXT,
            "text.color": TEXT,
            "axes.titleweight": "bold",
        }
    )
    fig, ax = plt.subplots(figsize=(8.6, 4.8), constrained_layout=True)
    whole = [row for row in points if row["route"] == "Whole-image"]
    tiled = next(row for row in points if row["route"] == "Tiled")
    ax.fill_between(
        [5, 52],
        tiled["ap50_mean"] - tiled["ap50_sd"],
        tiled["ap50_mean"] + tiled["ap50_sd"],
        color=RED,
        alpha=0.12,
        linewidth=0,
        label="_nolegend_",
        zorder=1,
    )
    ax.axhline(
        tiled["ap50_mean"],
        color=RED,
        linewidth=2,
        label="Tiled 768 (mean ± SD; 3 seeds)",
        zorder=2,
    )
    ax.errorbar(
        [row["object_edge_px"] for row in whole],
        [row["ap50_mean"] for row in whole],
        yerr=[row["ap50_sd"] for row in whole],
        fmt="o",
        color=BLUE,
        ecolor=BLUE,
        markersize=6,
        capsize=3,
        elinewidth=1.2,
        linestyle="none",
        label="Whole-image configurations (mean ± SD; 3 seeds)",
        zorder=3,
    )
    ax.set_xlim(5, 52)
    ax.set_ylim(0.66, 0.84)
    ax.set_xlabel("Median annotated box short edge at network input (px)")
    ax.set_ylabel("Pooled AP@0.5")
    ax.set_title("MinneApple test performance by input object size", fontsize=12, fontweight="bold")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    style_axes(ax)
    fig.savefig(output_path, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def write_audit_csv(
    path: Path,
    figure5_rows: list[dict[str, Any]],
    figure6_rows: list[dict[str, Any]],
) -> None:
    fieldnames = [
        "figure",
        "route",
        "configuration_or_arm",
        "x_value",
        "x_unit",
        "ap50_mean",
        "ap50_sd",
        "n_seeds",
        "source_files",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in figure5_rows:
            writer.writerow(
                {
                    "figure": "Figure 5",
                    "route": row["route"],
                    "configuration_or_arm": row["configuration_px"],
                    "x_value": f"{row['input_mpx']:.8f}",
                    "x_unit": "M network-input pixels per source image",
                    "ap50_mean": f"{row['ap50_mean']:.12f}",
                    "ap50_sd": f"{row['ap50_sd']:.12f}",
                    "n_seeds": row["n_seeds"],
                    "source_files": row["source_files"],
                }
            )
        for row in figure6_rows:
            writer.writerow(
                {
                    "figure": "Figure 6",
                    "route": row["route"],
                    "configuration_or_arm": row["arm"],
                    "x_value": f"{row['object_edge_px']:.6f}",
                    "x_unit": "median annotated box short edge (px)",
                    "ap50_mean": f"{row['ap50_mean']:.12f}",
                    "ap50_sd": f"{row['ap50_sd']:.12f}",
                    "n_seeds": row["n_seeds"],
                    "source_files": row["source_files"],
                }
            )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        required=True,
        type=Path,
        help="Path to the root of the SAT_Algorithm_Source checkout.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="Directory for Figure_5.png, Figure_6.png and the audit CSV.",
    )
    args = parser.parse_args()
    repo_root = args.repo_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    figure5_a, figure5_b = goji_points(repo_root)
    figure6 = minneapple_points(repo_root)
    plot_figure5(figure5_a, figure5_b, output_dir / "Figure_5.png")
    plot_figure6(figure6, output_dir / "Figure_6.png")
    write_audit_csv(
        output_dir / "figure_5_6_rebuild_data.csv",
        figure5_a + figure5_b,
        figure6,
    )

    print(f"PASS: Figure 5 rebuilt from {len(figure5_a) + len(figure5_b)} configuration summaries.")
    print(f"PASS: Figure 6 rebuilt from {len(figure6)} arms × 3 seeds = {len(figure6) * 3} result files.")
    print("PASS: both figures use unconnected whole-image configuration markers.")
    print(f"PASS: outputs written to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
