"""Shared, fail-closed checkpoint inspection for resumable fixed-epoch runs."""

from __future__ import annotations

import csv
from pathlib import Path


def classify_checkpoint_state(checkpoint_epoch: int, result_rows: int, expected_epochs: int) -> str:
    """Return resume/complete or reject an ambiguous/incompatible checkpoint.

    Ultralytics checkpoints store a zero-based completed epoch. A run is only
    considered complete when the final planned epoch and all results.csv rows
    are present. Early stopping is disabled in the frozen training protocol.
    """
    if expected_epochs <= 0:
        raise ValueError(f"expected_epochs must be positive, got {expected_epochs}")
    if checkpoint_epoch < -1:
        raise ValueError(f"Invalid checkpoint epoch: {checkpoint_epoch}")
    if checkpoint_epoch < expected_epochs - 1:
        return "resume"
    if checkpoint_epoch == expected_epochs - 1 and result_rows == expected_epochs:
        return "complete"
    if checkpoint_epoch == expected_epochs - 1:
        raise ValueError(
            "The final-epoch checkpoint exists but results.csv does not contain "
            "the full planned epoch count; refusing to guess whether training completed."
        )
    raise ValueError(
        f"Checkpoint epoch {checkpoint_epoch} exceeds frozen final epoch "
        f"{expected_epochs - 1}; use a clean output directory."
    )


def result_row_count(results_csv: Path) -> int:
    if not results_csv.is_file():
        return 0
    with results_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        return sum(1 for _ in csv.DictReader(handle))


def inspect_run_state(run_dir: Path, expected_epochs: int) -> str:
    """Determine whether a run is fresh, resumable, complete, or invalid."""
    weights_dir = run_dir / "weights"
    last_pt = weights_dir / "last.pt"
    best_pt = weights_dir / "best.pt"
    if not last_pt.is_file():
        if best_pt.is_file():
            raise ValueError(
                f"best.pt exists without last.pt in {run_dir}; optimizer state is "
                "unavailable, so this run cannot be resumed or trusted."
            )
        if run_dir.is_dir() and any(path.is_file() for path in run_dir.rglob("*")):
            raise ValueError(
                f"Training artifacts exist without last.pt in {run_dir}; "
                "optimizer state is unavailable, so do not silently restart in place."
            )
        return "fresh"

    import torch

    checkpoint = torch.load(last_pt, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or checkpoint.get("epoch") is None:
        raise ValueError(f"Checkpoint has no epoch field: {last_pt}")
    epoch = int(checkpoint["epoch"])
    rows = result_row_count(run_dir / "results.csv")
    state = classify_checkpoint_state(epoch, rows, expected_epochs)
    if state == "complete" and not best_pt.is_file():
        raise ValueError(f"Final checkpoint is present but best.pt is missing: {run_dir}")
    return state
