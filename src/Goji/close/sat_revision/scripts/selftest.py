from __future__ import annotations

import tempfile
import sys
from pathlib import Path
import shutil
import json

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from run_nms_benchmark import cpu_greedy_nms, gpu_batched_nms
from run_goji_cv import (
    partitions, prepare_fold_data, validate_dataset_roster, validate_folds,
)
from summarize_outputs import classify_paired_ap_differences
from common_train import classify_checkpoint_state, inspect_run_state


def check(condition: bool, label: str) -> None:
    if not condition:
        raise AssertionError(f"SELFTEST FAIL: {label}")


def run_selftests() -> dict:
    crit = 2.7764451051977987
    whole = classify_paired_ap_differences([0.08, 0.09, 0.10, 0.11, 0.12], 0.02, crit)
    tile = classify_paired_ap_differences([-0.12, -0.11, -0.10, -0.09, -0.08], 0.02, crit)
    margin = classify_paired_ap_differences([-0.001, 0.0, 0.001, 0.0, 0.001], 0.02, crit)
    uncertain = classify_paired_ap_differences([-0.08, -0.03, 0.02, 0.04, 0.09], 0.02, crit)
    check(whole["classification"] == "whole2048_directional", "whole2048 directional branch")
    check(tile["classification"] == "tile1024_directional", "tile1024 directional branch")
    check(
        margin["classification"] ==
        "compatible_with_prespecified_margin_not_formal_equivalence",
        "within-margin non-equivalence wording branch",
    )
    check(uncertain["classification"] == "inconclusive", "inconclusive branch")
    check(
        classify_checkpoint_state(2, 3, 5) == "resume",
        "interrupted checkpoint resumes before frozen final epoch",
    )
    check(
        classify_checkpoint_state(4, 5, 5) == "complete",
        "complete checkpoint requires final epoch and all CSV rows",
    )
    for epoch, rows in ((4, 4), (5, 6)):
        try:
            classify_checkpoint_state(epoch, rows, 5)
        except ValueError:
            pass
        else:
            raise AssertionError("ambiguous/incompatible checkpoint must fail closed")
    with tempfile.TemporaryDirectory(prefix="sat_resume_state_selftest_") as temp:
        run = Path(temp) / "resume_run"
        weights_dir = run / "weights"
        weights_dir.mkdir(parents=True)
        torch.save({"epoch": 2}, weights_dir / "last.pt")
        (run / "results.csv").write_text(
            "epoch,metric\n0,0\n1,0\n2,0\n", encoding="utf-8"
        )
        check(inspect_run_state(run, 5) == "resume", "package-owned partial run is resumable")
        torch.save({"epoch": 4}, weights_dir / "last.pt")
        (weights_dir / "best.pt").write_bytes(b"synthetic-best-marker")
        (run / "results.csv").write_text(
            "epoch,metric\n0,0\n1,0\n2,0\n3,0\n4,0\n", encoding="utf-8"
        )
        check(inspect_run_state(run, 5) == "complete", "full run is recognized as complete")

    with tempfile.TemporaryDirectory(prefix="sat_goji_fold_path_selftest_") as temp:
        root = Path(temp)
        data_root = root / "goji_input"
        (data_root / "images").mkdir(parents=True)
        (data_root / "labels").mkdir(parents=True)
        (data_root / "images" / "synthetic.jpeg").write_bytes(b"synthetic-image")
        (data_root / "labels" / "synthetic.txt").write_text(
            "0 0.5 0.5 0.1 0.1\n", encoding="utf-8"
        )
        work_root = root / "return" / "goji_cv"
        stage = prepare_fold_data(
            data_root, work_root, 1,
            {"train": ["synthetic"], "val": [], "test": []},
        )
        expected_fold = work_root / "fold_01"
        check(stage == expected_fold / "dataset",
              "Goji fold dataset is under the same fold_work used by runner")
        check((expected_fold / "dataset_inputs_manifest.json").is_file(),
              "Goji dataset manifest is at the runner's expected path")
        check((expected_fold / "fold_split.json").is_file(),
              "Goji fold split is at the runner's expected path")
        check((stage / "close" / "images" / "train" / "synthetic.jpeg").is_file(),
              "raw Goji staging preserves a supported non-JPG image extension")
        check(
            not (work_root / "goji_cv" / "fold_01" /
                 "dataset_inputs_manifest.json").exists(),
            "Goji fold manifest is not written under a duplicate goji_cv directory",
        )

    with tempfile.TemporaryDirectory(prefix="sat_goji_fold_validation_selftest_") as temp:
        root = Path(temp)
        pkg_root = Path(__file__).resolve().parents[1]
        expected_root = pkg_root / "expected"
        split_root = root / "dataset" / "splits"
        split_root.mkdir(parents=True)
        shutil.copyfile(
            expected_root / "dataset_split_by_class.json",
            split_root / "dataset_split_by_class.json",
        )
        shutil.copyfile(
            expected_root / "near_dup_clusters.json",
            split_root / "near_dup_clusters.json",
        )
        raw_root = root / "dataset"
        images_root = raw_root / "images"
        labels_root = raw_root / "labels"
        images_root.mkdir(parents=True)
        labels_root.mkdir(parents=True)
        split_doc = json.loads(
            (expected_root / "dataset_split_by_class.json").read_text(encoding="utf-8")
        )
        for cls in ("close", "wide"):
            for part in ("train", "val", "test"):
                for stem in split_doc[cls][part]["images"]:
                    (images_root / f"{stem}.jpg").write_bytes(b"synthetic-image")
                    (labels_root / f"{stem}.txt").write_text(
                        "0 0.5 0.5 0.1 0.1\n", encoding="utf-8"
                    )
        plan, close_images = validate_folds(
            raw_root, expected_root / "folds_goji_close_v1.json"
        )
        roster_summary = validate_dataset_roster(
            raw_root, expected_root / "dataset_split_by_class.json"
        )
        check(len(close_images) == 115, "frozen close roster has 115 images")
        check(len(plan["folds"]) == 5, "validator accepts the five frozen folds")
        check(
            roster_summary == {"layout": "raw", "image_label_pairs": 160},
            "data-roster check accepts the exact raw dataset pairs",
        )

        prepared_root = root / "prepared_dataset"
        split_copy = json.loads(
            (expected_root / "dataset_split_by_class.json").read_text(encoding="utf-8")
        )
        (prepared_root / "splits").mkdir(parents=True)
        shutil.copyfile(
            expected_root / "dataset_split_by_class.json",
            prepared_root / "splits" / "dataset_split_by_class.json",
        )
        shutil.copyfile(
            expected_root / "near_dup_clusters.json",
            prepared_root / "splits" / "near_dup_clusters.json",
        )
        (prepared_root / "split.json").write_text(
            json.dumps(split_copy, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        for cls in ("close", "wide"):
            for part in ("train", "val", "test"):
                image_dir = prepared_root / cls / "images" / part
                label_dir = prepared_root / cls / "labels" / part
                image_dir.mkdir(parents=True, exist_ok=True)
                label_dir.mkdir(parents=True, exist_ok=True)
                for stem in split_copy[cls][part]["images"]:
                    extension = (
                        ".jpeg"
                        if cls == "close" and part == "val"
                        and stem == split_copy[cls][part]["images"][0]
                        else ".jpg"
                    )
                    (image_dir / f"{stem}{extension}").write_bytes(
                        f"synthetic-image:{cls}:{part}:{stem}".encode("utf-8")
                    )
                    (label_dir / f"{stem}.txt").write_text(
                        "0 0.5 0.5 0.1 0.1\n", encoding="utf-8"
                    )
        prepared_plan, prepared_close = validate_folds(
            prepared_root, expected_root / "folds_goji_close_v1.json"
        )
        prepared_summary = validate_dataset_roster(
            prepared_root, expected_root / "dataset_split_by_class.json"
        )
        check(len(prepared_close) == 115, "prepared layout keeps the 115-image close roster")
        check(len(prepared_plan["folds"]) == 5, "prepared layout accepts the frozen five folds")
        check(
            prepared_summary == {"layout": "prepared", "image_label_pairs": 160},
            "data-roster check accepts all 160 prepared image/label pairs",
        )
        prepared_work = root / "prepared_return" / "goji_cv"
        fold_one_parts = partitions(prepared_plan, 0)
        prepared_stage = prepare_fold_data(
            prepared_root, prepared_work, 1, fold_one_parts
        )
        for part, names in fold_one_parts.items():
            image_dir = prepared_stage / "close" / "images" / part
            label_dir = prepared_stage / "close" / "labels" / part
            staged_image_stems = {path.stem for path in image_dir.iterdir() if path.is_file()}
            staged_label_stems = {path.stem for path in label_dir.iterdir() if path.is_file()}
            check(
                staged_image_stems == set(names) and staged_label_stems == set(names),
                f"prepared fold 1 {part} stages exactly the frozen image/label roster",
            )
        check(
            (prepared_stage / "close" / "images" / "train"
             / f"{split_copy['close']['val']['images'][0]}.jpeg").is_file()
            or any(
                path.name == f"{split_copy['close']['val']['images'][0]}.jpeg"
                for path in (prepared_stage / "close" / "images").rglob("*")
                if path.is_file()
            ),
            "prepared fold staging preserves source image extensions across splits",
        )

    candidates = torch.tensor([
        [0, 0, 10, 10, 0.90, 0, 0],
        [1, 1, 9, 9, 0.80, 0, 1],
        [20, 20, 25, 25, 0.70, 0, 2],
        [30, 30, 35, 35, 0.65, 0, 3],
    ], dtype=torch.float32)
    cpu_keep = set(cpu_greedy_nms(candidates, 0.45, 5000))
    gpu_keep = set(gpu_batched_nms(candidates, 0.45, 5000))
    check(cpu_keep == {0, 2, 3}, "CPU single-class greedy NMS expected set")
    check(gpu_keep == cpu_keep, "CPU/GPU NMS same-candidate synthetic equality")

    return {
        "status": "PASS",
        "criteria_branches": [
            whole["classification"], tile["classification"],
            margin["classification"], uncertain["classification"],
        ],
        "checkpoint_states": ["resume", "complete", "fail_closed"],
        "goji_fold_staging": "PASS",
        "goji_fold_plan_validation": "PASS",
        "goji_dataset_roster_validation": "PASS",
        "goji_prepared_layout_fold_staging": "PASS",
        "synthetic_nms": {
            "cpu_kept": sorted(cpu_keep),
            "gpu_kept": sorted(gpu_keep),
            "same_set": cpu_keep == gpu_keep,
        },
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run_selftests(), ensure_ascii=False, indent=2))
