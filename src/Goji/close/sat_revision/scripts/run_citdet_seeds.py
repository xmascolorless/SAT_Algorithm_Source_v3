from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

from common import (
    completion_signature, json_read, json_write, mark_completed, package_root, run_checked,
    sha256, completed, tree_manifest, write_or_check_json, ensure_initial_weights
)


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if src.stat().st_size == dst.stat().st_size and sha256(src) == sha256(dst):
            return
        raise ValueError(f"输出目录内已有不同文件，拒绝覆盖：{dst}")
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def stage_citdet(source: Path, work: Path) -> None:
    split = json_read(source / "split.json")
    for part in ("train", "val", "test"):
        names = split["split"][part]
        expected_images, expected_labels = set(), set()
        for name in names:
            images = [p for p in (source / "dataset" / "images" / part).glob(name + ".*")
                      if p.suffix.lower() in IMG_EXTS]
            if len(images) != 1:
                raise ValueError(f"CitDet {part}/{name} 应恰有一张图像，找到 {len(images)}")
            label = source / "dataset" / "labels" / part / (name + ".txt")
            if not label.is_file():
                raise FileNotFoundError(label)
            link_or_copy(images[0], work / "dataset" / "images" / part / images[0].name)
            link_or_copy(label, work / "dataset" / "labels" / part / label.name)
            expected_images.add(images[0].name)
            expected_labels.add(label.name)
        actual_images = {p.name for p in (work / "dataset" / "images" / part).glob("*") if p.is_file()}
        actual_labels = {p.name for p in (work / "dataset" / "labels" / part).glob("*") if p.is_file()}
        if actual_images != expected_images or actual_labels != expected_labels:
            raise ValueError(
                f"CitDet {part} staged file inventory differs from the frozen split; "
                f"image missing={sorted(expected_images-actual_images)[:4]}, "
                f"image extra={sorted(actual_images-expected_images)[:4]}, "
                f"label missing={sorted(expected_labels-actual_labels)[:4]}, "
                f"label extra={sorted(actual_labels-expected_labels)[:4]}"
            )
    target_split = work / "split.json"
    if target_split.exists() and target_split.read_bytes() != (source / "split.json").read_bytes():
        raise ValueError("输出 CitDet split 已存在但不等于输入冻结 split")
    if not target_split.exists():
        shutil.copy2(source / "split.json", target_split)
    data_yaml = work / "dataset" / "data.yaml"
    expected = f"path: {work / 'dataset'}\ntrain: images/train\nval: images/val\nnames:\n  0: fruit\n"
    if data_yaml.exists() and data_yaml.read_text(encoding="utf-8") != expected:
        raise ValueError("已有 CitDet data.yaml 路径与当前 workdir 不一致")
    if not data_yaml.exists():
        data_yaml.write_text(expected, encoding="utf-8")


def run_cli(pkg: Path, work: Path, command: list[str], log: Path, check=True):
    script = pkg / "src" / "citdet.py"
    args = [sys.executable, str(script), *command, "--work", str(work)]
    run_checked(args, pkg, log)


def parse_train_plan(log_path: Path) -> dict:
    txt = log_path.read_text(encoding="utf-8", errors="replace")
    for line in txt.splitlines():
        if line.strip().startswith("plan: "):
            import json
            return json.loads(line.strip()[6:])
    raise ValueError(f"训练 dry-run 未写出 plan：{log_path}")


def verify_training_run(run_dir: Path, *, imgsz: int, epochs: int, batch: int, seed: int) -> dict:
    import csv
    import yaml

    args_path, results_path = run_dir / "args.yaml", run_dir / "results.csv"
    if not args_path.is_file() or not results_path.is_file():
        raise FileNotFoundError(f"CitDet 训练记录缺 args.yaml 或 results.csv：{run_dir}")
    args = yaml.safe_load(args_path.read_text(encoding="utf-8"))
    expected = {"imgsz": imgsz, "epochs": epochs, "batch": batch, "seed": seed, "patience": 0}
    mismatches = {key: (args.get(key), value) for key, value in expected.items()
                  if int(args.get(key, -1)) != int(value)}
    if mismatches:
        raise ValueError(f"CitDet args.yaml 与冻结训练计划不符：{mismatches}；文件={args_path}")
    with results_path.open("r", encoding="utf-8-sig", newline="") as handle:
        result_rows = sum(1 for _ in csv.DictReader(handle))
    if result_rows != epochs:
        raise ValueError(
            f"CitDet 训练结果行数与固定轮数不符：results.csv={result_rows}，预期={epochs}"
        )
    return {
        "args_yaml": {"path": str(args_path), "sha256": sha256(args_path)},
        "results_csv": {"path": str(results_path), "sha256": sha256(results_path)},
        "verified_args": {key: args.get(key) for key in expected},
        "completed_epoch_rows": result_rows,
    }


def run_eval(pkg: Path, work: Path, weights: Path, mode: str, imgsz: int, tile: int,
             part: str, tag: str, split: Path, data_manifest: Path, out: Path, log_dir: Path):
    marker = out.with_suffix(".complete.json")
    sig = completion_signature(
        pkg,
        [weights, split, data_manifest, pkg / "analysis_parameters.json"],
        {"dataset": "CitDet tree-grouped", "mode": mode, "imgsz": imgsz, "tile": tile,
         "part": part, "conf": 0.001, "iou": 0.45, "max_det": 5000, "tag": tag}
    )
    if completed(marker, sig, [out]):
        return
    command = ["eval", "--weights", str(weights), "--mode", mode, "--imgsz", str(imgsz),
               "--tile", str(tile), "--part", part, "--conf", "0.001",
               "--max-det", "5000", "--tag", tag]
    run_cli(pkg, work, command, log_dir / f"{tag}.log")
    if not out.is_file():
        raise FileNotFoundError(f"CitDet eval 未生成结果：{out}")
    mark_completed(marker, sig, [out], {"weights_sha256": sha256(weights), "part": part})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--citdet-work", required=True, help="既有 tree-grouped CitDet 工作目录")
    ap.add_argument("--output-dir", required=True)
    a = ap.parse_args()
    pkg = package_root()
    src = Path(a.citdet_work).expanduser().resolve()
    output = Path(a.output_dir).expanduser().resolve()
    work = output / "citdet_seed_extension"
    log_dir = work / "logs"
    result_dir = work / "results"
    log_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    stage_citdet(src, work)
    split = work / "split.json"
    data_manifest = work / "citdet_dataset_inputs_manifest.json"
    write_or_check_json(
        data_manifest,
        tree_manifest(work / "dataset", include_top_dirs={"images", "labels"}),
        "CitDet tree-grouped 图片/标签输入哈希清单",
    )
    base_model = ensure_initial_weights(output / "assets" / "yolov8n.pt")

    # Freeze positive tiles once using the original seed-42 sampling. Both new
    # tile-route seeds reuse this same cached tile set; model/training RNG varies.
    tile_root = work / "tiles_768"
    tile_cache_marker = tile_root / "cache_signature.json"
    tile_source_settings = {
        "task": "CitDet seed-42 768px positive tile cache",
        "tile_size": 768,
        "overlap": 0.25,
        "train_positive_tiles_per_image": 4,
        "validation_positive_tiles_per_image": 2,
        "sampling_seed": 42,
    }
    tile_source_signature = completion_signature(
        pkg, [split, data_manifest, pkg / "src" / "citdet.py"], tile_source_settings
    )
    if tile_cache_marker.is_file():
        cache_state = json_read(tile_cache_marker)
        if cache_state.get("source_signature") != tile_source_signature:
            raise ValueError(
                "CitDet tile cache 签名与当前数据/脚本/协议不符；请用新输出目录，不要覆盖旧缓存"
            )
        if cache_state.get("status") == "GENERATING":
            shutil.rmtree(tile_root)
            tile_root.mkdir(parents=True)
            json_write(tile_cache_marker, {
                "status": "GENERATING",
                "source_signature": tile_source_signature,
                "settings": tile_source_settings,
            })
        elif cache_state.get("status") != "COMPLETE":
            raise ValueError(f"CitDet tile cache 状态字段非法：{cache_state.get('status')}")
    elif tile_root.exists() and any(
        path.is_file() for path in tile_root.rglob("*") if path != tile_cache_marker
    ):
        raise ValueError(
            f"CitDet 输出中有无签名的 tiles_768 缓存，拒绝复用：{tile_root}；请换新的输出目录"
        )
    else:
        tile_root.mkdir(parents=True, exist_ok=True)
        json_write(tile_cache_marker, {
            "status": "GENERATING",
            "source_signature": tile_source_signature,
            "settings": tile_source_settings,
        })

    tile_seed42_log = log_dir / "tile_seed42_cache_dryrun.log"
    if not (tile_root / "images" / "train").is_dir() or not any((tile_root / "images" / "train").iterdir()):
        cmd = [
            "train", "--arm", "A1", "--seed", "42", "--batch", "16", "--epochs", "100",
            "--tile", "768", "--tiles-per-image", "4", "--model", str(base_model),
            "--dry-run"
        ]
        run_cli(pkg, work, cmd, tile_seed42_log)
    else:
        tile_seed42_log.write_text(
            "Reused package-owned/cache-existing 768-px tile directory; original tile-source hash recorded below.\n",
            encoding="utf-8"
        )
    tile_images = sorted((work / "tiles_768" / "images" / "train").glob("*"))
    if len(tile_images) != 1650:
        raise ValueError(f"冻结 CitDet A1 tile train 样本应为 1650；实际 {len(tile_images)}")
    tile_dirs = [
        work / "tiles_768" / "images" / part for part in ("train", "val")
    ] + [
        work / "tiles_768" / "labels" / part for part in ("train", "val")
    ]
    tile_files = sorted(p for folder in tile_dirs for p in folder.glob("*") if p.is_file())
    tile_images_all = [
        p for p in tile_files
        if "images" in p.parts
    ]
    tile_labels_all = [
        p for p in tile_files
        if "labels" in p.parts
    ]
    if len(tile_images_all) != len(tile_labels_all) or {
        (p.parent.name, p.stem) for p in tile_images_all
    } != {
        (p.parent.name, p.stem) for p in tile_labels_all
    }:
        raise ValueError("CitDet A1 tile image/label stem inventory does not match")
    tile_digest_lines = [
        f"{sha256(p)}  {p.relative_to(work).as_posix()}" for p in tile_files
    ]
    tile_manifest = work / "tiles_768" / "all_train_val_tiles.sha256"
    tile_manifest_text = "\n".join(tile_digest_lines) + "\n"
    cache_state = json_read(tile_cache_marker)
    if cache_state.get("status") == "COMPLETE":
        if not tile_manifest.is_file() or tile_manifest.read_text(encoding="utf-8") != tile_manifest_text:
            raise ValueError("完成态 CitDet A1 tile 缓存清单不匹配，停止而不覆盖")
        if cache_state.get("tile_manifest_sha256") != sha256(tile_manifest):
            raise ValueError("完成态 CitDet A1 tile cache marker 的 SHA256 不匹配")
    else:
        tile_manifest.write_text(tile_manifest_text, encoding="utf-8")
        json_write(tile_cache_marker, {
            "status": "COMPLETE",
            "source_signature": tile_source_signature,
            "settings": tile_source_settings,
            "tile_manifest_sha256": sha256(tile_manifest),
            "tile_file_count": len(tile_files),
            "train_tile_images": len(tile_images),
        })

    runs = [
        {"arm": "A0", "id": "whole2048", "seed": seed, "batch": 4, "epochs_arg": 25,
         "imgsz": 2048, "tile": 768, "suffix": "_r2048", "mode": "direct"}
        for seed in (123, 2024)
    ] + [
        {"arm": "A1", "id": "tile768", "seed": seed, "batch": 16, "epochs_arg": 100,
         "imgsz": 768, "tile": 768, "suffix": "", "mode": "tile"}
        for seed in (123, 2024)
    ]
    run_fingerprints = []
    for spec in runs:
        run_name = f"{spec['arm']}_s{spec['seed']}{spec['suffix']}"
        run_dir = work / "runs" / run_name
        weights = run_dir / "weights" / "best.pt"
        alt_run_dir = work / "runs" / "detect" / run_name
        alt_weights = alt_run_dir / "weights" / "best.pt"
        if not weights.is_file() and alt_weights.is_file():
            run_dir, weights = alt_run_dir, alt_weights
        summary = work / f"train_summary_{run_name}.json"
        dry_log = log_dir / f"{run_name}_dryrun.log"
        dry_command = [
            "train", "--arm", spec["arm"], "--seed", str(spec["seed"]),
            "--batch", str(spec["batch"]), "--epochs", str(spec["epochs_arg"]),
            "--tile", str(spec["tile"]), "--tiles-per-image", "4",
            "--imgsz", str(spec["imgsz"]), "--model", str(base_model), "--dry-run"
        ]
        run_cli(pkg, work, dry_command, dry_log)
        plan = parse_train_plan(dry_log)
        updates = math.ceil(int(plan["n_samples"]) / spec["batch"]) * int(plan["epochs"])
        if updates != 2600:
            raise ValueError(f"{run_name} 实际计划更新步数应为 2600，实际 {updates}；不得训练")
        train_marker = work / "train_markers" / f"{run_name}.complete.json"
        train_settings = {
            "run_name": run_name, "arm": spec["id"], "seed": spec["seed"],
            "mode": spec["mode"], "imgsz": spec["imgsz"], "tile": spec["tile"],
            "batch": spec["batch"], "epochs_argument": spec["epochs_arg"],
            "effective_epochs": int(plan["epochs"]), "samples": int(plan["n_samples"]),
            "optimizer_updates": updates, "patience": 0, "suffix": spec["suffix"],
        }
        train_inputs = [base_model, split, data_manifest, pkg / "analysis_parameters.json"]
        if spec["id"] == "tile768":
            train_inputs.append(tile_manifest)
        train_signature = completion_signature(pkg, train_inputs, train_settings)
        signature_doc = {
            "signature": train_signature,
            "settings": train_settings,
            "input_sha256": {str(path): sha256(path) for path in train_inputs},
        }
        signature_path = work / "train_markers" / f"{run_name}.signature.json"
        signature_preexisting = signature_path.is_file()
        run_artifacts_exist = run_dir.exists() or alt_run_dir.exists()
        if run_artifacts_exist and not signature_preexisting and not train_marker.is_file():
            raise ValueError(
                f"发现无本包签名的既有 CitDet run：{run_dir}；"
                "不得自动续跑或复用，请使用新的输出目录。"
            )
        write_or_check_json(signature_path, signature_doc, f"CitDet {run_name} 训练签名")
        marker_valid = False
        if train_marker.is_file():
            marker = json_read(train_marker)
            marker_valid = (
                marker.get("signature") == train_signature
                and weights.is_file()
                and marker.get("weights_sha256") == sha256(weights)
                and summary.is_file()
                and marker.get("summary_sha256") == sha256(summary)
            )
            if not marker_valid:
                raise ValueError(f"CitDet {run_name} 完成标记与当前参数/权重不符")
        elif weights.is_file() and not signature_preexisting:
            raise ValueError(
                f"发现无签名的既有 CitDet best.pt，拒绝按当前计划复用：{weights}。"
                "请核对既有 run 后移至单独归档，或使用新的输出目录。"
            )
        if not marker_valid:
            train_command = [
                "train", "--arm", spec["arm"], "--seed", str(spec["seed"]),
                "--batch", str(spec["batch"]), "--epochs", str(spec["epochs_arg"]),
                "--tile", str(spec["tile"]), "--tiles-per-image", "4",
                "--imgsz", str(spec["imgsz"]), "--model", str(base_model),
                "--suffix", spec["suffix"]
            ]
            run_cli(pkg, work, train_command, log_dir / f"{run_name}_train.log")
        if not weights.is_file():
            if alt_weights.is_file():
                run_dir, weights = alt_run_dir, alt_weights
        if not weights.is_file():
            raise FileNotFoundError(f"CitDet 训练后 best.pt 缺失：{weights}")
        if not summary.is_file():
            raise FileNotFoundError(f"CitDet 训练参数摘要缺失：{summary}")
        actual_summary = json_read(summary)
        actual_updates = math.ceil(int(actual_summary["n_samples"]) / spec["batch"]) * int(
            actual_summary["epochs"]
        )
        if (
            int(actual_summary.get("n_samples", -1)) != int(plan["n_samples"])
            or int(actual_summary.get("epochs", -1)) != int(plan["epochs"])
            or int(actual_summary.get("imgsz", -1)) != int(plan["imgsz"])
            or actual_updates != updates
        ):
            raise ValueError(
                f"CitDet {run_name} 实际训练摘要与 dry-run 固定计划不一致："
                f"plan={plan}; actual={actual_summary}; updates={actual_updates}"
            )
        args_record = verify_training_run(
            run_dir, imgsz=spec["imgsz"], epochs=int(plan["epochs"]),
            batch=spec["batch"], seed=spec["seed"],
        )
        json_write(train_marker, {
            "status": "COMPLETE",
            "signature": train_signature,
            "weights_sha256": sha256(weights),
            "summary_sha256": sha256(summary),
            "weights_path": str(weights),
            "args_record": args_record,
        })
        run_fingerprints.append({
            "arm": spec["id"], "seed": spec["seed"], "optimizer_updates": updates,
            "weights_path": str(weights), "weights_sha256": sha256(weights),
            "train_summary": json_read(summary),
            "args_record": args_record,
        })
        for part in ("val", "test"):
            tag = f"{spec['id']}_{part}_s{spec['seed']}"
            out = result_dir / f"{tag}.json"
            eval_imgsz = 2048 if spec["id"] == "whole2048" else 768
            run_eval(pkg, work, weights, spec["mode"], eval_imgsz, 768, part,
                     tag, split, data_manifest, out, log_dir)
    json_write(work / "seed_run_manifest.json", {
        "analysis": "CitDet three-seed comparison with a fixed tree-grouped split.",
        "split_sha256": sha256(split),
        "tile_train_file_count": len(tile_images),
        "tile_train_manifest_sha256": sha256(tile_manifest),
        "runs": run_fingerprints,
    })
    print(f"[CITDET] seed 123/2024 全部完成：{work}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as e:
        print(f"[FAIL-STOP][CITDET] {type(e).__name__}: {e}", file=sys.stderr)
        raise SystemExit(2)
