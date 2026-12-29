from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from common import (
    completion_signature, json_read, json_write, mark_completed, package_root,
    run_checked, sha256, completed, tree_manifest, write_or_check_json,
    ensure_initial_weights
)


def _image_stem(item: Any) -> str:
    if isinstance(item, str):
        return Path(item).stem
    for key in ("name", "stem", "file", "image", "id"):
        if key in item:
            return Path(str(item[key])).stem
    raise ValueError(f"Cannot resolve image name from split entry: {item!r}")


def _split_names(node: Any) -> list[str]:
    if isinstance(node, list):
        return [_image_stem(item) for item in node]
    if isinstance(node, dict):
        for key in ("images", "names", "files", "items", "list"):
            if isinstance(node.get(key), list):
                return _split_names(node[key])
    raise ValueError("Unsupported split entry; expected a list of image names.")


def validate_folds(data_root: Path, plan_path: Path) -> tuple[dict, list[str]]:
    plan = json_read(plan_path)
    expected_split = plan_path.parent / "dataset_split_by_class.json"
    split_doc = json_read(expected_split)
    split_candidates = (
        data_root / "split.json",
        data_root / "splits" / "dataset_split_by_class.json",
    )
    for source_split in split_candidates:
        if source_split.is_file() and json_read(source_split) != split_doc:
            raise ValueError(
                "The dataset's class-wise split does not match the split released with this code."
            )

    expected_clusters = plan_path.parent / "near_dup_clusters.json"
    clusters_doc = json_read(expected_clusters)
    source_clusters = data_root / "splits" / "near_dup_clusters.json"
    if source_clusters.is_file() and json_read(source_clusters) != clusters_doc:
        raise ValueError(
            "The dataset's near-duplicate groups do not match the groups released with this code."
        )

    close_split = split_doc.get("close", {})
    roster = []
    for part in ("train", "val", "test"):
        roster.extend(_split_names(close_split.get(part, {}).get("images", [])))
    close = sorted(roster)
    if len(close) != 115 or len(set(close)) != 115:
        raise ValueError(
            "冻结的 close 类 split 应恰含 115 张互异图像，"
            f"实际条目数={len(close)}、互异数={len(set(close))}"
        )
    group_of = {}
    for i, cluster in enumerate(clusters_doc["clusters"], start=1):
        for stem in cluster:
            if stem in close:
                if stem in group_of:
                    raise ValueError(f"近重复分组重复包含 {stem}")
                group_of[stem] = f"cluster_{i}"
    for stem in close:
        group_of.setdefault(stem, f"singleton_{stem}")
    universe = set(close)
    declared_universe = plan.get("image_universe")
    if declared_universe is not None and set(declared_universe) != universe:
        raise ValueError("冻结 Goji 图像全集与数据集 close 类图像不一致")
    folds = plan.get("folds")
    if not isinstance(folds, list) or len(folds) != 5:
        raise ValueError("冻结 fold 文件必须恰含五折")
    for i, fold in enumerate(folds, start=1):
        test_names = fold.get("test", [])
        if len(test_names) != len(set(test_names)):
            raise ValueError(f"fold {i} 测试名单含重复图像")
    test_folds = [set(f["test"]) for f in plan["folds"]]
    if len(test_folds) != 5 or any(len(x) != 23 for x in test_folds):
        raise ValueError("冻结 fold 文件必须为五折、每折 23 帧")
    if set.union(*test_folds) != universe or sum(len(x) for x in test_folds) != len(close):
        raise ValueError("五折没有恰好覆盖全部 115 帧一次")
    seen_test_group = {}
    for i, fold_doc in enumerate(plan["folds"], start=1):
        test = set(fold_doc["test"])
        val = set(fold_doc.get("validation", []))
        train = universe - test - val
        if not val or len(test) != 23 or len(train) + len(val) + len(test) != len(universe):
            raise ValueError(f"fold {i} 的 train/validation/test 规模无效")
        if (train & val) or (train & test) or (val & test):
            raise ValueError(f"fold {i} 的 train/validation/test 有图像交叠")
        declared = {
            "n_train": len(train),
            "n_validation": len(val),
            "n_test": len(test),
        }
        for key, count in declared.items():
            if fold_doc.get(key) != count:
                raise ValueError(f"fold {i} 冻结规模 {key} 不符：声明={fold_doc.get(key)}，实际={count}")
        partitions_by_role = {"train": train, "validation": val, "test": test}
        groups_by_role = {}
        for role, names in partitions_by_role.items():
            groups_by_role[role] = set()
            for stem in names:
                if stem not in close:
                    raise ValueError(f"fold {i} 内有非 close 或未知图像：{stem}")
                group = group_of[stem]
                groups_by_role[role].add(group)
                if role == "test":
                    prior = seen_test_group.get(group)
                    if prior is not None and prior != i:
                        raise ValueError(f"近重复组跨外层测试折：{group}")
                    seen_test_group[group] = i
        for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
            overlap = groups_by_role[left] & groups_by_role[right]
            if overlap:
                raise ValueError(f"fold {i} 近重复组跨 {left}/{right}：{sorted(overlap)}")
        for stem in test:
            if stem not in close:
                raise ValueError(f"fold {i} 测试集有非 close 或未知图像：{stem}")
    return plan, close


def validate_dataset_roster(data_root: Path, split_path: Path) -> dict[str, Any]:
    """Check that every fixed image in the split has a matching image/label pair."""
    split_doc = json_read(split_path)
    expected = {
        cls: {
            part: set(_split_names(split_doc[cls][part].get("images", [])))
            for part in ("train", "val", "test")
        }
        for cls in ("close", "wide")
    }
    expected_all = set().union(
        *(names for class_splits in expected.values() for names in class_splits.values())
    )
    if len(expected_all) != 160:
        raise ValueError(f"The released split must contain 160 unique images, got {len(expected_all)}.")

    image_exts = {".jpg", ".jpeg", ".png", ".bmp"}

    def index_files(directory: Path, extensions: set[str]) -> set[str]:
        names: set[str] = set()
        for path in directory.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in extensions:
                continue
            if path.stem in names:
                raise ValueError(f"Duplicate file stem under {directory}: {path.stem}")
            names.add(path.stem)
        return names

    raw_images = data_root / "images"
    raw_labels = data_root / "labels"
    if raw_images.is_dir() and raw_labels.is_dir():
        image_names = index_files(raw_images, image_exts)
        label_names = index_files(raw_labels, {".txt"})
        if image_names != expected_all:
            missing = sorted(expected_all - image_names)
            extra = sorted(image_names - expected_all)
            raise ValueError(
                f"Raw image roster differs from the frozen split: missing={missing[:5]}, "
                f"extra={extra[:5]}."
            )
        if label_names != expected_all:
            missing = sorted(expected_all - label_names)
            extra = sorted(label_names - expected_all)
            raise ValueError(
                f"Raw label roster differs from the frozen split: missing={missing[:5]}, "
                f"extra={extra[:5]}."
            )
        return {"layout": "raw", "image_label_pairs": len(expected_all)}

    found = 0
    for cls, class_splits in expected.items():
        for part, names in class_splits.items():
            image_dir = data_root / cls / "images" / part
            label_dir = data_root / cls / "labels" / part
            if not image_dir.is_dir() or not label_dir.is_dir():
                raise FileNotFoundError(
                    "Goji data must be either the extracted dataset with images/ and labels/ "
                    "or the prepared close|wide/images|labels/{train,val,test} layout; "
                    f"missing {image_dir} or {label_dir}."
                )
            image_names = index_files(image_dir, image_exts)
            label_names = index_files(label_dir, {".txt"})
            if image_names != names or label_names != names:
                raise ValueError(
                    f"{cls}/{part} image/label roster does not match the frozen split: "
                    f"expected={len(names)}, images={len(image_names)}, labels={len(label_names)}."
                )
            found += len(names)
    return {"layout": "prepared", "image_label_pairs": found}


def partitions(plan: dict, fold_index: int) -> dict[str, list[str]]:
    fold = plan["folds"][fold_index]
    universe = set(plan.get("image_universe", set().union(
        *(set(x["test"]) for x in plan["folds"])
    )))
    test = set(fold["test"])
    val = set(fold["validation"])
    train = universe - test - val
    return {k: sorted(v) for k, v in (("train", train), ("val", val), ("test", test))}


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if src.stat().st_size == dst.stat().st_size and sha256(src) == sha256(dst):
            return
        raise ValueError(f"已存在但内容不同，拒绝覆盖：{dst}")
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _index_files_by_stem(directory: Path, suffixes: set[str], kind: str) -> dict[str, Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Goji {kind} directory is missing: {directory}")
    indexed: dict[str, Path] = {}
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in suffixes:
            continue
        if path.stem in indexed:
            raise ValueError(
                f"Duplicate Goji {kind} stem under {directory}: {path.stem}"
            )
        indexed[path.stem] = path
    return indexed


def _goji_source_indexes(data_root: Path) -> tuple[dict[str, Path], dict[str, Path], str]:
    """Index raw or prepared Goji inputs by stem for fold staging."""
    raw_images = data_root / "images"
    raw_labels = data_root / "labels"
    if raw_images.is_dir() and raw_labels.is_dir():
        image_root, label_root, layout = raw_images, raw_labels, "raw"
    else:
        image_root = data_root / "close" / "images"
        label_root = data_root / "close" / "labels"
        layout = "prepared"
    images = _index_files_by_stem(
        image_root, {".jpg", ".jpeg", ".png", ".bmp"}, "image"
    )
    labels = _index_files_by_stem(label_root, {".txt"}, "label")
    return images, labels, layout


def prepare_fold_data(data_root: Path, work_root: Path, fold_no: int,
                      parts: dict[str, list[str]]) -> Path:
    stage = work_root / f"fold_{fold_no:02d}" / "dataset"
    split = {"close": {}, "wide": {"train": [], "val": [], "test": []}}
    images_by_stem, labels_by_stem, source_layout = _goji_source_indexes(data_root)
    for part, names in parts.items():
        split["close"][part] = {"images": names}
        for name in names:
            img_src = images_by_stem.get(name)
            lbl_src = labels_by_stem.get(name)
            if img_src is None or lbl_src is None:
                missing = []
                if img_src is None:
                    missing.append("image")
                if lbl_src is None:
                    missing.append("label")
                raise FileNotFoundError(
                    f"Goji {source_layout} 数据中缺少 {','.join(missing)}：{name}"
                )
            link_or_copy(img_src, stage / "close" / "images" / part / img_src.name)
            link_or_copy(lbl_src, stage / "close" / "labels" / part / lbl_src.name)
        expected_images = {images_by_stem[name].name for name in names}
        expected_labels = {labels_by_stem[name].name for name in names}
        actual_images = {p.name for p in (stage / "close" / "images" / part).glob("*") if p.is_file()}
        actual_labels = {p.name for p in (stage / "close" / "labels" / part).glob("*") if p.is_file()}
        if actual_images != expected_images or actual_labels != expected_labels:
            raise ValueError(
                f"fold {fold_no} {part} staged files do not match frozen list; "
                f"images missing={sorted(expected_images-actual_images)[:4]}, "
                f"images extra={sorted(actual_images-expected_images)[:4]}, "
                f"labels missing={sorted(expected_labels-actual_labels)[:4]}, "
                f"labels extra={sorted(actual_labels-expected_labels)[:4]}"
            )
    split_path = stage.parent / "fold_split.json"
    expected_doc = {"close": split["close"], "wide": split["wide"]}
    if split_path.exists() and json_read(split_path) != expected_doc:
        raise ValueError(f"现有 split 与冻结 fold 不一致：{split_path}")
    json_write(split_path, expected_doc)
    manifest_path = stage.parent / "dataset_inputs_manifest.json"
    write_or_check_json(manifest_path, tree_manifest(stage, include_top_dirs={"close"}),
                        f"fold {fold_no} 数据输入哈希清单")
    return stage


def begin_goji_tile_cache(
    pkg: Path, arm_work: Path, split_path: Path, fold_work: Path, fold_no: int
) -> tuple[Path, Path, str, dict]:
    workdir = arm_work / "work"
    tile_root = workdir / "close_tiles_1024"
    marker_path = workdir / "tiles_1024_cache_signature.json"
    manifest_path = workdir / "tiles_1024_cache_manifest.json"
    settings = {
        "task": "Goji close fold tile cache",
        "fold": fold_no,
        "seed": 42,
        "tile_size_px": 1024,
        "tiles_per_train_image": 8,
        "tiles_per_validation_image": 4,
        "overlap": 0.25,
    }
    signature = completion_signature(
        pkg,
        [
            split_path, fold_work / "dataset_inputs_manifest.json",
            pkg / "src" / "goji_ref" / "train.py",
            pkg / "src" / "goji_ref" / "tilelib.py",
        ],
        settings,
    )
    if marker_path.is_file():
        marker = json_read(marker_path)
        if marker.get("signature") != signature:
            raise ValueError(
                f"Goji fold {fold_no} tile cache 签名与冻结数据/脚本不符；请换新输出目录"
            )
        if marker.get("status") == "GENERATING":
            if tile_root.exists():
                shutil.rmtree(tile_root)
            json_write(marker_path, {
                "status": "GENERATING", "signature": signature, "settings": settings
            })
        elif marker.get("status") == "COMPLETE":
            if not manifest_path.is_file() or not tile_root.is_dir():
                raise ValueError(f"Goji fold {fold_no} 完成态 tile cache 缺清单或目录")
            actual = tree_manifest(tile_root, include_top_dirs={"images", "labels"})
            if actual != json_read(manifest_path) or marker.get("manifest_sha256") != sha256(manifest_path):
                raise ValueError(f"Goji fold {fold_no} 完成态 tile cache 哈希不符")
        else:
            raise ValueError(f"Goji fold {fold_no} tile cache 状态非法：{marker.get('status')}")
    elif tile_root.exists() and any(path.is_file() for path in tile_root.rglob("*")):
        raise ValueError(
            f"Goji fold {fold_no} 发现无签名既有 tile cache：{tile_root}；请使用新输出目录"
        )
    else:
        workdir.mkdir(parents=True, exist_ok=True)
        json_write(marker_path, {
            "status": "GENERATING", "signature": signature, "settings": settings
        })
    return tile_root, marker_path, signature, settings


def complete_goji_tile_cache(
    tile_root: Path, marker_path: Path, signature: str, settings: dict, fold_no: int
) -> dict:
    manifest_path = marker_path.parent / "tiles_1024_cache_manifest.json"
    actual = tree_manifest(tile_root, include_top_dirs={"images", "labels"})
    if actual["file_count"] == 0:
        raise ValueError(f"Goji fold {fold_no} tile cache 为空")
    marker = json_read(marker_path)
    if marker.get("status") == "COMPLETE":
        if not manifest_path.is_file() or actual != json_read(manifest_path):
            raise ValueError(f"Goji fold {fold_no} tile cache 在完成后发生变化")
        if marker.get("manifest_sha256") != sha256(manifest_path):
            raise ValueError(f"Goji fold {fold_no} tile cache manifest hash 不符")
    else:
        json_write(manifest_path, actual)
        json_write(marker_path, {
            "status": "COMPLETE",
            "signature": signature,
            "settings": settings,
            "manifest_sha256": sha256(manifest_path),
            "manifest": actual,
        })
    return actual


def run_train_script(pkg: Path, data_dir: Path, split: Path, cls: str,
                     arm: str, seed: int, batch: int, epochs: int,
                     workdir: Path, project: Path, suffix: str, model: Path,
                     extra: list[str], log_path: Path, dry: bool = False) -> dict:
    train_py = pkg / "src" / "goji_ref" / "train.py"
    cmd = [
        sys.executable, str(train_py), "--data", str(data_dir), "--split", str(split),
        "--cls", cls, "--arm", arm, "--seed", str(seed), "--batch", str(batch),
        "--epochs", str(epochs), "--workdir", str(workdir), "--project", str(project),
        "--model", str(model), "--tag-suffix", suffix,
    ] + extra
    if dry:
        cmd.append("--dry-run")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(cmd, cwd=str(pkg / "src" / "goji_ref"), capture_output=True,
                          text=True, encoding="utf-8", errors="replace")
    log_path.write_text(proc.stdout + "\n[stderr]\n" + proc.stderr, encoding="utf-8")
    if proc.returncode:
        raise RuntimeError(f"Goji {arm} dry/train 失败，见 {log_path}\n{proc.stderr[-1500:]}")
    plan = None
    for line in proc.stdout.splitlines():
        try:
            obj = json.loads(line.strip())
            if obj.get("arm") == arm and obj.get("cls") == cls:
                plan = obj
        except Exception:
            continue
    if plan is None:
        raise ValueError(f"无法从 train.py 输出中读取 {arm} 的计划，见 {log_path}")
    return plan


def prediction_metrics(result_json: Path) -> dict[str, Any]:
    doc = json_read(result_json)
    summary = doc["summary"]
    metrics = {
        "pooled_ap50": summary["full"]["pooled_ap50"],
        "macro_ap50": summary["full"]["macro_ap50"],
        "n_images": summary["n_images"],
        "n_gt": summary["full"]["n_gt"],
    }
    ap95 = [r["per_image"]["full"]["ap50_95"] for r in doc["records"]]
    metrics["macro_ap50_95"] = sum(ap95) / len(ap95) if ap95 else None
    return metrics


def verify_training_run(run_dir: Path, *, imgsz: int, epochs: int, batch: int, seed: int) -> dict[str, Any]:
    import csv
    import yaml

    args_path = run_dir / "args.yaml"
    results_path = run_dir / "results.csv"
    if not args_path.is_file() or not results_path.is_file():
        raise FileNotFoundError(f"训练记录缺 args.yaml 或 results.csv：{run_dir}")
    args = yaml.safe_load(args_path.read_text(encoding="utf-8"))
    expected = {"imgsz": imgsz, "epochs": epochs, "batch": batch, "seed": seed, "patience": 0}
    mismatches = {key: (args.get(key), value) for key, value in expected.items()
                  if int(args.get(key, -1)) != int(value)}
    if mismatches:
        raise ValueError(f"训练 args.yaml 与冻结参数不符：{mismatches}；文件={args_path}")
    with results_path.open("r", encoding="utf-8-sig", newline="") as handle:
        result_rows = sum(1 for _ in csv.DictReader(handle))
    if result_rows != epochs:
        raise ValueError(
            f"Goji 训练结果行数与固定轮数不符：results.csv={result_rows}，预期={epochs}"
        )
    return {
        "args_yaml": {"path": str(args_path), "sha256": sha256(args_path)},
        "results_csv": {"path": str(results_path), "sha256": sha256(results_path)},
        "verified_args": {key: args.get(key) for key in expected},
        "completed_epoch_rows": result_rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--goji-data", required=True)
    ap.add_argument("--output-dir")
    ap.add_argument(
        "--validate-only",
        action="store_true",
        help="校验数据 split、冻结五折名单与近重复分组后退出，不启动任何训练或推理。",
    )
    a = ap.parse_args()
    pkg = package_root()
    data_root = Path(a.goji_data).expanduser().resolve()
    plan_path = pkg / "expected" / "folds_goji_close_v1.json"
    plan, all_close = validate_folds(data_root, plan_path)
    dataset_summary = validate_dataset_roster(
        data_root, plan_path.parent / "dataset_split_by_class.json"
    )
    if a.validate_only:
        print(json.dumps({
            "status": "PASS",
            "validation_only": True,
            "close_images": len(all_close),
            "outer_folds": len(plan["folds"]),
            "test_images_per_fold": [len(fold["test"]) for fold in plan["folds"]],
            "image_label_pairs": dataset_summary["image_label_pairs"],
            "dataset_layout": dataset_summary["layout"],
            "trained_or_inferred": False,
        }, ensure_ascii=False, indent=2))
        return 0
    if dataset_summary["layout"] != "prepared":
        ap.error(
            "--goji-data must be the prepared dataset produced by src/Goji/prepare_dataset.py "
            "when running the five-fold computation; use --validate-only to check the raw archive."
        )
    if not a.output_dir:
        ap.error("--output-dir is required unless --validate-only is set")
    output = Path(a.output_dir).expanduser().resolve()
    base_model = ensure_initial_weights(output / "assets" / "yolov8n.pt")
    work_root = output / "goji_cv"
    results_root = work_root / "results"
    logs_root = work_root / "logs"
    results_root.mkdir(parents=True, exist_ok=True)
    state_path = work_root / "state.json"
    state = json_read(state_path) if state_path.exists() else {}
    fold_results = []

    for fold_no in range(1, 6):
        part = partitions(plan, fold_no - 1)
        stage = prepare_fold_data(data_root, work_root, fold_no, part)
        fold_work = work_root / f"fold_{fold_no:02d}"
        split_path = fold_work / "fold_split.json"
        manifest_path = fold_work / "dataset_inputs_manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"fold {fold_no} 数据清单未生成在预期位置：{manifest_path}"
            )
        if stage != fold_work / "dataset":
            raise RuntimeError(
                f"fold {fold_no} 数据目录与工作目录不一致："
                f"stage={stage}；fold_work={fold_work}"
            )
        train_count = len(part["train"])
        batch = 4
        whole_epochs = max(1, int(round(6000 / math.ceil(train_count / batch))))
        suffix = f"_gcv5_f{fold_no:02d}"
        run_specs = [
            {
                "id": "whole2048", "arm": "A0", "batch": batch, "epochs": whole_epochs,
                "extra": ["--a0-imgsz", "2048"],
                "mode": "direct", "eval_args": ["--mode", "direct", "--imgsz", "2048"],
            },
            {
                "id": "tile1024", "arm": "A1", "batch": batch, "epochs": whole_epochs,
                "extra": ["--tile-size", "1024", "--tiles-per-image", "8"],
                "mode": "uniform", "eval_args": ["--mode", "uniform", "--tile-size", "1024"],
            },
        ]
        fold_metrics = {"fold": fold_no, "n_train": len(part["train"]),
                        "n_validation": len(part["val"]), "n_test": len(part["test"]),
                        "test_images": part["test"], "arms": {}}
        planned_updates = {}
        run_paths = {}
        for spec in run_specs:
            arm_work = fold_work / spec["id"]
            project = arm_work / "runs"
            train_summary = arm_work / "work" / f"train_summary_{spec['arm']}_close_s42{suffix}.json"
            tile_cache = None
            if spec["id"] == "tile1024":
                tile_cache = begin_goji_tile_cache(pkg, arm_work, split_path, fold_work, fold_no)
            dry_plan = run_train_script(
                pkg, stage, split_path, "close", spec["arm"], 42, spec["batch"],
                spec["epochs"], arm_work / "work", project, suffix, base_model,
                spec["extra"], logs_root / f"fold{fold_no:02d}_{spec['id']}_dryrun.log", dry=True
            )
            n_samples = int(dry_plan["n_train_samples"])
            effective_epochs = int(dry_plan["epochs"])
            updates = math.ceil(n_samples / spec["batch"]) * effective_epochs
            if tile_cache is not None:
                complete_goji_tile_cache(*tile_cache, fold_no)
            planned_updates[spec["id"]] = updates
            spec["effective_epochs"] = effective_epochs
            run_name = f"{spec['arm']}_close_s42{suffix}"
            spec["dry_plan"] = dry_plan
            run_dir = project / run_name
            weights = run_dir / "weights" / "best.pt"
            alt_run_dir = project / "detect" / run_name
            alt_weights = alt_run_dir / "weights" / "best.pt"
            if not weights.is_file() and alt_weights.is_file():
                run_dir, weights = alt_run_dir, alt_weights
            run_paths[spec["id"]] = (spec, arm_work, project, weights, train_summary, run_dir)
            spec["actual_updates"] = updates
        pair_diff = abs(planned_updates["whole2048"] - planned_updates["tile1024"])
        pair_frac = pair_diff / max(planned_updates.values())
        if pair_frac > 0.02:
            raise RuntimeError(
                f"fold {fold_no} 计划预算不匹配：{planned_updates}，差异={pair_frac:.3%}，停止该折评估"
            )
        fold_metrics["planned_optimizer_updates"] = planned_updates
        fold_metrics["pairwise_update_difference_fraction"] = pair_frac

        for spec in run_specs:
            rid = spec["id"]
            _, arm_work, project, weights, train_summary, run_dir = run_paths[rid]
            train_manifest = arm_work / "train_signature.json"
            done_marker = arm_work / "train_complete.json"
            signature_preexisting = train_manifest.is_file()
            run_artifacts_exist = run_dir.exists() or alt_run_dir.exists()
            if run_artifacts_exist and not signature_preexisting and not done_marker.is_file():
                raise ValueError(
                    f"发现无本包训练签名的既有 Goji run：{run_dir}；"
                    "不得自动续跑或复用，请使用新的输出目录。"
                )
            manifest_inputs = [
                base_model, split_path, plan_path, data_root / "MANIFEST_sha256.txt",
                fold_work / "dataset_inputs_manifest.json",
            ]
            if rid == "tile1024":
                manifest_inputs.append(arm_work / "work" / "tiles_1024_cache_manifest.json")
            train_settings = {
                "fold": fold_no, "arm": rid, "seed": 42,
                "batch": spec["batch"], "epochs_argument": spec["epochs"],
                "effective_epochs": spec["effective_epochs"],
                "actual_updates": spec["actual_updates"], "train_args": spec["extra"],
                "patience": 0, "mode": spec["mode"], "eval_args": spec["eval_args"],
            }
            signature = completion_signature(pkg, manifest_inputs, train_settings)
            sig_doc = {"signature": signature, "settings": train_settings,
                       "inputs": {str(p): sha256(p) for p in manifest_inputs}}
            write_or_check_json(train_manifest, sig_doc, f"Goji fold {fold_no} {rid} 训练签名")
            marker_valid = False
            if done_marker.is_file():
                marker = json_read(done_marker)
                marker_valid = (
                    marker.get("signature") == signature
                    and weights.is_file()
                    and marker.get("weights_sha256") == sha256(weights)
                    and train_summary.is_file()
                    and marker.get("train_summary_sha256") == sha256(train_summary)
                )
                if not marker_valid:
                    raise ValueError(f"Goji fold {fold_no} {rid} 完成标记与当前训练/权重不符")
            elif weights.is_file() and not signature_preexisting:
                raise ValueError(
                    f"发现无签名的既有 Goji best.pt，拒绝按当前训练计划复用：{weights}。"
                    "请核对既有 run 后移至单独归档，或使用新的输出目录。"
                )
            if not marker_valid:
                run_train_script(
                    pkg, stage, split_path, "close", spec["arm"], 42, spec["batch"],
                    spec["epochs"], arm_work / "work", project, suffix, base_model,
                    spec["extra"], logs_root / f"fold{fold_no:02d}_{rid}_train.log", dry=False
                )
            if not weights.is_file():
                alt = project / "detect" / run_dir.name / "weights" / "best.pt"
                if alt.is_file():
                    weights = alt
                    run_paths[rid] = (spec, arm_work, project, weights, train_summary, alt.parent.parent)
            if not weights.is_file():
                raise FileNotFoundError(f"训练结束未找到 best.pt：{weights}")
            if not train_summary.is_file():
                summary_candidates = list((arm_work / "work").glob(f"train_summary_{spec['arm']}_close_s42{suffix}.json"))
                if summary_candidates:
                    train_summary = summary_candidates[0]
            if not train_summary.is_file():
                raise FileNotFoundError(f"训练后摘要缺失：{train_summary}")
            actual_summary = json_read(train_summary)
            dry_plan = spec["dry_plan"]
            for key in ("imgsz", "epochs", "n_train_samples", "base_steps"):
                if int(actual_summary.get(key, -1)) != int(dry_plan[key]):
                    raise ValueError(
                        f"Goji {rid} 实际训练摘要与 dry-run 计划不符，字段 {key}: "
                        f"planned={dry_plan[key]}, actual={actual_summary.get(key)}"
                    )
            actual_updates = math.ceil(
                int(actual_summary["n_train_samples"]) / spec["batch"]
            ) * int(actual_summary["epochs"])
            if actual_updates != spec["actual_updates"]:
                raise ValueError(
                    f"Goji {rid} 实际摘要更新步数不符："
                    f"planned={spec['actual_updates']}, actual={actual_updates}"
                )
            args_record = verify_training_run(
                run_dir, imgsz=2048 if rid == "whole2048" else 1024,
                epochs=spec["effective_epochs"], batch=spec["batch"], seed=42,
            )
            json_write(done_marker, {
                "status": "COMPLETE",
                "signature": signature,
                "weights_sha256": sha256(weights),
                "train_summary_sha256": sha256(train_summary),
                "weights_path": str(weights),
                "args_record": args_record,
            })

        for spec in run_specs:
            rid = spec["id"]
            _, arm_work, _, weights, train_summary, run_dir = run_paths[rid]
            if not train_summary.is_file():
                summary_candidates = list((arm_work / "work").glob(f"train_summary_{spec['arm']}_close_s42{suffix}.json"))
                if summary_candidates:
                    train_summary = summary_candidates[0]
            if not train_summary.is_file():
                raise FileNotFoundError(f"缺训练参数摘要：{train_summary}")
            for part_name in ("val", "test"):
                tag = f"fold{fold_no:02d}_{rid}_{part_name}"
                out = results_root / f"{tag}.json"
                marker = out.with_suffix(".complete.json")
                sig = completion_signature(
                    pkg,
                    [weights, split_path, plan_path, data_root / "MANIFEST_sha256.txt",
                     fold_work / "dataset_inputs_manifest.json"]
                    + ([arm_work / "work" / "tiles_1024_cache_manifest.json"]
                       if rid == "tile1024" else []),
                    {"fold": fold_no, "arm": rid, "part": part_name, "train_seed": 42,
                     "confidence_floor": 0.001, "iou": 0.45, "max_det": 5000}
                )
                if completed(marker, sig, [out]):
                    pass
                else:
                    mode_args = spec["eval_args"]
                    eval_py = pkg / "src" / "goji_ref" / "evaluate.py"
                    cmd = [
                        sys.executable, str(eval_py), "--data", str(stage),
                        "--split", str(split_path), "--cls", "close", "--part", part_name,
                        "--weights", str(weights), "--conf", "0.001", "--max-det", "5000",
                        "--tag", tag, "--outdir", str(results_root),
                    ] + mode_args
                    run_checked(cmd, pkg, logs_root / f"{tag}.log")
                    if not out.is_file():
                        raise FileNotFoundError(f"评估没有生成输出：{out}")
                    mark_completed(marker, sig, [out], {
                        "fold": fold_no, "arm": rid, "part": part_name,
                        "weights_sha256": sha256(weights), "metrics": prediction_metrics(out)
                    })
                fold_metrics["arms"].setdefault(rid, {})[part_name] = prediction_metrics(out)
            fold_metrics["arms"][rid]["weights"] = {
                "path": str(weights), "sha256": sha256(weights),
                "training_summary": str(train_summary),
                "args_record": args_record,
            }
            fold_metrics["arms"][rid]["training_summary_doc"] = json_read(train_summary)
        fold_results.append(fold_metrics)
        state[f"fold_{fold_no:02d}"] = fold_metrics
        json_write(state_path, state)
        print(f"[GOJI-CV] fold {fold_no}/5 完成；预算 {planned_updates}", flush=True)

    json_write(work_root / "fold_metrics.json", {"analysis": plan["analysis"], "folds": fold_results})
    print(f"[GOJI-CV] 全部五折完成：{work_root / 'fold_metrics.json'}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as e:
        print(f"[FAIL-STOP][GOJI-CV] {type(e).__name__}: {e}", file=sys.stderr)
        raise SystemExit(2)
