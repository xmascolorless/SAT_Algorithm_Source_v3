"""Check MinneApple inputs against the released split rosters."""

import argparse
import json
from pathlib import Path

import yaml
from PIL import Image

from common import label_path, read_list, read_yolo


def resolve_dataset_root(dataset: Path, configured_root: str) -> Path:
    root = Path(configured_root).expanduser()
    if not root.is_absolute():
        root = dataset / root
    return root.resolve()


def check_dataset(dataset: Path, roster_dir: Path) -> dict:
    dataset = dataset.expanduser().resolve()
    roster_dir = roster_dir.expanduser().resolve()
    yaml_path = dataset / "data.yaml"
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Missing {yaml_path}")

    config = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"{yaml_path}: expected a YAML mapping")
    root = resolve_dataset_root(dataset, str(config.get("path", ".")))
    if root != dataset:
        raise ValueError(f"{yaml_path}: path resolves to {root}, expected {dataset}")
    for split in ("train", "val", "test"):
        if config.get(split) != f"{split}.txt":
            raise ValueError(f"{yaml_path}: {split} must be {split}.txt")
    names = config.get("names")
    if isinstance(names, list):
        valid_names = names == ["fruit"]
    elif isinstance(names, dict):
        valid_names = names in ({0: "fruit"}, {"0": "fruit"})
    else:
        valid_names = False
    if not valid_names:
        raise ValueError(f"{yaml_path}: the class mapping must be class 0 = fruit")

    report = {"dataset": str(dataset), "splits": {}}
    for split in ("train", "val", "test"):
        list_path = dataset / f"{split}.txt"
        roster_path = roster_dir / f"{split}.txt"
        if not list_path.is_file():
            raise FileNotFoundError(f"Missing {list_path}")
        if not roster_path.is_file():
            raise FileNotFoundError(f"Missing released roster {roster_path}")

        image_paths = read_list(list_path)
        names_in_list = [path.name for path in image_paths]
        if len(names_in_list) != len(set(names_in_list)):
            raise ValueError(f"{list_path}: duplicate image names")
        expected_names = [
            line.strip()
            for line in roster_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(expected_names) != len(set(expected_names)):
            raise ValueError(f"{roster_path}: duplicate names in released roster")
        if set(names_in_list) != set(expected_names) or len(names_in_list) != len(expected_names):
            missing = sorted(set(expected_names) - set(names_in_list))
            extra = sorted(set(names_in_list) - set(expected_names))
            raise ValueError(
                f"{split} roster mismatch: missing={missing[:5]}, extra={extra[:5]}, "
                f"listed={len(names_in_list)}, expected={len(expected_names)}"
            )

        box_count = 0
        for image_path in image_paths:
            if not image_path.is_file():
                raise FileNotFoundError(f"Missing image {image_path}")
            if label_path(image_path) is None:
                raise FileNotFoundError(f"No YOLO label file found for {image_path}")
            with Image.open(image_path) as image:
                box_count += len(read_yolo(image_path, image.width, image.height))
        report["splits"][split] = {
            "images": len(image_paths),
            "labels": len(image_paths),
            "boxes": box_count,
        }
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, help="Prepared MinneApple YOLO dataset")
    parser.add_argument(
        "--roster-dir",
        default=str(Path(__file__).resolve().parents[3] / "data" / "splits" / "minneapple"),
        help="Directory containing the released train/val/test image rosters",
    )
    parser.add_argument("--output", required=True, help="Path for the input-check report")
    args = parser.parse_args()

    report = check_dataset(Path(args.dataset), Path(args.roster_dir))
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
