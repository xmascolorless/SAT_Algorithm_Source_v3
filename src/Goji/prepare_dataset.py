"""Arrange the Mendeley v2 Goji images and labels using the released split."""

import argparse
import json
import shutil
from pathlib import Path

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")
EXPECTED = {
    "close": {"train": 80, "val": 21, "test": 14},
    "wide": {"train": 34, "val": 6, "test": 5},
}


def stem(value):
    return Path(str(value)).stem


def split_names(node):
    if isinstance(node, list):
        return [stem(item) if isinstance(item, str) else stem(
            next(item[key] for key in ("name", "stem", "file", "image", "id") if key in item)
        ) for item in node]
    if isinstance(node, dict):
        for key in ("images", "names", "files", "items", "list"):
            if isinstance(node.get(key), list):
                return split_names(node[key])
    raise ValueError("Unsupported split entry; expected a list of image names.")


def file_index(directory, extensions):
    indexed = {}
    for path in directory.rglob("*"):
        if path.is_file() and path.suffix.lower() in extensions:
            if path.stem in indexed:
                raise ValueError(f"Duplicate file stem under {directory}: {path.stem}")
            indexed[path.stem] = path
    return indexed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, help="Extracted dataset root with images/ and labels/")
    parser.add_argument("--split", default="data/splits/dataset_split_by_class.json")
    parser.add_argument("--output", required=True, help="New directory for the class/split-organized dataset")
    args = parser.parse_args()

    source = Path(args.source).expanduser().resolve()
    split_path = Path(args.split).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")
    split = json.loads(split_path.read_text(encoding="utf-8"))
    image_index = file_index(source / "images", IMAGE_EXTENSIONS)
    label_index = file_index(source / "labels", (".txt",))
    if len(image_index) != 160 or len(label_index) != 160:
        raise ValueError(f"Expected 160 images and 160 labels; found {len(image_index)} and {len(label_index)}.")
    if not {"close", "wide"}.issubset(split):
        raise ValueError("The split file must contain close and wide sections.")

    seen = set()
    report = {"images": 0, "labels": 0, "by_class": {}}
    for class_name, expected_parts in EXPECTED.items():
        if class_name not in split:
            raise ValueError(f"Missing {class_name!r} in the split file.")
        report["by_class"][class_name] = {}
        class_seen = set()
        for part, expected_count in expected_parts.items():
            names = split_names(split[class_name][part])
            if len(names) != expected_count or len(set(names)) != expected_count:
                raise ValueError(f"{class_name}/{part}: expected {expected_count} unique names, got {len(names)}.")
            for name in names:
                if name in seen:
                    raise ValueError(f"Image appears more than once in the split: {name}")
                if name not in image_index or name not in label_index:
                    raise FileNotFoundError(f"Image/label pair not found for {name}")
                image = image_index[name]
                label = label_index[name]
                image_target = output / class_name / "images" / part / image.name
                label_target = output / class_name / "labels" / part / label.name
                image_target.parent.mkdir(parents=True, exist_ok=True)
                label_target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(image, image_target)
                shutil.copy2(label, label_target)
                seen.add(name)
                class_seen.add(name)
            report["by_class"][class_name][part] = len(names)
        if len(class_seen) != (115 if class_name == "close" else 45):
            raise ValueError(f"Unexpected total for {class_name}: {len(class_seen)}")

    if len(seen) != 160 or set(image_index) != seen or set(label_index) != seen:
        raise ValueError(f"The split must cover the 160 image/label pairs; split={len(seen)}.")
    report["images"] = report["labels"] = len(seen)
    (output / "split.json").write_text(json.dumps(split, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "preparation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
