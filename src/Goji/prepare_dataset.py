"""Arrange the Mendeley v2 Goji images and labels using the released split."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")
EXPECTED_SOURCE_MANIFEST_SHA256 = (
    "ba4d0b48deb6bc739515c49f0063899494a29afefb0419876adabf34d304cc5f"
)
EXPECTED = {
    "close": {"train": 80, "val": 21, "test": 14},
    "wide": {"train": 34, "val": 6, "test": 5},
}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_source_manifest(source):
    manifest_path = source / "MANIFEST_sha256.txt"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            "The extracted Mendeley v2 dataset must include MANIFEST_sha256.txt."
        )
    manifest_hash = sha256_file(manifest_path)
    if manifest_hash != EXPECTED_SOURCE_MANIFEST_SHA256:
        raise ValueError(
            "The source archive manifest is not the frozen Mendeley v2 manifest: "
            f"expected {EXPECTED_SOURCE_MANIFEST_SHA256}, got {manifest_hash}."
        )

    verified = {}
    for line_number, line in enumerate(
        manifest_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            expected_hash, raw_name = line.split("  ", 1)
        except ValueError as exc:
            raise ValueError(
                f"Invalid SHA-256 manifest entry on line {line_number}."
            ) from exc
        relative_name = raw_name.strip().removeprefix("./")
        relative_path = Path(relative_name)
        if (
            len(expected_hash) != 64
            or any(character not in "0123456789abcdefABCDEF" for character in expected_hash)
            or relative_path.is_absolute()
            or ".." in relative_path.parts
        ):
            raise ValueError(
                f"Unsafe or invalid SHA-256 manifest entry on line {line_number}."
            )
        file_path = (source / relative_path).resolve()
        if source not in file_path.parents or not file_path.is_file():
            raise FileNotFoundError(
                f"Manifest file is missing or outside the dataset root: {relative_name}"
            )
        actual_hash = sha256_file(file_path)
        if actual_hash.lower() != expected_hash.lower():
            raise ValueError(
                f"SHA-256 mismatch for {relative_name}: "
                f"expected {expected_hash}, got {actual_hash}."
            )
        if relative_name in verified:
            raise ValueError(f"Duplicate path in source manifest: {relative_name}")
        verified[relative_name] = actual_hash
    if not verified:
        raise ValueError("The source SHA-256 manifest contains no file entries.")
    return manifest_path, verified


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
    manifest_path, verified_manifest = verify_source_manifest(source)
    official_split_path = source / "splits" / "dataset_split_by_class.json"
    official_clusters_path = source / "splits" / "near_dup_clusters.json"
    for required_path in (official_split_path, official_clusters_path):
        relative_name = required_path.relative_to(source).as_posix()
        if relative_name not in verified_manifest:
            raise ValueError(
                f"Required official dataset file is absent from the source manifest: "
                f"{relative_name}"
            )
    split = json.loads(split_path.read_text(encoding="utf-8"))
    official_split = json.loads(official_split_path.read_text(encoding="utf-8"))
    if split != official_split:
        raise ValueError(
            "The requested class-wise split does not match the split in the "
            "Mendeley v2 archive."
        )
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
    report["source_manifest_sha256"] = sha256_file(manifest_path)
    report["class_split_sha256"] = sha256_file(official_split_path)
    report["near_duplicate_groups_sha256"] = sha256_file(official_clusters_path)
    (output / "splits").mkdir(parents=True, exist_ok=True)
    shutil.copy2(manifest_path, output / "MANIFEST_sha256.txt")
    shutil.copy2(official_split_path, output / "splits" / "dataset_split_by_class.json")
    shutil.copy2(official_clusters_path, output / "splits" / "near_dup_clusters.json")
    (output / "split.json").write_text(json.dumps(split, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "preparation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
