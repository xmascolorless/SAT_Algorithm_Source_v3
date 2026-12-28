"""Check for near-duplicate images that cross the official train/test boundary.

The dataset is split by image, not by tree. If two views of the same tree land on
opposite sides of the split, every number measured on the test split is optimistic.
This script hashes every image with an average hash, reports cross-split pairs
within a Hamming distance, and exits non-zero when it finds any.
"""
import argparse
import itertools
import json
from pathlib import Path

from PIL import Image


def ahash(path, size=16):
    with Image.open(path) as im:
        g = im.convert("L").resize((size, size), Image.BILINEAR)
    px = list(g.getdata())
    mean = sum(px) / len(px)
    bits = 0
    for i, v in enumerate(px):
        if v > mean:
            bits |= 1 << i
    return bits


def read_list(path):
    list_path = Path(path).expanduser().resolve()
    rows = []
    for line in list_path.read_text(encoding="utf-8").splitlines():
        entry = line.strip()
        if not entry:
            continue
        image_path = Path(entry).expanduser()
        if not image_path.is_absolute():
            image_path = list_path.parent / image_path
        rows.append(image_path.resolve())
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="prepared YOLO dataset with train.txt/val.txt/test.txt")
    ap.add_argument("--max-hamming", type=int, default=6)
    ap.add_argument("--size", type=int, default=16)
    ap.add_argument("--out", default="dupcheck.json")
    args = ap.parse_args()

    root = Path(args.dataset).expanduser().resolve()
    splits = {name: read_list(root / (name + ".txt")) for name in ("train", "val", "test")}
    label_of = {}
    for name, files in splits.items():
        for f in files:
            label_of[str(f)] = name

    hashes = {}
    for name, files in splits.items():
        for f in files:
            hashes[str(f)] = ahash(f, args.size)

    keys = list(hashes)
    cross, same = [], 0
    for a, b in itertools.combinations(keys, 2):
        d = bin(hashes[a] ^ hashes[b]).count("1")
        if d <= args.max_hamming:
            if label_of[a] == label_of[b]:
                same += 1
            else:
                cross.append({"a": a, "b": b, "splits": [label_of[a], label_of[b]], "hamming": d})

    report = {
        "images": len(keys),
        "hamming_threshold": args.max_hamming,
        "within_split_pairs": same,
        "cross_split_pairs": len(cross),
        "examples": cross[:10],
    }
    Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "examples"}, indent=1))
    if cross:
        print("LEAK: %d cross-split near-duplicate pairs; first: %s | %s" % (len(cross), cross[0]["a"], cross[0]["b"]))
        return 1
    print("CLEAN: no cross-split pair within %d bits" % args.max_hamming)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
