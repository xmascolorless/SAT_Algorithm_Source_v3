"""Cut overlapping tiles from the train and val images and write the tile lists.

Test images are never tiled here. The evaluation script tiles them while scoring,
so nothing used for training ever touches the test split.

Each tile remembers the split it came from while it is being cut, so a source
image whose name had to be made unique upstream (MinneApple reuses file names
across the official train and test folders) still lands in the right list.
"""
import argparse
import json
from pathlib import Path

from PIL import Image

from common import read_list, read_yolo, write_yolo

NL = chr(10)


def positions(length, tile, stride):
    """Start offsets covering [0, length) with the last window flush to the end."""
    if length <= tile:
        return [0]
    out = []
    x = 0
    while True:
        x0 = min(x, length - tile)
        if x0 not in out:
            out.append(x0)
        if x0 + tile >= length:
            break
        x += stride
    return out


def cut(image_path, tile, overlap, out_img, out_lab, min_keep=0.3):
    """Write the tiles for one image; return the tile image paths that were kept."""
    with Image.open(image_path) as im:
        W, H = im.size
        boxes = read_yolo(image_path, W, H)
        stride = max(1, int(round(tile * (1.0 - overlap))))
        made = []
        for y0 in positions(H, tile, stride):
            for x0 in positions(W, tile, stride):
                bw = min(tile, W - x0)
                bh = min(tile, H - y0)
                kept = []
                for bx1, by1, bx2, by2 in boxes:
                    ix1, iy1 = max(bx1, x0), max(by1, y0)
                    ix2, iy2 = min(bx2, x0 + bw), min(by2, y0 + bh)
                    if ix2 <= ix1 or iy2 <= iy1:
                        continue
                    inter = (ix2 - ix1) * (iy2 - iy1)
                    area = max(1.0, (bx2 - bx1) * (by2 - by1))
                    if inter / area >= min_keep:
                        kept.append((ix1 - x0, iy1 - y0, ix2 - x0, iy2 - y0))
                if not kept:
                    continue
                stem = "%s__%d_%d" % (Path(image_path).stem, x0, y0)
                img_out = out_img / (stem + ".jpg")
                if img_out.exists():
                    raise SystemExit("tile name collision at %s; refusing to overwrite" % img_out)
                im.crop((x0, y0, x0 + bw, y0 + bh)).save(img_out, quality=95)
                write_yolo(out_lab / (stem + ".txt"), kept, bw, bh)
                made.append(img_out.resolve())
        return made


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--tile", type=int, required=True)
    ap.add_argument("--overlap", type=float, default=0.25)
    args = ap.parse_args()

    root = Path(args.dataset)
    out = Path(args.work) / ("tiles_%d" % args.tile)
    if (out / "tile_stats.json").exists():
        print("already done: %s (delete the folder to rebuild)" % out)
        print((out / "tile_stats.json").read_text(encoding="utf-8"))
        return 0
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(
            "An incomplete tile directory exists at %s; move it aside or use a new work directory."
            % out
        )
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)

    stats = {}
    for split in ("train", "val"):
        files = read_list(root / (split + ".txt"))
        tiles, empty = [], []
        for f in files:
            made = cut(f, args.tile, args.overlap, out / "images", out / "labels")
            if not made:
                empty.append(f.name)
            tiles.extend(made)
        body = NL.join(str(p) for p in tiles)
        (out / (split + ".txt")).write_text(body + (NL if body else ""), encoding="utf-8")
        stats[split] = {"images": len(files), "tiles": len(tiles),
                        "images_without_tiles": len(empty), "first_without_tiles": empty[:5]}
        print("%s: %d images -> %d tiles" % (split, len(files), len(tiles)))
        if empty:
            print("  note: %d image(s) produced no tile, first: %s" % (len(empty), empty[:5]))

    yaml_lines = [
        "path: %s" % out.resolve(),
        "train: train.txt",
        "val: val.txt",
        "names:",
        "  0: fruit",
    ]
    (out / "data.yaml").write_text(NL.join(yaml_lines) + NL, encoding="utf-8")
    (out / "tile_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
