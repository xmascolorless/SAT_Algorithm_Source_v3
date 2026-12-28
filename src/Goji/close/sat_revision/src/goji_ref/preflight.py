"""Check split membership, annotations, and object-edge summaries."""
import argparse
import json
import os
import sys

import numpy as np

from tilelib import edge_px, find_image, imread, label_file, read_yolo_label, to_xyxy

EXPECT = {"close": {"train": 80, "val": 21, "test": 14},
          "wide": {"train": 34, "val": 6, "test": 5}}
TOTAL_BOXES = 69564
GLOBAL_MEDIAN = 29.64
GLOBAL_P10 = 9.58
GLOBAL_MEAN = 44.57
CLOSE_MEDIAN = 75.73
WIDE_MEDIAN = 23.26
WIDE_LT45 = 91.36


def name_of(item):
    if isinstance(item, str):
        return os.path.splitext(os.path.basename(item))[0]
    for k in ("name", "stem", "file", "image", "id"):
        if k in item:
            return os.path.splitext(os.path.basename(str(item[k])))[0]
    raise ValueError("cannot resolve image name from %r" % (item,))


def names_of_node(node):
    """split 节点可能是 list，也可能是 {n_units, n_images, images:[...]}。"""
    if isinstance(node, list):
        return [name_of(x) for x in node]
    if isinstance(node, dict):
        for key in ("images", "names", "files", "items", "list"):
            if isinstance(node.get(key), list):
                return [name_of(x) for x in node[key]]
        raise ValueError("split node has no image list; keys=%s" % list(node))
    raise ValueError("unexpected split node type: %r" % type(node))


def load_split(path):
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    if "close" not in d or "wide" not in d:
        raise ValueError("split json must contain 'close' and 'wide'")
    out = {}
    for cls in ("close", "wide"):
        out[cls] = {}
        for part in ("train", "val", "test"):
            out[cls][part] = names_of_node(d[cls][part])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", default="preflight_report.json")
    a = ap.parse_args()

    split = load_split(a.split)
    problems = []
    per_class = {"close": [], "wide": []}
    counts = {}

    for cls in ("close", "wide"):
        counts[cls] = {}
        for part in ("train", "val", "test"):
            names = split[cls][part]
            counts[cls][part] = len(names)
            if len(names) != EXPECT[cls][part]:
                problems.append("%s/%s: %d images, expected %d" % (cls, part, len(names), EXPECT[cls][part]))
            for stem in names:
                try:
                    img = imread(find_image(a.data, cls, part, stem))
                except FileNotFoundError as e:
                    problems.append(str(e))
                    continue
                H, W = img.shape[:2]
                boxes = read_yolo_label(label_file(a.data, cls, part, stem))
                if not boxes:
                    problems.append("empty label: %s/%s/%s" % (cls, part, stem))
                    continue
                per_class[cls].extend(edge_px(to_xyxy(boxes, W, H)))

    all_edges = np.asarray(per_class["close"] + per_class["wide"], dtype=float)
    report = {
        "data": os.path.abspath(a.data),
        "split": os.path.abspath(a.split),
        "splits": counts,
        "boxes": {
            "total": int(all_edges.size),
            "median": round(float(np.median(all_edges)), 2) if all_edges.size else None,
            "p10": round(float(np.percentile(all_edges, 10)), 2) if all_edges.size else None,
            "mean": round(float(all_edges.mean()), 2) if all_edges.size else None,
        },
    }
    for cls in ("close", "wide"):
        arr = np.asarray(per_class[cls], dtype=float)
        report["boxes"][cls] = {
            "n": int(arr.size),
            "median": round(float(np.median(arr)), 2) if arr.size else None,
            "share_lt45": round(float((arr < 45).mean() * 100), 2) if arr.size else None,
        }

    if report["boxes"]["total"] != TOTAL_BOXES:
        problems.append("total boxes %d != %d" % (report["boxes"]["total"], TOTAL_BOXES))
    if abs((report["boxes"]["median"] or 0) - GLOBAL_MEDIAN) > 0.02:
        problems.append("global median edge %s != %.2f" % (report["boxes"]["median"], GLOBAL_MEDIAN))
    if abs((report["boxes"]["p10"] or 0) - GLOBAL_P10) > 0.02:
        problems.append("global p10 %s != %.2f" % (report["boxes"]["p10"], GLOBAL_P10))
    if abs((report["boxes"]["mean"] or 0) - GLOBAL_MEAN) > 0.05:
        problems.append("global mean edge %s != %.2f" % (report["boxes"]["mean"], GLOBAL_MEAN))
    close_median = report["boxes"]["close"]["median"]
    if close_median is not None and abs(close_median - CLOSE_MEDIAN) > 0.02:
        problems.append("close median edge %.2fpx != %.2fpx" % (close_median, CLOSE_MEDIAN))
    wide_median = report["boxes"]["wide"]["median"]
    if wide_median is not None and abs(wide_median - WIDE_MEDIAN) > 0.02:
        problems.append("wide median edge %.2fpx != %.2fpx" % (wide_median, WIDE_MEDIAN))
    wide_share = report["boxes"]["wide"]["share_lt45"]
    if wide_share is not None and abs(wide_share - WIDE_LT45) > 0.5:
        problems.append("wide share<45px %.2f%% != %.1f%%" % (wide_share, WIDE_LT45))

    report["problems"] = problems
    report["status"] = "PASS" if not problems else "FAIL"
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)

    print("splits:", json.dumps(counts, ensure_ascii=False))
    print("boxes :", json.dumps(report["boxes"], ensure_ascii=False))
    print("STATUS:", report["status"])
    for p in problems[:20]:
        print("  -", p)
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
