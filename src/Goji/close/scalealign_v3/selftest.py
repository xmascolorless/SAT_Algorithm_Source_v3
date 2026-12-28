"""自检：不需要 GPU 与数据集，覆盖几何、解析、口径与指标实现。"""
import json
import os
import tempfile

import numpy as np

from metrics import evaluate_image, macro, pooled
from preflight import load_split, names_of_node
from tilelib import (adaptive_tiles, crop_labels, edge_px, find_image, label_file,
                     part_dirs, uniform_tiles)

FAIL = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + ("  " + detail if detail else ""))
    if not cond:
        FAIL.append(name)


def t_ap():
    gt = [[0, 0, 50, 50], [100, 100, 160, 160]]
    check("perfect -> AP50=1",
          abs(evaluate_image([[0, 0, 50, 50, .9], [100, 100, 160, 160, .8]], gt)["full"]["ap50"] - 1) < 1e-6)
    check("half -> AP50=0.5",
          abs(evaluate_image([[0, 0, 50, 50, .9], [400, 400, 460, 460, .7]], gt)["full"]["ap50"] - .5) < .02)
    check("no pred -> 0", evaluate_image([], gt)["full"]["ap50"] == 0.0)


def t_min_edge():
    # 30x60 的框：min 边 30 < 45，应落在大目标子集之外
    gt = [[0, 0, 30, 60], [50, 50, 160, 160]]
    pred = [[0, 0, 30, 60, .95], [50, 50, 160, 160, .9]]
    out = evaluate_image(pred, gt)
    check("min-edge caliber: 30x60 excluded", out["ge45"]["n_gt"] == 1, str(out["ge45"]["n_gt"]))
    check("min-edge: ge45 AP=1", abs(out["ge45"]["ap50"] - 1) < 1e-6, str(out["ge45"]["ap50"]))
    check("edge_px uses min", edge_px([(0, 0, 0, 30, 60)])[0] == 30)


def t_split_parse():
    node = {"n_units": 70, "n_images": 2, "images": ["IMG_1", "IMG_2"], "total_boxes": 10}
    check("names_of_node reads images field", names_of_node(node) == ["IMG_1", "IMG_2"])
    d = tempfile.mkdtemp()
    p = os.path.join(d, "s.json")
    json.dump({"close": {k: {"images": ["a", "b"]} for k in ("train", "val", "test")},
               "wide": {k: {"images": ["c"]} for k in ("train", "val", "test")}}, open(p, "w"))
    s = load_split(p)
    check("load_split nested dict", s["close"]["train"] == ["a", "b"] and s["wide"]["test"] == ["c"])


def t_layout():
    d = tempfile.mkdtemp()
    os.makedirs(os.path.join(d, "close", "images", "train"))
    os.makedirs(os.path.join(d, "close", "labels", "train"))
    img_dir, lb_dir = part_dirs(d, "close", "train")
    check("part_dirs cls layout", img_dir.endswith(os.path.join("close", "images", "train")))
    open(os.path.join(img_dir, "x.jpg"), "wb").write(b"x")
    open(os.path.join(lb_dir, "x.txt"), "w").write("0 .5 .5 .1 .1\n")
    check("label_file resolves cls layout",
          os.path.exists(label_file(d, "close", "train", "x")) and
          label_file(d, "close", "train", "x").endswith(os.path.join("close", "labels", "train", "x.txt")),
          label_file(d, "close", "train", "x"))
    check("find_image resolves cls layout", find_image(d, "close", "train", "x").endswith("x.jpg"))
    d2 = tempfile.mkdtemp()
    os.makedirs(os.path.join(d2, "images", "train"))
    os.makedirs(os.path.join(d2, "labels", "train"))
    open(os.path.join(d2, "images", "train", "y.jpg"), "wb").write(b"x")
    open(os.path.join(d2, "labels", "train", "y.txt"), "w").write("0 .5 .5 .1 .1\n")
    img_dir2, _ = part_dirs(d2, "close", "train")
    check("part_dirs flat fallback", img_dir2.endswith(os.path.join("images", "train")))
    check("label_file resolves flat layout",
          os.path.exists(label_file(d2, "close", "train", "y")))


def t_tiles():
    t = uniform_tiles(3000, 4000, 768, .25)
    check("tiles in bounds", all(0 <= x0 < x1 <= 4000 and 0 <= y0 < y1 <= 3000 for x0, y0, x1, y1 in t))
    xs = sorted(set(x0 for x0, _, _, _ in t))
    check("stride 576", xs[1] - xs[0] == 576, str(xs[:3]))
    img = np.zeros((2000, 2000, 3), np.uint8)
    img[500:1000, 500:1000] = (0, 0, 255)
    check("adaptive <= uniform", len(adaptive_tiles(img, 768, .25, .15)) <= len(uniform_tiles(2000, 2000, 768, .25)))


def t_crop():
    rows = crop_labels([(0, 10, 10, 30, 30), (0, 900, 900, 1000, 1000)], 0, 0, 500, 500)
    check("crop keeps center-inside only", len(rows) == 1, str(rows))
    check("crop normalised", abs(float(rows[0].split()[1]) - 20 / 500) < 1e-3)


def t_pooling():
    r1 = {"per_image": {"full": {"n_gt": 2, "ap50": 1.0}, "ge45": {"n_gt": 2, "ap50": 1.0}},
          "arrays": {"full": {"scores": [.9, .8], "tp": [True, True]},
                     "ge45": {"scores": [.9, .8], "tp": [True, True]}}}
    r2 = {"per_image": {"full": {"n_gt": 20, "ap50": 0.0}, "ge45": {"n_gt": 20, "ap50": 0.0}},
          "arrays": {"full": {"scores": [.7] * 20, "tp": [False] * 20},
                     "ge45": {"scores": [.7] * 20, "tp": [False] * 20}}}
    check("macro equal-weight", abs(macro([r1, r2], "full") - .5) < 1e-9)
    check("pooled det-weight", pooled([r1, r2], "full") < .5)


if __name__ == "__main__":
    for fn in (t_ap, t_min_edge, t_split_parse, t_layout, t_tiles, t_crop, t_pooling):
        fn()
    print("\n%d failure(s)" % len(FAIL))
    raise SystemExit(1 if FAIL else 0)
