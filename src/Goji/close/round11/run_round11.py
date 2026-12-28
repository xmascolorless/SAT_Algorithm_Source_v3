#!/usr/bin/env python
"""Evaluate scale sensitivity while holding the model family and inference route fixed."""

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
PACKAGE_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
PY = sys.executable
N_IMG = 14
_SELFTEST = False


def log(msg):
    print(msg, flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(p):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(p, obj):
    os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def weights(base, name):
    """name may be a run under runs_scalealign, or a path relative to base."""
    for p in (os.path.join(base, "runs_scalealign", name, "weights", "best.pt"),
              os.path.join(base, "runs_scalealign", "detect", name, "weights", "best.pt"),
              os.path.join(base, name.replace("/", os.sep), "weights", "best.pt")):
        if os.path.exists(p):
            return p
    return None


def same_weight(path, name):
    """Separator-insensitive containment test, so Windows paths match POSIX names."""
    if not path:
        return False
    norm = path.replace("\\", "/")
    return name.replace("\\", "/") in norm


# ------------------------------------------------------------------ 计划
def plan():
    """(tag, weights_name, mode, imgsz, tile_size, tile_imgsz, seed, family, scale)"""
    if _SELFTEST:
        return [
            ("W_at2048_s42", "A0_close_s42_r2048", "direct", 2048, None, None, 42, "W", 1.0),
            ("W_at640_s42", "A0_close_s42_r2048", "direct", 640, None, None, 42, "W", 0.3125),
            ("T_at1024_s42", "A1_close_s42_b4", "uniform", 640, 1024, 1024, 42, "T", 1.0),
            ("T_at512_s42", "A1_close_s42_b4", "uniform", 640, 1024, 512, 42, "T", 0.5),
            ("U_at640_s42", "A0_close_s42", "direct", 640, None, None, 42, "U", 1.0),
        ]
    runs = []
    for seed in (42, 123, 2024):
        w = "A0_close_s%d_r2048" % seed
        for size in (2048, 1536, 1280, 1024, 640):
            runs.append(("W_at%d_s%d" % (size, seed), w, "direct", size, None, None, seed,
                         "W", size / 2048.0))
    for seed in (42, 123, 2024):
        w = "A1_close_s%d_b4" % seed
        for size in (1024, 768, 640, 512, 1280):
            runs.append(("T_at%d_s%d" % (size, seed), w, "uniform", 640, 1024, size, seed,
                         "T", size / 1024.0))
    for size in (640, 1024, 1280, 2048):
        runs.append(("U_at%d_s42" % size, "runs_v2/close/s0_seed42", "direct", size, None, None,
                     42, "U", size / 640.0))
    return runs


def run_cmd(tag, cmd, log_dir):
    os.makedirs(log_dir, exist_ok=True)
    lp = os.path.join(log_dir, "round11_%s.log" % tag)
    t0 = time.time()
    with open(lp, "w", encoding="utf-8", errors="replace") as lf:
        lf.write(" ".join(cmd) + "\n\n")
        lf.flush()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                cwd=HERE, text=True, encoding="utf-8", errors="replace")
        tail = []
        for line in proc.stdout:
            lf.write(line)
            tail.append(line.rstrip())
            if len(tail) > 30:
                tail.pop(0)
        proc.wait()
    dt = time.time() - t0
    if proc.returncode != 0:
        log("[FAIL] %s exit=%d" % (tag, proc.returncode))
        for line in tail[-12:]:
            log("   " + line)
        return False, dt
    log("[ ok ] %-16s %5.1fs" % (tag, dt))
    return True, dt


# ------------------------------------------------------------------ 阶段
def phase_precheck(a):
    items = []

    def add(name, ok, detail=""):
        items.append({"check": name, "ok": bool(ok), "detail": detail})
        log(("[ ok ] " if ok else "[FAIL] ") + name + (" — " + detail if detail else ""))

    add("python", True, sys.version.split()[0])
    for mod in ("ultralytics", "torch", "cv2"):
        try:
            m = __import__(mod)
            add(mod, True, getattr(m, "__version__", "?"))
        except Exception as exc:  # noqa: BLE001
            add(mod, False, str(exc))
    for _tag, w, *_ in plan():
        p = weights(a.base, w)
        if p is None:
            add("weights %s" % w, False, "not found under runs_scalealign/%s" % w)
        else:
            add("weights %s" % w, True, p)
    for p, what in ((a.data, "dataset"), (a.split, "split json")):
        add(what, os.path.exists(p), p)
    ok = all(x["ok"] for x in items)
    os.makedirs(a.outdir, exist_ok=True)
    write_json(os.path.join(a.outdir, "precheck_round11.json"), {"items": items, "ok": ok})
    log("\nprecheck: %s" % ("PASS" if ok else "FAIL"))
    return ok


def matches_config(d, w, imgsz, timgsz, n_img):
    """结果文件必须与计划里的权重、尺寸、图数完全一致，否则重跑。"""
    try:
        s = d["summary"]
    except Exception:  # noqa: BLE001
        return False
    if s.get("n_images") != n_img:
        return False
    if s.get("imgsz") != imgsz:
        return False
    if timgsz is not None and s.get("tile_imgsz") != timgsz:
        return False
    return same_weight(s.get("weights"), w)


def phase_sweep(a):
    res = os.path.join(a.base, "results")
    os.makedirs(res, exist_ok=True)
    total = len(plan())
    for i, (tag, w, mode, imgsz, tile, timgsz, _seed, _fam, _sc) in enumerate(plan(), 1):
        out = os.path.join(res, tag + ".json")
        if os.path.exists(out) and not a.force:
            if matches_config(read_json(out), w, imgsz, timgsz, a.n_img):
                log("[skip] %s (%d/%d)" % (tag, i, total))
                continue
            log("[redo] %s 已存在但配置不符（权重/尺寸/图数），重跑" % tag)
        cmd = [PY, os.path.join(HERE, "evaluate.py"),
               "--data", a.data, "--split", a.split, "--cls", "close", "--part", "test",
               "--mode", mode, "--weights", weights(a.base, w), "--imgsz", str(imgsz),
               "--tag", tag, "--outdir", res]
        if tile:
            cmd += ["--tile-size", str(tile), "--tile-imgsz", str(timgsz)]
        log("(%d/%d) %s" % (i, total, tag))
        ok, _ = run_cmd(tag, cmd, os.path.join(a.base, "logs"))
        if not ok:
            return False
    return True


def ap_of(base, tag):
    p = os.path.join(base, "results", tag + ".json")
    if not os.path.exists(p):
        return None
    return read_json(p)["summary"]


def phase_summary(a):
    rows, missing = [], 0
    for tag, _w, _m, _i, _t, _ti, seed, fam, sc in plan():
        s = ap_of(a.base, tag)
        if s is None:
            missing += 1
            continue
        rows.append({"tag": tag, "family": fam, "seed": seed, "scale": round(sc, 3),
                     "imgsz": s["imgsz"], "tile_imgsz": s.get("tile_imgsz"),
                     "pooled": s["full"]["pooled_ap50"], "macro": s["full"]["macro_ap50"],
                     "slices": s.get("slices_mean")})

    # 每个家族在每个尺度上对三种子取均值
    grid = {}
    for r in rows:
        grid.setdefault((r["family"], r["scale"]), []).append(r)
    table = []
    for (fam, sc), rs in sorted(grid.items()):
        pooled = [x["pooled"] for x in rs]
        table.append({"family": fam, "scale": sc, "n_seeds": len(rs),
                      "pooled_mean": statistics.mean(pooled),
                      "pooled_min": min(pooled), "pooled_max": max(pooled),
                      "macro_mean": statistics.mean([x["macro"] for x in rs])})

    def at(fam, scale):
        for t in table:
            if t["family"] == fam and abs(t["scale"] - scale) < 1e-6:
                return t
        return None

    verdict = {}
    w_matched = at("W", 1.0)
    w_half = at("W", 0.5)      # 2048-trained weights evaluated at 1024
    w_third = at("W", 0.3125)  # 2048-trained weights evaluated at 640
    t_matched, t_half, t_125 = at("T", 1.0), at("T", 0.5), at("T", 1.25)
    u_matched, u_top = at("U", 1.0), at("U", 3.2)
    if w_matched and w_third:
        verdict["S1a_whole_at_640"] = {
            "drop": w_matched["pooled_mean"] - w_third["pooled_mean"],
            "pass": (w_matched["pooled_mean"] - w_third["pooled_mean"]) >= 0.10,
            "rule": "AP(2048) - AP(640) >= 0.10, both arms whole-image",
        }
    if w_matched and w_half:
        verdict["S1a2_whole_at_1024"] = {
            "drop": w_matched["pooled_mean"] - w_half["pooled_mean"],
            "pass": (w_matched["pooled_mean"] - w_half["pooled_mean"]) >= 0.05,
            "rule": "AP(2048) - AP(1024) >= 0.05, both arms whole-image",
        }
    if t_matched and t_half:
        verdict["S1b_tiled_at_512"] = {
            "drop": t_matched["pooled_mean"] - t_half["pooled_mean"],
            "pass": (t_matched["pooled_mean"] - t_half["pooled_mean"]) >= 0.10,
            "rule": "AP(1024) - AP(512) >= 0.10, both arms tiled",
        }
    if t_matched and t_half and t_125:
        down = t_matched["pooled_mean"] - t_half["pooled_mean"]
        upc = t_matched["pooled_mean"] - t_125["pooled_mean"]
        verdict["S2_asymmetry_tiled"] = {"down_drop": down, "up_drop": upc,
                                         "pass": down > upc,
                                         "rule": "within tiled arms, 0.5x drop exceeds 1.25x drop"}
    if u_matched and u_top:
        verdict["S4_upscale_tolerated"] = {
            "gain": u_top["pooled_mean"] - u_matched["pooled_mean"],
            "pass": (u_top["pooled_mean"] - u_matched["pooled_mean"]) >= -0.03,
            "rule": "a 640-trained model evaluated at 2048 loses at most 0.03 AP",
        }
    if w_matched:
        best = max(table, key=lambda t: t["pooled_mean"] if t["family"] == "W" else -1)
        verdict["S3_matched_is_best_whole"] = {"best_scale": best["scale"],
                                               "pass": abs(best["scale"] - 1.0) < 1e-6}

    os.makedirs(a.outdir, exist_ok=True)
    write_json(os.path.join(a.outdir, "summary_round11.json"),
               {"rows": rows, "table": table, "verdict": verdict, "missing": missing})
    log("\n%-4s %-6s %-8s %8s %8s %13s" % ("fam", "scale", "n_seeds", "pooled", "macro", "range"))
    for t in sorted(table, key=lambda x: (x["family"], x["scale"])):
        log("%-4s %-6.2f %-8d %8.3f %8.3f   %.3f-%.3f"
            % (t["family"], t["scale"], t["n_seeds"], t["pooled_mean"], t["macro_mean"],
               t["pooled_min"], t["pooled_max"]))
    log("")
    for k, v in verdict.items():
        log("%-28s %s" % (k, "PASS" if v["pass"] else "FAIL"))
    return missing == 0


def _ap(scores, tps, n_gt):
    pairs = sorted(zip(scores, tps), key=lambda x: -x[0])
    if not pairs or not n_gt:
        return 0.0
    tp = fp = 0
    rec, pre = [], []
    for _s, f in pairs:
        tp += 1 if f else 0
        fp += 0 if f else 1
        rec.append(tp / n_gt)
        pre.append(tp / max(tp + fp, 1))
    for i in range(len(pre) - 2, -1, -1):
        pre[i] = max(pre[i], pre[i + 1])
    mr, mp = [0.0] + rec + [1.0], [0.0] + pre + [0.0]
    return sum((mr[i + 1] - mr[i]) * mp[i + 1] for i in range(len(mr) - 1) if mr[i + 1] != mr[i])


def phase_verify(a):
    items = []

    def add(name, ok, detail=""):
        items.append({"check": name, "ok": bool(ok), "detail": detail})
        log(("[ ok ] " if ok else "[FAIL] ") + name + (" — " + detail if detail else ""))

    for tag, wt, _mode, imgsz, _tile, timgsz, _seed, _fam, _sc in plan():
        s = ap_of(a.base, tag)
        if s is None:
            add("%s exists" % tag, False, "missing")
            continue
        d = read_json(os.path.join(a.base, "results", tag + ".json"))
        add("%s images" % tag, s.get("n_images") == a.n_img, "n=%s" % s.get("n_images"))
        add("%s config" % tag, matches_config(d, wt, imgsz, timgsz, a.n_img),
            "weights~%s imgsz=%s tile_imgsz=%s" % (wt, imgsz, timgsz))
        ap = _ap([x for r in d["records"] for x in r["arrays"]["full"]["scores"]],
                 [x for r in d["records"] for x in r["arrays"]["full"]["tp"]],
                 s["full"]["n_gt"])
        add("%s AP reproducible" % tag, abs(ap - s["full"]["pooled_ap50"]) < 1e-6,
            "%.6f vs %.6f" % (ap, s["full"]["pooled_ap50"]))
    # 已知答案校验：这两格与存档结果完全同权同参，必须复现（合成自检跳过）
    for tag, expect in (() if _SELFTEST else
                        (("W_at2048_s42", 0.8683908589089498),
                         ("T_at1024_s42", 0.8580010411535418))):
        s2 = ap_of(a.base, tag)
        if s2:
            got = s2["full"]["pooled_ap50"]
            add("KAT %s" % tag, abs(got - expect) <= 0.002,
                "got %.4f, archived %.4f, |d|=%.4f (tol 0.002)" % (got, expect, abs(got - expect)))
    gt = {ap_of(a.base, t)["full"]["n_gt"] for t, *_ in plan() if ap_of(a.base, t)}
    add("GT identical across arms", len(gt) == 1, str(sorted(gt)))
    ok = all(x["ok"] for x in items)
    os.makedirs(a.outdir, exist_ok=True)
    write_json(os.path.join(a.outdir, "verify_round11.json"),
               {"items": items, "ok": ok, "checked_at": datetime.now().isoformat(timespec="seconds")})
    log("\nverify: %s (%d checks)" % ("PASS" if ok else "FAIL", len(items)))
    return ok


def phase_selftest(a):
    """合成 3 张图，用 yolov8n 把整条链路（含 tile-imgsz）跑通。"""
    global _SELFTEST
    _SELFTEST = True
    import shutil
    import cv2
    import numpy as np

    root = a.selftest_dir
    if os.path.isdir(root) and os.listdir(root):
        raise FileExistsError("Self-test directory must be empty: %s" % root)
    os.makedirs(root, exist_ok=True)
    model = os.path.join(a.base, "yolov8n.pt")
    if not os.path.exists(model):
        model = os.path.join(HERE, "yolov8n.pt")
    if not os.path.exists(model):
        log("[FAIL] selftest needs yolov8n.pt in --base or package dir")
        return False

    data = os.path.join(root, "yolo_dataset")
    names = ["SELFTEST_a", "SELFTEST_b", "SELFTEST_c"]
    os.makedirs(os.path.join(data, "close", "images", "test"), exist_ok=True)
    os.makedirs(os.path.join(data, "close", "labels", "test"), exist_ok=True)
    rng = np.random.default_rng(1)
    for i, n in enumerate(names):
        img = (rng.random((720, 1080, 3)) * 255).astype(np.uint8)
        cv2.imwrite(os.path.join(data, "close", "images", "test", n + ".jpg"), img)
        rows = ["0 %.4f %.4f %.03f %.03f" % (0.1 + 0.06 * k, 0.3, 0.04, 0.04) for k in range(6 + i)]
        open(os.path.join(data, "close", "labels", "test", n + ".txt"), "w").write("\n".join(rows) + "\n")
    split = os.path.join(root, "split.json")
    write_json(split, {"close": {"train": [], "val": [], "test": names},
                       "wide": {"train": [], "val": [], "test": []}})
    base = os.path.join(root, "base")
    for _tag, w, *_ in plan():
        d = os.path.join(base, "runs_scalealign", w, "weights")
        os.makedirs(d, exist_ok=True)
        if not os.path.exists(os.path.join(d, "best.pt")):
            shutil.copy2(model, os.path.join(d, "best.pt"))
    os.makedirs(os.path.join(base, "results"), exist_ok=True)

    a.base, a.data, a.split = base, data, split
    a.n_img = len(names)
    log("=== selftest fixture: %s ===" % root)
    for step in (phase_precheck, phase_sweep, phase_summary, phase_verify):
        if not step(a):
            log("[FAIL] selftest stopped at %s" % step.__name__)
            return False
    log("\n[selftest] PASS")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--base",
        default=os.environ.get("SAT_RUN_ROOT", os.path.join(PACKAGE_ROOT, "runs", "scale_sensitivity")),
    )
    ap.add_argument(
        "--data",
        default=os.environ.get("SAT_GOJI_DATA_ROOT", os.path.join(PACKAGE_ROOT, "data", "goji")),
    )
    ap.add_argument(
        "--split",
        default=os.environ.get(
            "SAT_GOJI_SPLIT_JSON",
            os.path.join(PACKAGE_ROOT, "data", "splits", "dataset_split_by_class.json"),
        ),
    )
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--selftest-dir", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--n-img", type=int, default=N_IMG)
    ap.add_argument("--phase", default="all",
                    choices=["precheck", "sweep", "summary", "verify", "selftest", "all"])
    a = ap.parse_args()
    if a.outdir is None:
        a.outdir = os.path.join(a.base, "reports")
    if a.selftest_dir is None:
        a.selftest_dir = os.path.join(a.base, "selftest")
    for k in ("base", "data", "split", "outdir", "selftest_dir"):
        setattr(a, k, os.path.abspath(os.path.expanduser(getattr(a, k))))

    t0 = time.time()
    if a.phase == "selftest":
        sys.exit(0 if phase_selftest(a) else 1)
    if a.phase in ("all", "precheck") and not phase_precheck(a):
        sys.exit(2)
    if a.phase in ("all", "sweep") and not phase_sweep(a):
        sys.exit(3)
    if a.phase in ("all", "summary") and not phase_summary(a):
        sys.exit(3)
    if a.phase in ("all", "verify") and not phase_verify(a):
        sys.exit(4)
    log("\n[done] %.1f min" % ((time.time() - t0) / 60.0))


if __name__ == "__main__":
    main()
