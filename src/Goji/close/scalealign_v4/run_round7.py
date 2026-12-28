"""第七轮：给两个关键格补种子（123 / 2024），检验"最密档切片略胜"能否重复。

  tile    切片 1024、batch 4、6000 步，seed 123/2024
  direct  整图 2048、batch 4、6000 步，seed 123/2024
  report  逐种子对比 + 密度分档 + 判定

需与 train.py / evaluate.py 同目录（scalealign_v4）。
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
SEEDS = (42, 123, 2024)


def wpath(base, name):
    for p in (os.path.join(base, "runs_scalealign", name, "weights", "best.pt"),
              os.path.join(base, "runs_scalealign", "detect", name, "weights", "best.pt")):
        if os.path.exists(p):
            return p
    hits = glob.glob(os.path.join(base, "runs_scalealign", "**", name, "weights", "best.pt"),
                     recursive=True)
    return hits[0] if hits else None


def tag(seed, kind):
    if seed == 42:
        return "T1024_b4" if kind == "tile" else "A0_direct2048"
    return ("T1024_b4_s%d" % seed) if kind == "tile" else ("A0_direct2048_s%d" % seed)


def load_rec(base, t):
    p = os.path.join(base, "results", t + ".json")
    if not os.path.exists(p):
        return None
    d = json.load(open(p, encoding="utf-8"))
    return {"summary": d["summary"],
            "per_image": {r["image"]: (r["per_image"]["full"]["n_gt"],
                                       r["per_image"]["full"]["ap50"])
                          for r in d["records"]}}


class R:
    def __init__(self, a):
        self.a, self.base = a, a.base
        self.logs = os.path.join(HERE, "logs_round7")
        os.makedirs(self.logs, exist_ok=True)
        self.sf = os.path.join(HERE, "state_round7.json")
        self.state = json.load(open(self.sf, encoding="utf-8")) if os.path.exists(self.sf) else {}

    def run(self, name, args, outputs):
        outs = [o if os.path.isabs(o) else os.path.join(self.base, o) for o in outputs]
        if not self.a.force and all(os.path.exists(o) for o in outs):
            print("[skip] %s" % name, flush=True)
            return True
        cmd = [PY, os.path.join(HERE, args[0])] + args[1:]
        print("[run ] %s" % name, flush=True)
        t0 = time.time()
        log = os.path.join(self.logs, name + ".log")
        with open(log, "w", encoding="utf-8", errors="replace") as f:
            p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=self.base)
        ok = p.returncode == 0
        self.state[name] = {"ok": ok, "seconds": round(time.time() - t0, 1),
                            "cmd": " ".join(cmd), "log": log,
                            "when": time.strftime("%Y-%m-%d %H:%M:%S")}
        json.dump(self.state, open(self.sf, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        if not ok:
            print("[FAIL] %s -> %s" % (name, log), flush=True)
            tail = open(log, encoding="utf-8", errors="replace").read().strip().splitlines()[-8:]
            print("\n".join(tail), flush=True)
        return ok

    def phase_tile(self):
        for seed in (123, 2024):
            if not self.run("train_T1024_s%d" % seed,
                            ["train.py", "--data", self.a.data, "--split", self.a.split,
                             "--cls", "close", "--arm", "A1", "--seed", str(seed),
                             "--batch", str(self.a.tile_batch), "--tile-size", "1024",
                             "--tiles-per-image", "8", "--tag-suffix", "_b4"],
                            ["work_scalealign/train_summary_A1_close_s%d_b4.json" % seed]):
                return False
            w = wpath(self.base, "A1_close_s%d_b4" % seed)
            if not w:
                print("[FAIL] 找不到 A1_close_s%d_b4 权重" % seed, flush=True)
                return False
            if not self.run("eval_T1024_s%d" % seed,
                            ["evaluate.py", "--data", self.a.data, "--split", self.a.split,
                             "--cls", "close", "--mode", "uniform", "--weights", w,
                             "--tile-size", "1024", "--tag", tag(seed, "tile")],
                            ["results/%s.json" % tag(seed, "tile")]):
                return False
        return True

    def phase_direct(self):
        for seed in (123, 2024):
            if not self.run("train_A0_2048_s%d" % seed,
                            ["train.py", "--data", self.a.data, "--split", self.a.split,
                             "--cls", "close", "--arm", "A0", "--seed", str(seed),
                             "--batch", str(self.a.direct_batch),
                             "--epochs", str(self.a.direct_epochs), "--a0-imgsz", "2048",
                             "--tag-suffix", "_r2048"],
                            ["work_scalealign/train_summary_A0_close_s%d_r2048.json" % seed]):
                return False
            w = wpath(self.base, "A0_close_s%d_r2048" % seed)
            if not w:
                print("[FAIL] 找不到 A0_close_s%d_r2048 权重" % seed, flush=True)
                return False
            if not self.run("eval_A0_2048_s%d" % seed,
                            ["evaluate.py", "--data", self.a.data, "--split", self.a.split,
                             "--cls", "close", "--mode", "direct", "--weights", w,
                             "--imgsz", "2048", "--tag", tag(seed, "direct")],
                            ["results/%s.json" % tag(seed, "direct")]):
                return False
        return True

    def report(self):
        b = self.base
        data = {}
        for kind in ("tile", "direct"):
            for seed in SEEDS:
                d = load_rec(b, tag(seed, kind))
                if d:
                    data[(kind, seed)] = d
        print("\n[数据] 已就绪 %d/6" % len(data))

        pooled = {"tile": [], "direct": []}
        macro = {"tile": [], "direct": []}
        print("\n[逐种子] pooled / macro（close test）")
        for seed in SEEDS:
            t, d = data.get(("tile", seed)), data.get(("direct", seed))
            if not (t and d):
                continue
            pt = t["summary"]["full"]["pooled_ap50"]
            pd_ = d["summary"]["full"]["pooled_ap50"]
            mt = t["summary"]["full"]["macro_ap50"]
            md = d["summary"]["full"]["macro_ap50"]
            pooled["tile"].append(pt)
            pooled["direct"].append(pd_)
            macro["tile"].append(mt)
            macro["direct"].append(md)
            print("  seed %-5d 切片 %.4f / %.4f   直推 %.4f / %.4f   Δpooled %+.4f  Δmacro %+.4f"
                  % (seed, pt, mt, pd_, md, pt - pd_, mt - md))

        out = {}
        n = len(pooled["tile"])
        if n >= 2:
            delta_p = float(np.mean(np.array(pooled["tile"]) - np.array(pooled["direct"])))
            delta_m = float(np.mean(np.array(macro["tile"]) - np.array(macro["direct"])))
            out["S1_seed_stability"] = {
                "tile_sd": round(float(np.std(pooled["tile"], ddof=1)), 4),
                "direct_sd": round(float(np.std(pooled["direct"], ddof=1)), 4),
                "n_seeds": n}
            out["S2_mean_delta"] = {
                "pooled": round(delta_p, 4), "macro": round(delta_m, 4),
                "verdict": ("同预算下池化口径精度相当" if abs(delta_p) <= 0.02
                            else "池化口径存在系统差")}

        common = None
        for d in data.values():
            s = set(d["per_image"])
            common = s if common is None else (common & s)
        if common and len(data) == 6:
            rows = []
            for img in common:
                g = data[("tile", 42)]["per_image"][img][0]
                st = float(np.mean([data[("tile", s_)]["per_image"][img][1] for s_ in SEEDS]))
                sd = float(np.mean([data[("direct", s_)]["per_image"][img][1] for s_ in SEEDS]))
                rows.append((g, st, sd, img))
            rows.sort()
            q = max(1, len(rows) // 4)
            lo, hi = rows[:q], rows[-q:]
            hi_img = [r[3] for r in hi]
            per_seed = []
            for s_ in SEEDS:
                dt = float(np.mean([data[("tile", s_)]["per_image"][i][1] for i in hi_img]))
                dd = float(np.mean([data[("direct", s_)]["per_image"][i][1] for i in hi_img]))
                per_seed.append(round(dt - dd, 4))
            out["S3_density_bins"] = {
                "low_gt_max": lo[-1][0],
                "low_delta_mean3": round(float(np.mean([r[1] - r[2] for r in lo])), 4),
                "high_gt_min": hi[0][0],
                "high_delta_mean3": round(float(np.mean([r[1] - r[2] for r in hi])), 4),
                "high_delta_per_seed": per_seed,
                "high_slice_wins": int(sum(1 for x in per_seed if x > 0))}

        print("\n[判定]")
        for k, v in out.items():
            print("  %-20s %s" % (k, json.dumps(v, ensure_ascii=False)))
        json.dump(out, open(os.path.join(HERE, "verify_round7.json"), "w"),
                  ensure_ascii=False, indent=1)
        return out

    def pack(self):
        out = os.path.join(HERE, time.strftime("deliver_round7_%Y%m%d_%H%M.zip"))
        items = [os.path.join(HERE, p) for p in ("state_round7.json", "verify_round7.json")]
        for seed in (123, 2024):
            for k in ("tile", "direct"):
                items.append(os.path.join(self.base, "results", tag(seed, k) + ".json"))
            items += glob.glob(os.path.join(self.base, "work_scalealign",
                                            "train_summary_*_s%d_*.json" % seed))
        items += glob.glob(os.path.join(self.logs, "*.log"))
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            for it in items:
                if os.path.isfile(it):
                    z.write(it, os.path.basename(it))
        print("\n[pack] %s (%d files)" % (out, len(z.namelist())), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--base", default=os.path.dirname(HERE))
    ap.add_argument("--phase", default="all", choices=["tile", "direct", "report", "all"])
    ap.add_argument("--tile-batch", type=int, default=4)
    ap.add_argument("--direct-batch", type=int, default=4,
                    help="显存不足可降为 2，并把 --direct-epochs 设为 150 以保持 6000 步")
    ap.add_argument("--direct-epochs", type=int, default=300)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    a.data, a.split, a.base = map(os.path.abspath, (a.data, a.split, a.base))
    if not os.path.isdir(os.path.join(a.base, "runs_scalealign")):
        print("[STOP] %s 下没有 runs_scalealign" % a.base, flush=True)
        return 2
    r = R(a)
    if a.phase in ("all", "tile") and not r.phase_tile():
        return 1
    if a.phase in ("all", "direct") and not r.phase_direct():
        return 1
    if a.phase in ("all", "report"):
        r.report()
        r.pack()
    print("\ndone.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
