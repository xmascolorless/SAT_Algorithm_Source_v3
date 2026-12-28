"""04 汇总：对照表 + 配对自助法。"""
import argparse
import glob
import json
import os

from metrics import bootstrap_delta


def load(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--pair", nargs=2, action="append", default=[])
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--out", default="summary_scalealign_v2.md")
    a = ap.parse_args()

    cache, lines = {}, []
    for fp in sorted(glob.glob(os.path.join(a.results, "*.json"))):
        tag = os.path.splitext(os.path.basename(fp))[0]
        cache[tag] = load(fp)

    lines.append("| 运行 | 类 | 模式 | full pooled | full macro | ≥45px pooled | ≥45px macro | 切片/图 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for tag, d in cache.items():
        s = d["summary"]
        lines.append("| %s | %s | %s | %.4f | %.4f | %.4f | %.4f | %.1f |" % (
            tag, s["cls"], s["mode"], s["full"]["pooled_ap50"], s["full"]["macro_ap50"],
            s["ge45"]["pooled_ap50"], s["ge45"]["macro_ap50"], s.get("slices_mean", 0.0)))
    print("\n".join(lines))

    for ta, tb in a.pair:
        if ta not in cache or tb not in cache:
            print("skip %s / %s (缺失)" % (ta, tb))
            continue
        ra, rb = cache[ta]["records"], cache[tb]["records"]
        if len(ra) != len(rb):
            print("skip %s / %s (图数不同)" % (ta, tb))
            continue
        for cal in ("full", "ge45"):
            m, lo, hi = bootstrap_delta(ra, rb, cal, "macro", a.n_boot)
            m2, lo2, hi2 = bootstrap_delta(ra, rb, cal, "pooled", a.n_boot)
            line = ("%s − %s [%s]: macro %+.4f [%+.4f, %+.4f]; pooled %+.4f [%+.4f, %+.4f]"
                    % (ta, tb, cal, m, lo, hi, m2, lo2, hi2))
            print(line)
            lines.append("")
            lines.append(line)

    with open(a.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("saved", a.out)


if __name__ == "__main__":
    main()
