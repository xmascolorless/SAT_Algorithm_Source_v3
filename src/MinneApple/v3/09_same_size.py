"""Compare the whole-image 1,280-pixel and tiled 768-pixel arms at matched
median object size at the network input.
"""
import argparse
import json
import math
import statistics
from pathlib import Path

T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
       8: 2.306, 9: 2.262, 10: 2.228}


def load(results, arm):
    out = {}
    for p in sorted(Path(results).glob(arm + "_s*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        out[int(d["seed"])] = d
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    args = ap.parse_args()

    whole = load(args.results, "whole1280")
    tile = load(args.results, "tile768")
    if not whole:
        print("whole1280 results not found; train and evaluate that arm first")
        return 2
    seeds = sorted(set(whole) & set(tile))
    if len(seeds) < 2:
        print("need at least two shared seeds, found %s" % seeds)
        return 2

    ow = whole[seeds[0]]["object_px_at_input"]
    ot = tile[seeds[0]]["object_px_at_input"]
    print("object size at input: whole1280 %.1f px, tile768 %.1f px" % (ow, ot))
    if abs(ow - ot) > 0.5:
        print("  note: the two arms do not see the same object size; "
              "this is not a same-size comparison")
    print()
    print("%-6s %8s %8s %8s" % ("seed", "whole", "tiled", "tile-whole"))
    diffs = []
    for s in seeds:
        w = whole[s]["ap50_test"]
        t = tile[s]["ap50_test"]
        diffs.append(t - w)
        print("%-6d %8.3f %8.3f %+8.3f" % (s, w, t, t - w))

    mean = statistics.mean(diffs)
    sd = statistics.stdev(diffs) if len(diffs) > 1 else 0.0
    half = T95.get(len(diffs) - 1, 1.96) * sd / math.sqrt(len(diffs))
    lo, hi = mean - half, mean + half
    print()
    print("mean difference (tiled - whole) %+0.3f, sd %0.3f, 95%% CI [%+0.3f, %+0.3f]"
          % (mean, sd, lo, hi))

    if lo <= 0 <= hi:
        verdict = "no detectable difference at equal object size"
    elif mean > 0:
        verdict = "tiling ahead at equal object size"
    else:
        verdict = "whole-image ahead at equal object size"
    print("reading: %s" % verdict)
    print("The comparison describes these matched-scale MinneApple settings.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
