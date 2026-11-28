"""Lab 01 (dev): where do V0 and RWR fail per column and size? precision / recall, threshold sweep (in-sample)."""
import sys; sys.path.insert(0, "scripts")
import numpy as np, torch
from lab54_lib import *
X = load_set("dev"); print(len(X), "items")
TH = [0.35, 0.45, 0.55, 0.65, 0.75]
F = {"seed": lambda it: it.seed(), "V0": lambda it: it.V0(it.seed()), "RWR": lambda it: it.rwr(it.seed()),
     "V0 no gate": lambda it: it.V0(it.seed(None)), "RWR no gate": lambda it: it.rwr(it.seed(None)),
     "refV0": lambda it: it.d["ref"]["uL|V0"].float().reshape(-1), "refRWR": lambda it: it.d["ref"]["uL|RWR"].float().reshape(-1)}
BS = {t: Board(X) for t in TH}; stats = []
with torch.no_grad():
    for x in X:
        it = Item(x, "dev"); M = {k: f(it) for k, f in F.items()}
        for t in TH:
            for k, m in M.items():
                BS[t].add(k, x["id"], it.counts(m, t))
        c0, c1 = it.counts(M["V0"]), it.counts(M["RWR"])
        stats.append((x["col"], x["area"] < SMALL, *c0, *c1, int(it.t.sum())))
        del it
B = BS[0.55]; show(B, list(F))
print("\nthreshold sweep (mIoU):")
for k in ("V0", "RWR", "seed"):
    print(k, " ".join(f"{t}:{BS[t].miou(k):.3f}" for t in TH))
print("\nprecision / recall / wrong-object fp share (pooled pixels) per column x size:")
S = np.array([s[2:] for s in stats], float); cols = np.array([s[0] for s in stats]); sm = np.array([s[1] for s in stats])
for c in COLS:
    for z in (True, False):
        r = S[(cols == c) & (sm == z)]
        if len(r) == 0: continue
        for nm, o in (("V0", 0), ("RWR", 4)):
            tp, fp, fn, fo = r[:, o:o + 4].sum(0)
            print(f"{c:8s} {'small' if z else 'large':5s} n={len(r):3d} {nm:4s} P {tp/(tp+fp):.2f} R {tp/(tp+fn):.2f} "
                  f"fp-on-other {fo/max(fp,1):.2f}")
