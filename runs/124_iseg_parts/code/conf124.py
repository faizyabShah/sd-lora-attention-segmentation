"""Run 124 fresh-set scoring (frozen PLAN.md)."""
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
D2, DF = Path("/home/shafa/sg_comp/tmp/cs/xc2f"), Path("/home/shafa/sg_comp/tmp/cs/xcf")
sys.argv = ["x", str(D2), "0", "^(S_go0-E8_0.015|S_go0-R|JbE_goc-E8_0.015|S_go0-E4_0.015)$"]
import xcs


def one_f(f):
    xcs.PAT = __import__("re").compile("^(S_go0E|S_no0E|S_go0R|S_no0R)$"); return xcs.one(f)


def miou(I, U):
    return 100 * np.mean(I / np.maximum(U, 1))


if __name__ == "__main__":
    f2 = sorted(D2.glob("*.npz")); ff = sorted(DF.glob("*.npz")); assert [x.name for x in f2] == [x.name for x in ff]
    with Pool(16) as p:
        R2 = p.map(xcs.one, f2); RF = p.map(one_f, ff)
    P = {}
    for R, tag in ((R2, ""), (RF, "[xcf] ")):
        for key in R[0]:
            I = np.stack([r[key][0] for r in R]); U = np.stack([r[key][1] for r in R]); t1 = {}
            for r in R:
                for c, x in r[key][2].items():
                    t1.setdefault(c, []).append(x)
            P[tag + key[0] + " " + key[1]] = (I, U, 100 * np.mean([np.mean(x) for x in t1.values()]))
    print(f"{len(f2)} fresh images (VOC train 200-300)")
    for k in sorted(P):
        I, U, t1 = P[k]; print(f"  {k:32s} Task2 {miou(I.sum(0), U.sum(0)):5.1f}  Task1 {t1:5.1f}")
    rng = np.random.default_rng(0); n = len(f2)
    def diff(a, b):
        IA, UA, _ = P[a]; IB, UB, _ = P[b]; d = miou(IA.sum(0), UA.sum(0)) - miou(IB.sum(0), UB.sum(0)); bs = []
        for _ in range(2000):
            j = rng.integers(0, n, n); bs.append(miou(IA[j].sum(0), UA[j].sum(0)) - miou(IB[j].sum(0), UB[j].sum(0)))
        lo, hi = np.percentile(bs, [2.5, 97.5]); print(f"  {a} − {b}: {d:+.1f} [{lo:+.1f}, {hi:+.1f}]")
    print("PRIMARY (A − B, both background rule):"); diff("S_go0-E8_0.015 isg", "S_go0-R isg")
    print("secondary:")
    diff("S_go0-E8_0.015 isg", "S_go0-R t55")
    diff("[xcf] S_go0E isg", "[xcf] S_no0E isg")
    diff("[xcf] S_go0R isg", "[xcf] S_no0R isg")
    diff("JbE_goc-E8_0.015 isg", "S_go0-R isg")
    diff("S_go0-E4_0.015 t35", "S_go0-R isg"); diff("JbE_goc-E8_0.015 t45", "S_go0-R isg")
