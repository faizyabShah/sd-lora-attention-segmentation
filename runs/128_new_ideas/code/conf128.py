import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.argv = ["x", "/home/shafa/sg_comp/tmp/cs/xc7f", "^(E|R|Zavg_g)$"]
import xcs3 as X
if __name__ == "__main__":
    files = sorted(Path(sys.argv[1]).glob("*.npz"))
    with Pool(16) as p:
        R = p.map(X.one, files)
    P = {f"{k} {d}": v for (k, d), v in X.summarise(R).items()}
    print(len(files), "fresh images")
    for k in ("R t55", "E isg", "E bgc", "Zavg_g isg", "Zavg_g bgc"):
        I, U, t1 = P[k]; print(f"  {k:12s} Task2 {X.miou(I.sum(0), U.sum(0)):5.1f}  Task1 {t1:5.1f}")
    rng = np.random.default_rng(0); n = len(files)
    def diff(a, b):
        IA, UA, _ = P[a]; IB, UB, _ = P[b]; d = X.miou(IA.sum(0), UA.sum(0)) - X.miou(IB.sum(0), UB.sum(0)); bs = []
        for _ in range(2000):
            j = rng.integers(0, n, n); bs.append(X.miou(IA[j].sum(0), UA[j].sum(0)) - X.miou(IB[j].sum(0), UB[j].sum(0)))
        lo, hi = np.percentile(bs, [2.5, 97.5]); print(f"  {a} − {b}: {d:+.1f} [{lo:+.1f}, {hi:+.1f}]")
    print("PRIMARY:"); diff("Zavg_g isg", "E isg")
    print("secondary:"); diff("Zavg_g bgc", "E bgc"); diff("Zavg_g isg", "R t55"); diff("E isg", "R t55")
