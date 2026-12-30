import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.argv = ["x", "/home/shafa/sg_comp/tmp/cs/xhf", "^(base|jseed|ms|jseed_ms)$"]
import xcs3 as X
if __name__ == "__main__":
    files = sorted(Path(sys.argv[1]).glob("*.npz"))
    with Pool(16) as p:
        R = p.map(X.one, files)
    P = {f"{k} {d}": v for (k, d), v in X.summarise(R).items()}
    print(len(files), "fresh images")
    import json
    NM = ["bg"] + json.load(open("/home/shafa/sg_comp/jc_real44/items.json"))["classes"]["voc"]; FOC = [NM.index(c) for c in ("sheep", "chair", "tv", "bus")]
    for k in ("base bgc", "jseed bgc", "ms bgc", "jseed_ms bgc", "base isg", "jseed_ms isg"):
        I, U, t1 = P[k]; iu = I.sum(0) / np.maximum(U.sum(0), 1)
        print(f"  {k:9s} Task2 {X.miou(I.sum(0), U.sum(0)):5.1f}  Task1 {t1:5.1f} | sheep chair tv bus: " + " ".join(f"{100*iu[c]:5.1f}" for c in FOC))
    rng = np.random.default_rng(0); n = len(files)
    def diff(a, b):
        IA, UA, _ = P[a]; IB, UB, _ = P[b]; d = X.miou(IA.sum(0), UA.sum(0)) - X.miou(IB.sum(0), UB.sum(0)); bs = []
        for _ in range(2000):
            j = rng.integers(0, n, n); bs.append(X.miou(IA[j].sum(0), UA[j].sum(0)) - X.miou(IB[j].sum(0), UB[j].sum(0)))
        lo, hi = np.percentile(bs, [2.5, 97.5]); print(f"  {a} − {b}: {d:+.1f} [{lo:+.1f}, {hi:+.1f}]")
    print("PRIMARY:"); diff("jseed_ms bgc", "base bgc")
    print("secondary:"); diff("jseed bgc", "base bgc"); diff("ms bgc", "base bgc"); diff("jseed_ms isg", "base isg")
