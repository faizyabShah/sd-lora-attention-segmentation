import sys, os, random
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.argv = ["x", "/home/shafa/sg_comp/tmp/cs/xc5", "."]
import xcs3 as X
sys.path.insert(0, "/home/shafa/sg_comp/tmp/cs")
VOC = Path("/home/shafa/sd-lora-attention-segmentation/datasets/voc2012/VOCdevkit/VOC2012")
ids = (VOC / "ImageSets/Segmentation/train.txt").read_text().split(); random.Random(2026).shuffle(ids)
SUB = {"100-200": set(ids[100:200]), "200-300": set(ids[200:300]), "300-400": set(ids[300:400])}
if __name__ == "__main__":
    files = sorted(Path(sys.argv[1]).glob("*.npz"))
    with Pool(16) as p:
        R = p.map(X.one, files)
    names = [f.stem for f in files]
    P = {f"{k} {d}": v for (k, d), v in X.summarise(R).items()}
    arms = [f"{w}{n} {d}" for w in ("R", "E") for n in ("n0", "avg4") for d in ("t55", "isg", "bgc")]
    print(len(files), "images (VOC train 100-400)")
    print(f"  {'arm':12s} {'pooled':>7s} " + " ".join(f"{s:>8s}" for s in SUB) + "   Task1")
    for k in arms:
        I, U, t1 = P[k]; row = [X.miou(I.sum(0), U.sum(0))]
        for s in SUB.values():
            m = np.array([n in s for n in names]); row.append(X.miou(I[m].sum(0), U[m].sum(0)))
        print(f"  {k:12s} " + " ".join(f"{x:7.1f}" for x in row) + f"   {t1:5.1f}")
    rng = np.random.default_rng(0); n = len(files)
    def diff(a, b):
        IA, UA, _ = P[a]; IB, UB, _ = P[b]; d = X.miou(IA.sum(0), UA.sum(0)) - X.miou(IB.sum(0), UB.sum(0)); bs = []
        for _ in range(2000):
            j = rng.integers(0, n, n); bs.append(X.miou(IA[j].sum(0), UA[j].sum(0)) - X.miou(IB[j].sum(0), UB[j].sum(0)))
        lo, hi = np.percentile(bs, [2.5, 97.5]); print(f"  {a} − {b}: {d:+.1f} [{lo:+.1f}, {hi:+.1f}]")
    print("1 walk swap:"); diff("En0 isg", "Rn0 isg")
    print("2 background class:"); diff("En0 bgc", "En0 isg"); diff("Rn0 bgc", "Rn0 t55")
    print("3 noise averaging:"); diff("Eavg4 isg", "En0 isg"); diff("Ravg4 t55", "Rn0 t55")
    print("vs ours as now:")
    for a in ("Eavg4 bgc", "Ravg4 bgc", "Eavg4 isg", "Ravg4 isg"):
        diff(a, "Rn0 t55")
