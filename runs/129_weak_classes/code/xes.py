import sys, json
from multiprocessing import Pool
from pathlib import Path
import numpy as np
D = sys.argv[1]; sys.argv = ["x", D, "."]
import xcs3 as X
NAMES = ["bg"] + json.load(open("/home/shafa/sg_comp/jc_real44/items.json"))["classes"]["voc"]
FOC = [NAMES.index(c) for c in ("sheep", "chair", "tv", "bus", "dining table", "sofa")]
if __name__ == "__main__":
    files = sorted(Path(D).glob("*.npz"))
    with Pool(16) as p:
        R = p.map(X.one, files)
    P = X.summarise(R)
    print(len(files), "images;  per-class IoU: " + " ".join(NAMES[c][:6] for c in FOC))
    for (k, d), (I, U, t1) in sorted(P.items(), key=lambda x: (x[0][1], -X.miou(x[1][0].sum(0), x[1][1].sum(0)))):
        if d not in ("isg", "bgc"):
            continue
        iu = I.sum(0) / np.maximum(U.sum(0), 1)
        print(f"  {k:9s} {d:4s} Task2 {X.miou(I.sum(0), U.sum(0)):5.1f}  Task1 {t1:5.1f} | " + " ".join(f"{100*iu[c]:5.1f}" for c in FOC))
