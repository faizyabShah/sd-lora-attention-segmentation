"""Where do GT pixels of each class go (ours best vs iSeg), images 100-400."""
import sys, json
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from PIL import Image
sys.argv = ["x", "/home/shafa/sg_comp/tmp/cs/xc5", "x"]
import xcs3 as X, vsiseg as VS
import jc_score44 as S44
VOC = X.VOC
NAMES = ["bg"] + json.load(open("/home/shafa/sg_comp/jc_real44/items.json"))["classes"]["voc"]


def one(f):
    st = S44.st; z = np.load(f); cls = z["cls"]
    gt = np.asarray(Image.open(VOC / f"SegmentationClass/{f.stem}.png")); H, W = gt.shape; v = gt != 255
    k = "Eavg4"; bg = st.up(st.mm(z["_bg_" + k][0].astype(np.float32).reshape(64, 64)), (H, W))
    M = np.stack([st.up(st.mm(m.astype(np.float32).reshape(64, 64)), (H, W)) for m in z[k]]); am = M.argmax(0); mx = M.max(0)
    L = np.zeros((H, W), np.uint8)
    for j, c in enumerate(cls):
        L[(am == j) & (mx > bg)] = c + 1
    p = next(d / f.name for d in VS.IS if (d / f.name).exists()); Li = np.load(p)["label"]
    C = np.zeros((2, 21, 21))
    for i, LL in enumerate((L, Li)):
        np.add.at(C[i], (gt[v].astype(int), LL[v].astype(int)), 1)
    return C


if __name__ == "__main__":
    files = sorted(Path(sys.argv[1]).glob("*.npz"))
    with Pool(16) as p:
        C = sum(p.map(one, files))
    for c in [NAMES.index(x) for x in ("sheep", "chair", "tv", "bus")]:
        for i, nm in enumerate(("ours", "iSeg")):
            row = C[i][c] / C[i][c].sum(); top = np.argsort(-row)[:4]
            fp = C[i][:, c].sum() - C[i][c, c]                       # pixels wrongly labelled c
            print(f"{NAMES[c]:6s} {nm:5s} GT px {int(C[i][c].sum()):7d} -> " + ", ".join(f"{NAMES[t]} {100*row[t]:.0f}%" for t in top)
                  + f" | false-positive px as {NAMES[c]}: {int(fp)} (from " + ", ".join(f"{NAMES[t]} {int(C[i][t, c])}" for t in np.argsort(-C[i][:, c])[:3] if t != c) + ")")
