"""Score run 124 variants: standard 21-class mIoU with the true class list (Task 2) and the paper task (Task 1).
usage: python xcs.py <dir> <guided 0/1> [variant regex]"""
import re, sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np
from PIL import Image
sys.path.insert(0, "/home/shafa/sg_comp/tmp/cs")
from voc_mc import VOC

DIR = Path(sys.argv[1]); GUIDED = sys.argv[2] == "1"; PAT = re.compile(sys.argv[3] if len(sys.argv) > 3 else ".")
DEC = {"t55": lambda mx: mx >= 0.55, "t45": lambda mx: mx >= 0.45, "t35": lambda mx: mx >= 0.35, "isg": lambda mx: mx > (1 - mx) ** 2}


def one(f):
    import jc_score44 as S44
    from jc_d166 import guided
    st = S44.st; iid = f.stem; z = np.load(f); cls = z["cls"]
    gt = np.asarray(Image.open(VOC / f"SegmentationClass/{iid}.png")); H, W = gt.shape; v = gt != 255
    img = np.asarray(Image.open(VOC / f"JPEGImages/{iid}.jpg").convert("RGB")) if GUIDED else None
    out = {}
    for k in z.files:
        if k == "cls" or not PAT.search(k):
            continue
        M = []
        for m in z[k].astype(np.float32):
            u = st.up(st.mm(m.reshape(64, 64)), (H, W)); M.append(guided(u, img) if GUIDED else u)
        M = np.stack(M); am = M.argmax(0); mx = M.max(0)
        for dn, rule in DEC.items():
            L = np.zeros((H, W), np.uint8); fg = rule(mx)
            for j, c in enumerate(cls):
                L[(am == j) & fg] = c + 1
            I = np.zeros(21); U = np.zeros(21)
            for c in range(21):
                p = (L == c) & v; t = gt == c; I[c] = (p & t).sum(); U[c] = (p | t).sum()
            t1 = {}
            for j, c in enumerate(cls):                               # paper task: binary per class at the decoder's threshold
                t = gt == c + 1
                if t.mean() >= 0.01:
                    p = rule(M[j]) & v; t1[int(c)] = (p & t).sum() / max((p | t).sum(), 1)
            out[(k, dn)] = (I, U, t1)
    return out


if __name__ == "__main__":
    files = sorted(DIR.glob("*.npz"))
    with Pool(16) as p:
        R = p.map(one, files)
    rows = []
    for key in R[0]:
        I = sum(r[key][0] for r in R); U = sum(r[key][1] for r in R)
        t1 = {}
        for r in R:
            for c, x in r[key][2].items():
                t1.setdefault(c, []).append(x)
        rows.append((100 * np.mean(I / np.maximum(U, 1)), 100 * np.mean([np.mean(x) for x in t1.values()]), key))
    print(f"{len(files)} images, guided={GUIDED}")
    for m2, m1, (k, dn) in sorted(rows, reverse=True):
        print(f"{k:14s} {dn:4s}  Task2 {m2:5.1f}  Task1 {m1:5.1f}")
