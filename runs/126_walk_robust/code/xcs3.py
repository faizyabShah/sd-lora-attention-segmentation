"""Score run 125 maps. usage: python xcs3.py <dir> [variant regex] [--perimg out.npz]
Decoders: t35/t45/t55, isg (mx > (1-mx)^2), isg15 / isg3 (powers 1.5 / 3), bgc (background as a walked class from 1 - max gate), bgc8 (bg x0.8)."""
import re, sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np
from PIL import Image
sys.path.insert(0, "/home/shafa/sg_comp/tmp/cs")
from voc_mc import VOC

DIR = Path(sys.argv[1]); PAT = re.compile(sys.argv[2] if len(sys.argv) > 2 else ".")
DEC = {"t35": lambda mx: mx >= 0.35, "t45": lambda mx: mx >= 0.45, "t55": lambda mx: mx >= 0.55,
       "isg": lambda mx: mx > (1 - mx) ** 2, "isg15": lambda mx: mx > (1 - mx) ** 1.5, "isg3": lambda mx: mx > (1 - mx) ** 3}


def iu(L, gt, v):
    I = np.zeros(21); U = np.zeros(21)
    for c in range(21):
        p = (L == c) & v; t = gt == c; I[c] = (p & t).sum(); U[c] = (p | t).sum()
    return I, U


def one(f):
    import jc_score44 as S44
    st = S44.st; z = np.load(f); cls = z["cls"]
    gt = np.asarray(Image.open(VOC / f"SegmentationClass/{f.stem}.png")); H, W = gt.shape; v = gt != 255
    out = {}
    for k in z.files:
        if k.startswith("_") or k == "cls" or not PAT.search(k):
            continue
        bk = "_bgE" if "_bgE" in z.files else "_bg_" + k
        bg = st.up(st.mm(z[bk][0].astype(np.float32).reshape(64, 64)), (H, W))
        M = np.stack([st.up(st.mm(m.astype(np.float32).reshape(64, 64)), (H, W)) for m in z[k]]); am = M.argmax(0); mx = M.max(0)
        rules = {dn: r(mx) for dn, r in DEC.items()}
        rules["bgc"] = mx > bg; rules["bgc8"] = mx > 0.8 * bg
        for dn, fg in rules.items():
            L = np.zeros((H, W), np.uint8)
            for j, c in enumerate(cls):
                L[(am == j) & fg] = c + 1
            I, U = iu(L, gt, v); t1 = {}
            for j, c in enumerate(cls):
                t = gt == c + 1
                if t.mean() >= 0.01:
                    p = (L == c + 1) & v if dn.startswith("bgc") else (DEC[dn](M[j]) & v)
                    t1[int(c)] = (p & t).sum() / max((p | t).sum(), 1)
            out[(k, dn)] = (I, U, t1)
    return out


def summarise(R):
    rows = {}
    for key in R[0]:
        I = np.stack([r[key][0] for r in R]); U = np.stack([r[key][1] for r in R]); t1 = {}
        for r in R:
            for c, x in r[key][2].items():
                t1.setdefault(c, []).append(x)
        rows[key] = (I, U, 100 * np.mean([np.mean(x) for x in t1.values()]))
    return rows


def miou(I, U):
    return 100 * np.mean(I / np.maximum(U, 1))


if __name__ == "__main__":
    files = sorted(DIR.glob("*.npz"))
    with Pool(16) as p:
        R = p.map(one, files)
    rows = summarise(R)
    print(f"{len(files)} images")
    for (k, dn), (I, U, t1) in sorted(rows.items(), key=lambda x: -miou(x[1][0].sum(0), x[1][1].sum(0))):
        print(f"{k:10s} {dn:5s}  Task2 {miou(I.sum(0), U.sum(0)):5.1f}  Task1 {t1:5.1f}")
