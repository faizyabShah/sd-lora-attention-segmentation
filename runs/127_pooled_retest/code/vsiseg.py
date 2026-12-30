"""Paired: our arms (run 127 capture, images 100-400) vs iSeg as released with the true list (icc / icf / ic3 voc_given)."""
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from PIL import Image
sys.argv = ["x", "/home/shafa/sg_comp/tmp/cs/xc5", "^(Rn0|En0|Eavg4)$"]
import xcs3 as X
VOC = Path("/home/shafa/sd-lora-attention-segmentation/datasets/voc2012/VOCdevkit/VOC2012")
IS = [Path(f"/home/shafa/sg_comp/tmp/cs/{d}/jc_real44/iseg/voc_given") for d in ("icc", "icf", "ic3")]


def iseg(f):
    p = next(d / f.name for d in IS if (d / f.name).exists()); L = np.load(p)["label"]
    gt = np.asarray(Image.open(VOC / f"SegmentationClass/{f.stem}.png")); v = gt != 255
    I, U = X.iu(L, gt, v); t1 = {}
    for c in range(1, 21):
        t = gt == c
        if t.mean() >= 0.01:
            p_ = (L == c) & v; t1[c - 1] = (p_ & t).sum() / max((p_ | t).sum(), 1)
    return {("iSeg", "rel"): (I, U, t1)}


if __name__ == "__main__":
    files = sorted(Path(sys.argv[1]).glob("*.npz"))
    with Pool(16) as p:
        R = p.map(X.one, files); Ri = p.map(iseg, files)
    for r, ri in zip(R, Ri):
        r.update(ri)
    P = {f"{k} {d}": v for (k, d), v in X.summarise(R).items()}
    rng = np.random.default_rng(0); n = len(files)
    for k in ("iSeg rel", "Rn0 t55", "En0 isg", "En0 bgc", "Eavg4 bgc"):
        I, U, t1 = P[k]; print(f"  {k:10s} Task2 {X.miou(I.sum(0), U.sum(0)):5.1f}  Task1 {t1:5.1f}")
    for a in ("Rn0 t55", "En0 isg", "En0 bgc", "Eavg4 bgc"):
        IA, UA, _ = P[a]; IB, UB, _ = P["iSeg rel"]; d = X.miou(IA.sum(0), UA.sum(0)) - X.miou(IB.sum(0), UB.sum(0)); bs = []
        for _ in range(2000):
            j = rng.integers(0, n, n); bs.append(X.miou(IA[j].sum(0), UA[j].sum(0)) - X.miou(IB[j].sum(0), UB[j].sum(0)))
        lo, hi = np.percentile(bs, [2.5, 97.5]); print(f"  {a} − iSeg: {d:+.1f} [{lo:+.1f}, {hi:+.1f}]")
    # per-class IoU (dataset level) for the best arm vs iSeg
    names = ["bg"] + __import__("json").load(open("/home/shafa/sg_comp/jc_real44/items.json"))["classes"]["voc"]
    a, b = P["Eavg4 bgc"], P["iSeg rel"]; ia = a[0].sum(0) / np.maximum(a[1].sum(0), 1); ib = b[0].sum(0) / np.maximum(b[1].sum(0), 1)
    print("  per class (ours best / iSeg / diff):")
    for c in np.argsort(ia - ib):
        print(f"    {names[c]:14s} {100*ia[c]:5.1f} {100*ib[c]:5.1f} {100*(ia[c]-ib[c]):+6.1f}")
