"""Run 60 diag 01 (exploratory): why D1 loses to V0 on run 58's generated maps. CPU only, saved maps."""
import sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
W = Path("/home/shafa/sg_comp/jc_eval43/d158")
THR = np.round(np.arange(0.05, 0.96, 0.05), 2)
NAMES = ("u-|V0", "u-|D1", "uHL|seed", "uHL|V0", "uHL|D1")

def mm(x):
    lo, hi = x.min(), x.max(); return (x - lo) / max(hi - lo, 1e-12)

def up(x, hw):
    return F.interpolate(torch.from_numpy(np.ascontiguousarray(x, np.float32))[None, None], size=hw, mode="bilinear",
                         align_corners=False)[0, 0].numpy()

for ds in ("voc", "coco"):
    fs = sorted(f for f in (W / ds).glob("*.npz") if ".tmp" not in f.name)
    rec = []
    for f in fs:
        z = np.load(f); names = [str(n) for n in z["names"]]; t = z["truth"].astype(bool); ta = t.mean()
        r = {"cls": str(z["cls"]), "ta": ta}
        for nm in NAMES:
            x = up(mm(z["maps"][names.index(nm)].astype(np.float32)), t.shape)
            P = x[None] >= THR[:, None, None]
            r[nm + "I"] = (P & t).sum((1, 2)); r[nm + "U"] = (P | t).sum((1, 2)); r[nm + "A"] = P.sum((1, 2))
            r[nm + "in"] = x[t].mean() if t.any() else np.nan; r[nm + "out"] = x[~t].mean() if (~t).any() else np.nan
            r[nm + "mean"] = x.mean()
        rec.append(r)
    cls = np.array([r["cls"] for r in rec]); ta = np.array([r["ta"] for r in rec]); C = sorted(set(cls))
    def miou(nm, mask=None):
        mask = np.ones(len(rec), bool) if mask is None else mask
        I = np.stack([r[nm + "I"] for r in rec]); U = np.stack([r[nm + "U"] for r in rec])
        out = [];
        for c in C:
            k = (cls == c) & mask
            if k.any(): out.append(I[k].sum(0) / U[k].sum(0))
        return np.mean(out, 0)
    print(f"\n===== {ds}: {len(rec)} images; true area: median {np.median(ta):.3f}, <5% {np.mean(ta<.05):.2f}, >30% {np.mean(ta>.3):.2f}")
    t55 = list(THR).index(0.55)
    print("map        mIoU@0.55  best thr  mIoU@best | area/true  prec  rec | in   out  mean (normalised map)")
    for nm in NAMES:
        m = miou(nm); I = np.stack([r[nm + "I"] for r in rec]).astype(float); A = np.stack([r[nm + "A"] for r in rec]).astype(float)
        T = ta * 512 * 512
        pr = np.nanmean(I[:, t55] / np.maximum(A[:, t55], 1)); rc = np.mean(I[:, t55] / T); ar = np.median(A[:, t55] / T)
        print(f"{nm:10s} {m[t55]:.3f}      {THR[m.argmax()]:.2f}      {m.max():.3f}    | {ar:.2f}      {pr:.2f}  {rc:.2f} | "
              f"{np.nanmean([r[nm+'in'] for r in rec]):.2f} {np.nanmean([r[nm+'out'] for r in rec]):.2f} {np.mean([r[nm+'mean'] for r in rec]):.2f}")
    print("D1-V0 (gated) by true-area bin, class-macro at 0.55; also at each method's own best threshold over the set")
    for lo, hi in ((0, .05), (.05, .15), (.15, .3), (.3, .5), (.5, 1.01)):
        k = (ta >= lo) & (ta < hi)
        if k.sum() < 5: continue
        a, b = miou("uHL|D1", k), miou("uHL|V0", k)
        print(f"  area {lo:.2f}-{hi:.2f} n={k.sum():4d}: V0 {b[t55]:.3f} D1 {a[t55]:.3f} Δ {a[t55]-b[t55]:+.3f} | "
              f"best V0 {b.max():.3f}@{THR[b.argmax()]:.2f} D1 {a.max():.3f}@{THR[a.argmax()]:.2f}")
    d = []
    for c in C:
        k = cls == c; a, b = miou("uHL|D1", k), miou("uHL|V0", k); d.append((a[t55] - b[t55], c, k.sum(), np.median(ta[k])))
    d.sort()
    print("per class Δ D1-V0 (worst 6 / best 4):", "; ".join(f"{c} {x:+.3f} n{n} a{m:.2f}" for x, c, n, m in d[:6] + d[-4:]))
    print("mIoU curve over thresholds (gated):")
    for nm in ("uHL|V0", "uHL|D1"):
        print(f"  {nm:8s} " + " ".join(f"{v:.3f}" for v in miou(nm)))
    print("  thr      " + " ".join(f"{t:5.2f}" for t in THR))
