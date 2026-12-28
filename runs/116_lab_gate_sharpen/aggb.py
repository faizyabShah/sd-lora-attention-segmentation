# Lab 116b: variants + per-item label-free signals; per-item switching rules (in-sample, exploratory)
import json, sys, numpy as np
from pathlib import Path
W = Path("/home/shafa/sg_comp/lab116b"); VAR = json.load(open(W / "variants.json"))
SN = ["gmean", "keepmass", "keeptop", "corr_lh", "corr_lh_g", "fg_frac", "low_frac"]
I = json.load(open("/home/shafa/sg_comp/jc_sd94/dev94/items.json")); I = [x for x in I if (W / "res" / f"{x['id']}.npy").exists()]
A = np.stack([np.load(W / "res" / f"{x['id']}.npy") for x in I]).astype(float)
Sx = np.stack([np.load(W / "res" / f"{x['id']}.stats.npy") for x in I])
col = np.array([x["col"] for x in I]); cls = np.array([x["cls"] for x in I]); img = np.array([x["img"] for x in I])
G = [("voc", col == "voc"), ("context", col == "context"), ("cocoV", col == "coco"), ("coco30", col == "coco60d")]


def miou(a, c):
    return np.mean([a[c == k, 0].sum() / max(a[c == k].sum(), 1) for k in np.unique(c)])


def row(a):
    return [100 * miou(a[m], cls[m]) for _, m in G]


print(len(I), "items")
base = row(A[:, 0]); print(f"{'inc':12s} " + " ".join(f"{v:5.1f}" for v in base))
for i, v in enumerate(VAR[1:], 1):
    r = row(A[:, i]); print(f"{v:12s} " + " ".join(f"{x - b:+5.1f}" for x, b in zip(r, base)) + f"   mean {np.mean(r) - np.mean(base):+.2f}")
print("\nsignal means by group:")
for gname, m in G:
    print(f"  {gname:8s} " + " ".join(f"{n} {Sx[m, j].mean():.3f}" for j, n in enumerate(SN)))
# per-item IoU difference vs signal (Spearman)
iou = A[:, :, 0] / np.maximum(A.sum(-1), 1)
from scipy.stats import spearmanr
print("\nSpearman(signal, IoU(variant) - IoU(inc)):")
for i, v in enumerate(VAR[1:], 1):
    print(f"  {v:10s} " + " ".join(f"{n} {spearmanr(Sx[:, j], iou[:, i] - iou[:, 0])[0]:+.2f}" for j, n in enumerate(SN)))
# switching rules: use variant v when signal s (above/below) its q-quantile threshold; report group deltas
print("\nbest switching rules (in-sample, mean over 4 groups):")
best = []
for i, v in enumerate(VAR[1:], 1):
    for j, n in enumerate(SN):
        for q in np.arange(0.1, 0.91, 0.1):
            th = np.quantile(Sx[:, j], q)
            for side in (1, -1):
                use = (side * (Sx[:, j] - th)) > 0
                B = np.where(use[:, None], A[:, i], A[:, 0])
                r = row(B); best.append((np.mean(r) - np.mean(base), min(x - b for x, b in zip(r, base)), v, n, side, round(q, 1), [round(x - b, 1) for x, b in zip(r, base)], use.mean()))
best.sort(key=lambda z: -z[0])
for b in best[:15]:
    print(f"  mean {b[0]:+.2f} worst {b[1]:+.2f}  {b[2]} when {b[3]} {'>' if b[4] > 0 else '<'} q{b[5]} ({100*b[7]:.0f}% items)  {b[6]}")
print("\nbest with worst group >= -0.3:")
for b in [b for b in best if b[1] >= -0.3][:10]:
    print(f"  mean {b[0]:+.2f} worst {b[1]:+.2f}  {b[2]} when {b[3]} {'>' if b[4] > 0 else '<'} q{b[5]} ({100*b[7]:.0f}% items)  {b[6]}")
