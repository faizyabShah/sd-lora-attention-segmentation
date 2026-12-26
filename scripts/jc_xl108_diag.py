import sys, numpy as np
from pathlib import Path
sys.path.insert(0, "/home/shafa/sd-lora-attention-segmentation/scripts"); sys.path.insert(0, "/home/shafa/sd-lora-attention-segmentation")
import jc_score44 as S44
THR = [round(float(v), 3) for v in S44.THR]; T = THR.index(0.55)
print("thr grid", THR)
B = {"xl": Path("/home/shafa/sg_comp/jc_xl107/eval"), "15": Path("/home/shafa/sg_comp/jc_sd94/sd15/eval")}
def ld(d): return {f.stem: np.load(f) for f in sorted(d.glob("*.npz")) if ".tmp" not in f.name}
def miou(cls, cnt):
    C = np.unique(cls); r = []
    for c in C:
        s = cnt[cls == c]; u = s[:, :3].sum(); r.append(s[:, 0].sum() / u if u else np.nan)
    return np.nanmean(r), dict(zip(C, r))
for s in ("voc", "context", "coco"):
    Z = {k: ld(B[k] / f"scores_real_{s}") for k in B}; ids = sorted(set(Z["xl"]) & set(Z["15"]))
    cls = np.array([str(Z["xl"][i]["cls"]) for i in ids]); area = np.array([float(Z["xl"][i]["area"]) for i in ids])
    print(f"\n=== {s} n={len(ids)}")
    for arm in ("new-n|seed|raw", "new-n|R2|raw", "new-n|R2|g", "new-g|seed|raw", "new-g|R2|g"):
        out = []
        for k in ("15", "xl"):
            A = np.stack([Z[k][i][arm] for i in ids]).astype(float)       # [n, 17, 5]
            m55 = miou(cls, A[:, T])[0]
            # oracle per-item threshold
            iou = A[:, :, 0] / np.maximum(A[:, :, :3].sum(2), 1); best = iou.argmax(1)
            mor = miou(cls, A[np.arange(len(ids)), best])[0]
            # best single global threshold
            mg = max(miou(cls, A[:, t])[0] for t in range(len(THR)))
            fp = A[:, T, 1].sum() / A[:, T, :3].sum(); fn = A[:, T, 2].sum() / A[:, T, :3].sum()
            out.append(f"{k}: @.55 {m55:.3f} glob {mg:.3f} oracle/item {mor:.3f} fp% {fp:.2f} fn% {fn:.2f}")
        print(f"{arm:16s} | " + " | ".join(out))
    # size bins, per-item IoU at .55 R2|g
    for arm in ("new-n|R2|g", "new-g|R2|g"):
        r = []
        for lo, hi in ((0, .02), (.02, .1), (.1, .3), (.3, 1.01)):
            sel = (area >= lo) & (area < hi); v = {}
            for k in ("15", "xl"):
                A = np.stack([Z[k][i][arm][T] for i in np.array(ids)[sel]]).astype(float); v[k] = np.mean(A[:, 0] / np.maximum(A[:, :3].sum(1), 1))
            r.append(f"[{lo:.2f},{hi:.2f}) n={sel.sum()} 15 {v['15']:.3f} xl {v['xl']:.3f} d {v['xl']-v['15']:+.3f}")
        print(arm, "size:", "; ".join(r))
    # class diffs
    for arm in ("new-n|R2|g",):
        a15 = miou(cls, np.stack([Z["15"][i][arm][T] for i in ids]))[1]; axl = miou(cls, np.stack([Z["xl"][i][arm][T] for i in ids]))[1]
        d = sorted(((axl[c] - a15[c], c) for c in a15), key=lambda t: t[0])
        print("worst classes:", ", ".join(f"{c} {v:+.2f}" for v, c in d[:12])); print("best classes:", ", ".join(f"{c} {v:+.2f}" for v, c in d[-8:]))
