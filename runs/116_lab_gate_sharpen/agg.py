# Lab 116 aggregate: class-macro mIoU per dev group, difference vs inc with 95% image bootstrap (1000)
import json, sys, numpy as np
from pathlib import Path
W = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/shafa/sg_comp/lab116")
VAR = json.load(open(W / "variants.json")); ref = sys.argv[2] if len(sys.argv) > 2 else "inc"
I = json.load(open("/home/shafa/sg_comp/jc_sd94/dev94/items.json")); I = [x for x in I if (W / "res" / f"{x['id']}.npy").exists()]
A = np.stack([np.load(W / "res" / f"{x['id']}.npy") for x in I]).astype(float)  # [n, V, 3]
col = np.array([x["col"] for x in I]); cls = np.array([x["cls"] for x in I]); img = np.array([x["img"] for x in I])
rng = np.random.default_rng(0)


def miou(a, c):
    u = np.unique(c); return np.mean([a[c == k, 0].sum() / max(a[c == k].sum(), 1) for k in u])


print(f"{len(I)} items; ref {ref}")
groups = [("voc", col == "voc"), ("context", col == "context"), ("coco VOC cl.", col == "coco"), ("coco dev30", col == "coco60d")]
ri = VAR.index(ref)
for gname, gm in groups:
    if gm.sum() == 0:
        continue
    ims = np.unique(img[gm]); idx = {k: np.where(gm & (img == k))[0] for k in ims}
    boots = [np.concatenate([idx[k] for k in rng.choice(ims, len(ims))]) for _ in range(1000)]
    print(f"\n{gname} ({gm.sum()} items)")
    base = miou(A[gm, ri], cls[gm]); bb = np.array([miou(A[b, ri], cls[b]) for b in boots])
    for vi, v in enumerate(VAR):
        m = miou(A[gm, vi], cls[gm])
        if vi == ri:
            print(f"  {v:10s} {100*m:5.1f}"); continue
        d = np.array([miou(A[b, vi], cls[b]) for b in boots]) - bb
        print(f"  {v:10s} {100*m:5.1f}  {100*(m-base):+5.1f} [{100*np.percentile(d,2.5):+.1f}, {100*np.percentile(d,97.5):+.1f}]")
