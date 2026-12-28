# Run 117 dev screen aggregate (PLAN.md primary) + per-word descriptive
import json, numpy as np
from pathlib import Path
W = Path("/home/shafa/sg_comp/jc_ref117/screen")
DEV94 = Path("/home/shafa/sg_comp/jc_sd94/dev94")
I = [dict(x, set="dev94") for x in json.load(open(DEV94 / "items.json"))] + [dict(x, set="lab116c") for x in json.load(open("/home/shafa/sg_comp/lab116c/items.json"))]
I = [x for x in I if (W / f"{x['set']}_{x['id']}.npy").exists()]
A = np.stack([np.load(W / f"{x['set']}_{x['id']}.npy") for x in I]).astype(float)       # [n, 2, 3]
col = np.array([x["col"] for x in I]); cls = np.array([x["cls"] for x in I]); img = np.array([x["set"] + x["img"] for x in I])
G = [("VOC", col == "voc"), ("Context", col == "context"), ("COCO VOC cl.", col == "coco"), ("COCO 30 dev", col == "coco60d")]
rng = np.random.default_rng(117)


def miou(a, c):
    return np.mean([a[c == k, 0].sum() / max(a[c == k].sum(), 1) for k in np.unique(c)])


print(f"{len(I)} items (dev94 {sum(x['set'] == 'dev94' for x in I)}, lab116c {sum(x['set'] == 'lab116c' for x in I)})")
rows, bd = [], []
for g, m in G:
    ims = np.unique(img[m]); idx = {k: np.where(m & (img == k))[0] for k in ims}
    B = [np.concatenate([idx[k] for k in rng.choice(ims, len(ims))]) for _ in range(1000)]
    o, n = 100 * miou(A[m, 0], cls[m]), 100 * miou(A[m, 1], cls[m])
    d = np.array([100 * (miou(A[b, 1], cls[b]) - miou(A[b, 0], cls[b])) for b in B]); bd.append(d)
    rows.append((g, o, n, n - o, np.percentile(d, 2.5), np.percentile(d, 97.5), int(m.sum())))
print("| group | items | old | new | new − old [95%] |\n|---|---:|---:|---:|---|")
for g, o, n, d, lo, hi, k in rows:
    print(f"| {g} | {k} | {o:.1f} | {n:.1f} | {d:+.1f} [{lo:+.1f}, {hi:+.1f}] |")
mb = np.mean(bd, 0); md = np.mean([r[3] for r in rows]); lo = np.percentile(mb, 2.5); worst = min(r[3] for r in rows)
ok = lo > 0 and worst >= -0.5
print(f"\n**Primary: mean of groups {md:+.2f} [{lo:+.2f}, {np.percentile(mb, 97.5):+.2f}], worst group {worst:+.1f} → {'PASSED' if ok else 'FAILED'}**")
for s in ("dev94", "lab116c"):
    m0 = np.array([x["set"] == s for x in I])
    print(f"  {s}: " + " ".join(f"{g} {100 * (miou(A[m & m0, 1], cls[m & m0]) - miou(A[m & m0, 0], cls[m & m0])):+.1f}" for g, m in G if (m & m0).any()))
# per word (COCO words), descriptive
print("\nper-word IoU difference (COCO groups, words with >= 10 items), largest changes:")
cc = (col == "coco") | (col == "coco60d"); pw = []
for k in np.unique(cls[cc]):
    m = cc & (cls == k)
    if m.sum() >= 10:
        pw.append((100 * (miou(A[m, 1], cls[m]) - miou(A[m, 0], cls[m])), k, int(m.sum())))
pw.sort()
print("  " + ", ".join(f"{k.split(':')[-1]} {d:+.1f} ({n})" for d, k, n in pw[:8]) + "  ...  " + ", ".join(f"{k.split(':')[-1]} {d:+.1f} ({n})" for d, k, n in pw[-8:]))
