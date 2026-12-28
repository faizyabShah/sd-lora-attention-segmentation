# Lab 116c confirmation (registered in runs/116_lab_gate_sharpen/PLAN.md): R40 primary, R30/R50/always-g2 secondary
import json, numpy as np
from pathlib import Path
W = Path("/home/shafa/sg_comp/lab116c")
I = json.load(open(W / "items.json")); I = [x for x in I if (W / "res" / f"{x['id']}.npy").exists()]
A = np.stack([np.load(W / "res" / f"{x['id']}.npy") for x in I]).astype(float)       # [n, 2(inc, g2), 3]
lf = np.array([np.load(W / "res" / f"{x['id']}.stats.npy")[6] for x in I])
col = np.array([x["col"] for x in I]); cls = np.array([x["cls"] for x in I]); img = np.array([x["img"] for x in I])
G = [("VOC", col == "voc"), ("Context", col == "context"), ("COCO VOC cl.", col == "coco"), ("COCO 30 dev", col == "coco60d")]
arms = {"inc": A[:, 0], "always g2": A[:, 1]}
for nm, th in (("R30", 0.0510), ("R40", 0.0681), ("R50", 0.0859)):
    arms[nm] = np.where((lf < th)[:, None], A[:, 1], A[:, 0])
rng = np.random.default_rng(116)


def miou(a, c):
    return np.mean([a[c == k, 0].sum() / max(a[c == k].sum(), 1) for k in np.unique(c)])


print(f"{len(I)} items")
boot = {}
for gname, m in G:
    ims = np.unique(img[m]); idx = {k: np.where(m & (img == k))[0] for k in ims}
    boot[gname] = [np.concatenate([idx[k] for k in rng.choice(ims, len(ims))]) for _ in range(1000)]
print("| arm | " + " | ".join(g for g, _ in G) + " | mean of groups |")
for a, v in arms.items():
    vals = [100 * miou(v[m], cls[m]) for _, m in G]
    if a == "inc":
        base = vals; print(f"| inc | " + " | ".join(f"{x:.1f}" for x in vals) + f" | {np.mean(vals):.1f} |"); continue
    d = [x - b for x, b in zip(vals, base)]
    bd = np.mean([[100 * (miou(v[b], cls[b]) - miou(arms['inc'][b], cls[b])) for b in boot[g]] for g, _ in G], 0)
    print(f"| {a} − inc | " + " | ".join(f"{x:+.1f}" for x in d) + f" | {np.mean(d):+.2f} [{np.percentile(bd, 2.5):+.2f}, {np.percentile(bd, 97.5):+.2f}] |")
    if a == "R40":
        ok = np.percentile(bd, 2.5) > 0 and min(d) >= -0.5
        print(f"\n**Primary R40: mean {np.mean(d):+.2f}, lower bound {np.percentile(bd, 2.5):+.2f}, worst group {min(d):+.1f} → {'PASSED' if ok else 'FAILED'}**\n")
print("share of items switched to g2:", {nm: round(float((lf < th).mean()), 2) for nm, th in (("R30", 0.0510), ("R40", 0.0681), ("R50", 0.0859))})
