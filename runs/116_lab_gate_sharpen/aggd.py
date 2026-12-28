# Lab 116d: threshold as a function of a label-free signal; 2-fold cross-fitting over images (honest within dev94)
import json, numpy as np
from pathlib import Path
W = Path("/home/shafa/sg_comp/lab116d"); THS = [0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75]; T55 = THS.index(0.55)
SN = ["gmean", "keepmass", "keeptop", "corr_lh", "corr_lh_g", "fg_frac", "low_frac"]
I = json.load(open("/home/shafa/sg_comp/jc_sd94/dev94/items.json")); I = [x for x in I if (W / "res" / f"{x['id']}.npy").exists()]
A = np.stack([np.load(W / "res" / f"{x['id']}.npy") for x in I]).astype(float).reshape(len(I), 2, len(THS), 3)
Sx = np.stack([np.load(W / "res" / f"{x['id']}.stats.npy") for x in I])
col = np.array([x["col"] for x in I]); cls = np.array([x["cls"] for x in I]); img = np.array([x["img"] for x in I])
G = [("voc", col == "voc"), ("context", col == "context"), ("cocoV", col == "coco"), ("coco30", col == "coco60d")]


def miou(a, c):
    return np.mean([a[c == k, 0].sum() / max(a[c == k].sum(), 1) for k in np.unique(c)])


def row(a, m=None):
    m = np.ones(len(a), bool) if m is None else m
    return [100 * miou(a[g & m], cls[g & m]) for _, g in G]


print(len(I), "items")
for v in (0, 1):
    print(["inc", "g2"][v], " ".join(f"t{t}:{np.mean(row(A[:, v, i])):.1f}" for i, t in enumerate(THS)))
# rule: per signal, B bins by quantile; per bin choose (variant, threshold) maximising mean-of-groups on fold A; apply to fold B
ims = np.unique(img); rng = np.random.default_rng(0); res = []
for rep in range(5):
    perm = rng.permutation(ims); fa = np.isin(img, perm[: len(perm) // 2])
    for j, n in enumerate(SN):
        for nb in (2, 3, 4):
            qs = np.quantile(Sx[fa, j], np.linspace(0, 1, nb + 1)[1:-1]); b = np.digitize(Sx[:, j], qs)
            for vset in ((0,), (0, 1)):
                pick = {}
                for k in range(nb):
                    best = None
                    for v in vset:
                        for ti in range(len(THS)):
                            B = A[:, 0, T55].copy(); sel = (b == k); B[sel] = A[sel, v, ti]
                            sc = np.mean(row(B, fa))
                            if best is None or sc > best[0]:
                                best = (sc, v, ti)
                    pick[k] = best[1:]
                B = A[:, 0, T55].copy()
                for k, (v, ti) in pick.items():
                    B[b == k] = A[b == k, v, ti]
                d = np.array(row(B, ~fa)) - np.array(row(A[:, 0, T55], ~fa))
                res.append((n, nb, len(vset), rep, d.mean(), d.min(), tuple(round(x, 1) for x in d), {k: (["inc", "g2"][v], THS[ti]) for k, (v, ti) in pick.items()}))
import collections
agg = collections.defaultdict(list)
for r in res:
    agg[(r[0], r[1], r[2])].append(r)
print("\nheld-out-fold gain, mean over 5 random image splits (mean of groups, worst group):")
rows = sorted(((np.mean([r[4] for r in v]), np.mean([r[5] for r in v]), k, v[0][7]) for k, v in agg.items()), key=lambda z: -z[0])
for m, w, k, p in rows[:12]:
    print(f"  {m:+.2f} worst {w:+.2f}  signal {k[0]} bins {k[1]} variants {'inc+g2' if k[2] == 2 else 'inc'}  e.g. {p}")
