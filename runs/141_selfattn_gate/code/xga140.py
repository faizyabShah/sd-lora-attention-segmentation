"""Run 140 gate diagnostics (usage: xga140.py <dir> [arm ...]): for each arm's 64-res gate, per listed word:
AUC true-class pixels vs other listed classes' pixels, AUC vs the rest (unlisted / background), mean gate on each,
and the most-leaked (word -> other listed class) pairs. Pixels: area fraction > 0.5 at 64 x 64; ignore excluded."""
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np


def auc(p, n):
    if len(p) == 0 or len(n) == 0:
        return None
    x = np.concatenate([p, n]); r = np.empty(len(x)); o = np.argsort(x, kind="mergesort"); r[o] = np.arange(1, len(x) + 1)
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True); cs = np.cumsum(cnt); avg = cs - (cnt - 1) / 2; r = avg[inv]
    return (r[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n))


def main():
    d = Path(sys.argv[1]); files = sorted(d.glob("*.npz"))
    arms = sys.argv[2:] or [k[2:] for k in np.load(files[0]).files if k.startswith("G_")]
    S = {a: defaultdict(list) for a in arms}; leak = {a: defaultdict(list) for a in arms}
    for f in files:
        z = np.load(f); cls = [str(c) for c in z["cls"]]; gt = z["gt64"].astype(np.float32).reshape(len(cls) + 1, -1)
        ign = gt[-1] > 0.5; tot = gt[:-1].sum(0); rest = (1 - tot - gt[-1]) > 0.5
        for a in arms:
            G = z[f"G_{a}"].astype(np.float32)
            for j, c in enumerate(cls):
                own = (gt[j] > 0.5) & ~ign; oth = ((tot - gt[j]) > 0.5) & ~ign
                if own.sum() == 0:
                    continue
                g = G[j]; S[a]["own"].append(g[own].mean())
                if oth.sum():
                    S[a]["auc_oth"].append(auc(g[own], g[oth])); S[a]["oth"].append(g[oth].mean())
                if rest.sum():
                    S[a]["auc_rest"].append(auc(g[own], g[rest])); S[a]["rest"].append(g[rest].mean())
                for i, c2 in enumerate(cls):
                    if i != j and ((gt[i] > 0.5) & ~ign).sum() >= 4:
                        leak[a][(c, c2)].append(g[(gt[i] > 0.5) & ~ign].mean())
    print(f"{d.name}: {len(files)} images")
    print(f"  {'arm':5s} {'AUC vs other listed':>20s} {'AUC vs rest':>12s} {'gate on own':>12s} {'on other listed':>16s} {'on rest':>8s}")
    for a in arms:
        m = {k: np.mean(v) for k, v in S[a].items()}
        print(f"  {a:5s} {m.get('auc_oth', np.nan):20.3f} {m.get('auc_rest', np.nan):12.3f} {m['own']:12.3f} {m.get('oth', np.nan):16.3f} {m.get('rest', np.nan):8.3f}")
    for a in arms[:1]:
        top = sorted(((np.mean(v), k, len(v)) for k, v in leak[a].items() if len(v) >= 3), reverse=True)[:12]
        print(f"  most-leaked pairs ({a}): gate of word on the other class's pixels (n images)")
        for v, (c, c2), n in top:
            print(f"    {c:>14s} on {c2:<14s} {v:.2f} ({n})")


if __name__ == "__main__":
    main()
