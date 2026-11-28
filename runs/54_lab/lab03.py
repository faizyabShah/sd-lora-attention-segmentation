"""Lab 03 (dev): headroom oracles; two-class label propagation (foreground vs background seeds) on the attention graph."""
import sys; sys.path.insert(0, "scripts")
import numpy as np, torch
from lab54_lib import *
X = load_set("dev"); TH = np.round(np.arange(0.2, 0.91, 0.05), 2)
B = Board(X); OR = {}
def two(it, s, hi, lo, tau, a, base=None):
    """fg seed = s >= quantile hi (weighted by s), bg seed = s <= quantile lo; each walk normalised by its seed mass."""
    qh, ql = torch.quantile(s, hi), torch.quantile(s, lo)
    f = s * (s >= qh); b = (s <= ql).float()
    rf = it.rwr(f / f.sum(), tau, a); rb = it.rwr(b / b.sum(), tau, a)
    return rf / (rf + rb + 1e-12)
GR = [(hi, lo, tau, a) for hi in (0.9, 0.97) for lo in (0.5, 0.7) for tau in (0.6, 1.0) for a in (0.9, 0.99)]
with torch.no_grad():
    for x in X:
        it = Item(x, "dev"); s = it.seed(); M = {"V0": it.V0(s), "RWR": it.rwr(s)}
        for g in GR:
            M["two %.2f/%.1f t%.1f a%.2f" % g] = two(it, s, *g)
        for k, m in M.items():
            B.add(k, x["id"], it.counts(m))
        for k in ("V0", "RWR"):
            c = [it.counts(M[k], t) for t in TH]; iou = [tp / max(tp + fp + fn, 1) for tp, fp, fn, _ in c]
            OR.setdefault(k, {})[x["id"]] = (c[int(np.argmax(iou))], float(TH[int(np.argmax(iou))]))
        # also raw-ratio read-out at 0.5 for the best-guess setting
        r = two(it, s, 0.97, 0.7, 0.6, 0.99); u = (r >= 0.5).float(); B.add("two .97/.7 t.6 a.99 @ratio .5", x["id"], it.counts(u if u.max() > 0 else r))
        del it
for k in OR:
    for xid, (c, t) in OR[k].items():
        B.add(f"{k} oracle thr", xid, c)
    for xid in OR["V0"]:
        a, b = OR["V0"][xid][0], OR["RWR"][xid][0]
    print(k, "oracle thr median", np.median([t for _, t in OR[k].values()]),
          "IQR", np.percentile([t for _, t in OR[k].values()], [25, 75]))
for xid in OR["V0"]:   # per item better of V0 / RWR at 0.55
    a, b = B.r["V0"][xid], B.r["RWR"][xid]
    B.add("best of V0/RWR", xid, a if a[0] / max(sum(a[:3]), 1) >= b[0] / max(sum(b[:3]), 1) else b)
show(B, list(B.r))
