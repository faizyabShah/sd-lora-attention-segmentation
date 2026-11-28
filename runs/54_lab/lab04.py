"""Lab 04 (dev): label-free read-outs (calibration) for V0 and RWR; what the oracle threshold tracks."""
import sys; sys.path.insert(0, "scripts")
import numpy as np, torch, scipy.ndimage as ndi
from scipy.stats import spearmanr
from lab54_lib import *
X = load_set("dev"); TH = np.round(np.arange(0.2, 0.91, 0.05), 2); B = Board(X); rows = []
def norm_q(m, q):    # robust scale: (m - min) / (q-quantile - min), so 0.55 is relative to the q-th percentile
    m = m - m.min(); return (m / torch.quantile(m, q).clamp_min(1e-12)).clamp(max=1)
def norm_med(m):
    m = mmt(m); md = m.median(); return ((m - md) / (1 - md)).clamp(min=0)
def hyst(m, hi, lo):
    m = mmt(m).reshape(64, 64).cpu().numpy(); L, n = ndi.label(m >= lo); keep = np.unique(L[(m >= hi) & (L > 0)])
    return torch.tensor(np.isin(L, keep) & (L > 0), dtype=torch.float32, device=DEV).reshape(-1)
def mass(m, p):      # smallest pixel set holding share p of (m - min)'s mass
    v = (m - m.min()).flatten(); o = torch.sort(v, descending=True); c = torch.cumsum(o.values, 0) / v.sum()
    k = int((c < p).sum()) + 1; t = o.values[min(k, len(v) - 1)]; return (v >= t).float()
def mask_counts(it, u):
    return it.counts(u * 1.0 if u.max() > 0 else u + 1, 0.5)
with torch.no_grad():
    for x in X:
        it = Item(x, "dev"); s = it.seed()
        for nm, m in (("V0", it.V0(s)), ("RWR", it.rwr(s))):
            B.add(nm, x["id"], it.counts(m))
            for q in (0.98, 0.99, 0.995, 0.999):
                B.add(f"{nm} q{q}", x["id"], it.counts(norm_q(m, q)))
            B.add(f"{nm} med", x["id"], it.counts(norm_med(m)))
            for hi, lo in ((0.7, 0.45), (0.8, 0.45), (0.7, 0.5), (0.8, 0.4)):
                B.add(f"{nm} hyst {hi}/{lo}", x["id"], mask_counts(it, hyst(m, hi, lo)))
            for p in (0.3, 0.4, 0.5):
                B.add(f"{nm} mass {p}", x["id"], mask_counts(it, mass(m, p)))
            if nm == "V0":
                c = [it.counts(m, t) for t in TH]; iou = [a / max(a + b + d, 1) for a, b, d, _ in c]; mm = mmt(m)
                rows.append((float(TH[int(np.argmax(iou))]), x["area"], float(mm.mean()), float((mm >= 0.55).float().mean()),
                             float(mm.median()), float(s.mean()), float(it.d["ga"][it.order[0]].float().mean()) if it.d["ga"] else np.nan))
        del it
show(B, list(B.r))
R = np.array(rows)
for j, nm in enumerate(["true area", "map mean", "area >= .55", "map median", "seed mean", "gate mean"], 1):
    ok = np.isfinite(R[:, j]); print(f"oracle thr vs {nm}: Spearman {spearmanr(R[ok, 0], R[ok, j])[0]:+.2f}")
