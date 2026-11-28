"""Lab 14 (development, CPU): what predicts the oracle threshold; rule-based and fitted per-item thresholds (5-fold OOF)."""
import sys, itertools; sys.path.insert(0, "runs/55_calib")
import numpy as np
from scipy.stats import spearmanr
from calib_lib import Tab
T = Tab("/home/shafa/sg_comp/jc_lab54/calib_table.npz"); TH = T.TH; z = T.z; i55 = T.idx(0.55)
for m in ("V0", "D1"):
    base = T.counts("V0", i55); c = T.counts(m, i55); o = T.oracle(m); to = TH[o]
    print(f"\n== {m}: at 0.55 {T.miou(c):.3f}; oracle {T.miou(T.counts(m, o)):.3f}")
    f = {"true area (not usable)": T.area, "log true area": np.log(T.area)}
    k = z[f"{m}:k"]; fm = z[f"{m}:f"]
    f.update({"map area>=.55": k[:, list(TH).index(0.55), 0], "map area>=.35": k[:, list(TH).index(0.35), 0],
              "map mean": fm[:, 0], "map std": fm[:, 1], "map median": fm[:, 2], "map q90": fm[:, 3], "raw max": fm[:, 5], "raw mean": fm[:, 6],
              "raw max/mean": fm[:, 5] / fm[:, 6], "seed mean": z["seed:f"][:, 0], "seed area>=.5": z["seed:f"][:, 1],
              "seed raw max": z["seed:f"][:, 2], "gate mean": z["gate:f"][:, 0], "gate area>=.5": z["gate:f"][:, 2]})
    for nm, v in f.items():
        ok = np.isfinite(v); print(f"  oracle thr vs {nm:24s} ρ {spearmanr(to[ok], v[ok])[0]:+.2f}   (vs true area ρ {spearmanr(T.area[ok], v[ok])[0]:+.2f})")
    # rules (no fit)
    lo, hi = list(TH).index(0.35), list(TH).index(0.75)
    A = np.log(np.maximum(k[:, :, 0], 1e-4)); dA = np.abs(np.gradient(A, TH, axis=1))
    R = {"fixed .55": i55, "oracle": o,
         "stable area (min |dlogA/dt|)": lo + dA[:, lo:hi + 1].argmin(1),
         "max map-gradient contour": lo + k[:, lo:hi + 1, 1].argmax(1),
         "max image-gradient contour": lo + k[:, lo:hi + 1, 2].argmax(1)}
    for nm, ix in R.items():
        print(T.line(f"{m} {nm}", T.counts(m, ix), base))
    # fitted: t = a + b * zscore(feature), grid over a, b, 5-fold OOF by photo
    F = T.folds(); A_ = np.arange(0.40, 0.701, 0.025); B_ = np.arange(-0.15, 0.151, 0.025)
    for nm in ("map area>=.55", "map area>=.35", "map mean", "raw max", "raw max/mean", "seed area>=.5", "gate area>=.5", "gate mean", "seed raw max"):
        v = np.log(np.maximum(f[nm], 1e-6)); v = np.where(np.isfinite(v), v, np.nanmedian(v)); v = (v - v.mean()) / v.std()
        oof = np.empty(T.n, int); par = []
        for k_ in range(5):
            tr = F != k_; best = (-1, 0, 0)
            for a, b in itertools.product(A_, B_):
                ix = T.idx(np.clip(a + b * v, 0.2, 0.9)); s = T.miou(T.counts(m, ix), tr)
                if s > best[0]: best = (s, a, b)
            oof[F == k_] = T.idx(np.clip(best[1] + best[2] * v, 0.2, 0.9))[F == k_]; par.append(best[1:])
        print(T.line(f"{m} fit({nm}) OOF", T.counts(m, oof), base), " params", np.round(np.array(par).mean(0), 3))
