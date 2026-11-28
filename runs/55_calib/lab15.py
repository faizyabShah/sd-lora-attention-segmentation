"""Lab 15 (development, CPU): can any combination of label-free features predict the per-item threshold?
Overshoot ratios (map area / gate or seed area), and an OOF gradient-boosted regressor on all features (upper bound
for feature-based calibration). 5-fold by photo."""
import sys, itertools; sys.path.insert(0, "runs/55_calib")
import numpy as np
from calib_lib import Tab
T = Tab("/home/shafa/sg_comp/jc_lab54/calib_table.npz"); TH = T.TH; z = T.z; i55 = T.idx(0.55); F = T.folds()
base = T.counts("V0", i55)
for m in ("V0", "D1"):
    k = z[f"{m}:k"]; fm = z[f"{m}:f"]; o = T.oracle(m); to = TH[o]
    lg = lambda v: np.log(np.maximum(np.nan_to_num(v, nan=np.nanmedian(v)), 1e-5))
    feats = {"ma55": lg(k[:, 14, 0]), "ma35": lg(k[:, 6, 0]), "ma75": lg(k[:, 22, 0]), "seedA": lg(z["seed:f"][:, 1]), "gateA": lg(z["gate:f"][:, 2]),
             "gateM": lg(z["gate:f"][:, 0]), "rawmax": lg(fm[:, 5]), "rawmean": lg(fm[:, 6]), "mstd": fm[:, 1], "mmean": fm[:, 0], "seedraw": lg(z["seed:f"][:, 2])}
    feats["ma55-gateA"] = feats["ma55"] - feats["gateA"]; feats["ma55-seedA"] = feats["ma55"] - feats["seedA"]
    feats["ma75-ma35"] = feats["ma75"] - feats["ma35"]
    assert list(TH).index(0.55) == 14 and list(TH).index(0.35) == 6 and list(TH).index(0.75) == 22
    print(f"\n== {m}")
    from scipy.stats import spearmanr
    for nm in ("ma55-gateA", "ma55-seedA", "ma75-ma35"):
        print(f"  oracle thr vs {nm}: ρ {spearmanr(to, feats[nm])[0]:+.2f}")
    A_ = np.arange(0.40, 0.701, 0.025); B_ = np.arange(-0.15, 0.151, 0.025)
    for nm in ("ma55-gateA", "ma55-seedA", "ma75-ma35"):
        v = (feats[nm] - feats[nm].mean()) / feats[nm].std(); oof = np.empty(T.n, int); par = []
        for f in range(5):
            tr = F != f; best = max(((T.miou(T.counts(m, T.idx(np.clip(a + b * v, .2, .9))), tr), a, b) for a, b in itertools.product(A_, B_)))
            oof[F == f] = T.idx(np.clip(best[1] + best[2] * v, .2, .9))[F == f]; par.append(best[1:])
        print(T.line(f"{m} fit({nm}) OOF", T.counts(m, oof), base), np.round(np.mean(par, 0), 3))
    Xf = np.column_stack(list(feats.values())); oof = np.empty(T.n)
    for f in range(5):
        tr = F != f; mu, sd = Xf[tr].mean(0), Xf[tr].std(0) + 1e-9; Z = (Xf - mu) / sd
        # kNN regression (k = 30) on standardised features: a non-linear upper bound without extra packages
        D = ((Z[F == f][:, None] - Z[tr][None]) ** 2).sum(-1); nn = np.argsort(D, 1)[:, :30]; oof[F == f] = to[tr][nn].mean(1)
    print(f"  kNN OOF ρ(pred, oracle thr) {spearmanr(oof, to)[0]:+.2f}")
    print(T.line(f"{m} kNN thr OOF", T.counts(m, T.idx(oof)), base))
    print(T.line(f"{m} kNN thr OOF, shrunk ½ to .55", T.counts(m, T.idx(0.5 * oof + 0.5 * 0.55)), base))
    # what is the best fixed threshold (in-sample) and the per-column oracle-fixed thresholds
    best = max((T.miou(T.counts(m, T.idx(t))), t) for t in TH); print(f"  best fixed thr in-sample: {best[1]} -> {best[0]:.3f}")
    for c in ("voc", "context", "coco"):
        s = T.col == c; b2 = max((T.miou(T.counts(m, T.idx(t)), s), t) for t in TH); print(f"   {c}: best fixed {b2[1]} -> {b2[0]:.3f} (0.55: {T.miou(T.counts(m, i55), s):.3f})")
