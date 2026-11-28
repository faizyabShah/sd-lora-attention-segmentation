"""Run 55 CPU helpers: class-macro mIoU from per-item counts at a threshold grid, photo bootstrap, threshold rules."""
import numpy as np
from scipy.stats import spearmanr
class Tab:
    def __init__(self, f):
        z = np.load(f, allow_pickle=True); self.z = z; self.TH = z["TH"]; self.n = len(z["id"])
        self.img, self.cls, self.col, self.area = z["img"], z["cls"], z["col"], z["area"]
        self.P, gi = np.unique(self.img, return_inverse=True); self.gi = gi
        self.C, ci = np.unique(self.cls, return_inverse=True); self.ci = ci
    def counts(self, m, idx):
        c = self.z[f"{m}:c"]; return c[np.arange(self.n), idx]
    def miou(self, cnt, sel=None):
        sel = np.ones(self.n, bool) if sel is None else sel; tp = np.bincount(self.ci[sel], cnt[sel, 0], len(self.C))
        u = np.bincount(self.ci[sel], cnt[sel].sum(1), len(self.C)); ok = u > 0; return float((tp[ok] / u[ok]).mean())
    def boot(self, a, b, sel=None, n=2000, seed=0):
        sel = np.ones(self.n, bool) if sel is None else sel; rng = np.random.default_rng(seed); G = len(self.P)
        def mats(c):
            T = np.zeros((G, len(self.C))); Uu = np.zeros_like(T)
            np.add.at(T, (self.gi[sel], self.ci[sel]), c[sel, 0]); np.add.at(Uu, (self.gi[sel], self.ci[sel]), c[sel].sum(1)); return T, Uu
        (Ta, Ua), (Tb, Ub) = mats(a), mats(b); Wb = rng.multinomial(G, [1 / G] * G, size=n).astype(float)
        f = lambda T, Uu: np.nanmean(np.where(Wb @ Uu > 0, (Wb @ T) / np.maximum(Wb @ Uu, 1e-9), np.nan), 1)
        d = f(Ta, Ua) - f(Tb, Ub); return self.miou(a, sel) - self.miou(b, sel), np.percentile(d, 2.5), np.percentile(d, 97.5), float((d <= 0).mean())
    def line(self, name, a, b):
        d = self.boot(a, b); sm = self.area < 0.05
        cols = "  ".join(f"{c[:3]} {self.miou(a, self.col == c) - self.miou(b, self.col == c):+.3f}" for c in ("voc", "context", "coco"))
        return (f"{name:34s} {self.miou(a):.3f}  Δ {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]  sm {self.miou(a, sm) - self.miou(b, sm):+.3f}  "
                f"ns {self.miou(a, ~sm) - self.miou(b, ~sm):+.3f} | {cols}")
    def idx(self, t):
        t = np.broadcast_to(np.asarray(t, float), (self.n,)); return np.abs(self.TH[None] - t[:, None]).argmin(1)
    def oracle(self, m):
        c = self.z[f"{m}:c"]; iou = c[..., 0] / np.maximum(c.sum(-1), 1); return iou.argmax(1)
    def folds(self, k=5, seed=0):
        p = np.random.default_rng(seed).permutation(len(self.P)); f = np.empty(len(self.P), int); f[p] = np.arange(len(p)) % k; return f[self.gi]
