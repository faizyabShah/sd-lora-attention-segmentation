"""Run 65 lab 13: edge refinement of the propagated map with the image (lab 11 lead: guided filter on R2).
 guided filter (He et al.), gray or colour guide (mean of per-channel filters), radius r (fraction of short side), eps e,
 one or two passes; applied to R2 and to V0 / D1 (fair baselines); a softer DenseCRF (fewer iterations) on R2."""
import sys; sys.path.insert(0, __file__.rsplit("/", 1)[0])
import numpy as np, torch, torch.nn.functional as F
from lib65 import run, walk, reseed, full, mmt
from lab11 import guided


def gf(p, img, r, e, colour=False, passes=1):
    I = torch.from_numpy(np.ascontiguousarray(img)).to(p.device).float() / 255; rr = max(1, round(r * min(p.shape)))
    for _ in range(passes):
        p = mmt(sum(guided(p, I[..., c], rr, e) for c in range(3)) / 3) if colour else guided(p, I.mean(-1), rr, e)
    return p


def fn(o):
    sh = o.t.shape; out = {}; r2 = full(reseed(o.G, o.s), sh); v0 = full(o.v0, sh); d1 = full(walk(o.G, o.s), sh)
    for r in (0.005, 0.01, 0.02, 0.03, 0.05):
        for e in (1e-4, 1e-3, 1e-2):
            out[f"R2 g r{r} e{e}"] = gf(r2, o.img, r, e)
    for r, e in ((0.01, 1e-3), (0.03, 1e-3)):
        out[f"R2 gC r{r} e{e}"] = gf(r2, o.img, r, e, colour=True)
        out[f"R2 g x2 r{r} e{e}"] = gf(r2, o.img, r, e, passes=2)
        out[f"V0 g r{r} e{e}"] = gf(v0, o.img, r, e); out[f"D1 g r{r} e{e}"] = gf(d1, o.img, r, e)
    return out


if __name__ == "__main__":
    run("lab13", fn, sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 0)
