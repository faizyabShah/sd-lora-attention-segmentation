"""Run 65 lab 11: (a) the gate as a barrier for the walk, (b) label-free read-outs on the re-seeded map.
 abs q      absorbing walk: pixels whose 64x64 gate <= q are zeroed every step (the absent-class profile says 'other object')
 ggraph b   transitions into pixel j scaled by gate_j^b, rows renormalised
 (each as D1 and as R2)
 otsu       R2 thresholded at its own Otsu threshold instead of 0.55
 guided r,e R2 refined by a guided filter on the image (gray guide), radius r (fraction of the short side), eps e
 crf        R2 + run 43's DenseCRF"""
import sys; sys.path.insert(0, __file__.rsplit("/", 1)[0])
import numpy as np, torch, torch.nn.functional as F
from lib65 import run, walk, reseed, full, mmt


def otsu(x, bins=128):
    h = torch.histc(x, bins, 0, 1); p = h / h.sum(); w = p.cumsum(0); mu = (p * torch.linspace(0, 1, bins, device=x.device)).cumsum(0)
    var = (mu[-1] * w - mu) ** 2 / (w * (1 - w)).clamp_min(1e-12); return float(var.argmax() + 0.5) / bins


def box(x, r):
    return F.avg_pool2d(x[None, None], 2 * r + 1, stride=1, padding=r, count_include_pad=False)[0, 0]


def guided(p, I, r, eps):
    mI, mp = box(I, r), box(p, r); cov = box(I * p, r) - mI * mp; var = box(I * I, r) - mI * mI
    a = cov / (var + eps); b = mp - a * mI
    return mmt(box(a, r) * I + box(b, r))


def fn(o):  # noqa
    out = {}; sh = o.t.shape
    for q in (0.05, 0.1, 0.2):
        kill = o.g <= q
        out[f"D1 abs {q}"] = full(walk(o.G, o.s, kill=kill), sh); out[f"R2 abs {q}"] = full(reseed(o.G, o.s, kill=kill), sh)
    for b in (0.5, 1.0):
        Gg = o.G * o.g.clamp_min(1e-3)[None, None, :] ** b; Gg = Gg / Gg.sum(-1, keepdim=True)
        out[f"D1 ggraph {b}"] = full(walk(Gg, o.s), sh); out[f"R2 ggraph {b}"] = full(reseed(Gg, o.s), sh); del Gg
    r2 = full(reseed(o.G, o.s), sh)
    th = otsu(r2); out["R2 otsu"] = ("bin", (r2 >= th).cpu().numpy())
    I = torch.from_numpy(o.img).to(r2.device).float().mean(-1) / 255
    for rf in (0.01, 0.03):
        for e in (1e-2, 1e-3):
            out[f"R2 guided {rf} {e}"] = guided(r2, I, max(1, round(rf * min(sh))), e)
    from src.segmentation.ovam_full import _import_densecrf, apply_ovam_densecrf
    import sg_steps_test as st
    _import_densecrf(st.CRF_SITE)
    out["R2 crf"] = ("bin", apply_ovam_densecrf(np.ascontiguousarray(o.img), (r2 >= 0.55).cpu().numpy(), st.CRF_SITE).astype(bool))
    return out


if __name__ == "__main__":
    run("lab11", fn, sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 0)
