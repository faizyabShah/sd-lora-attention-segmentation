"""Run 65 lab 14: with the current both-domain read-out (re-seeding R2 + guided filter r 0.02, e 1e-3):
 gamma g    seed rebuilt with the absent-class gate raised to gamma (stored gates are gamma 1): 0.5, 1.5, 2, 3
 thr t      read-out threshold sweep 0.40-0.65 for R2+g and V0 (descriptive: is the optimum shared by both domains?)"""
import sys, math; sys.path.insert(0, __file__.rsplit("/", 1)[0])
import torch
from lib65 import run, walk, reseed, full, mmt, up64
from lab13 import gf


def seed_gamma(o, gm):
    acc = 0
    for m, A in o.CA.items():
        acc = acc + up64(A.float()[:, o.tg].mean(-1) * o.gates[m].float().clamp(0, 1) ** gm)
    return mmt(acc)


def fn(o):
    sh = o.t.shape; out = {}
    r2g = gf(full(reseed(o.G, o.s), sh), o.img, 0.02, 1e-3); out["R2g"] = r2g; v0 = full(o.v0, sh)
    for t in (0.40, 0.45, 0.50, 0.60, 0.65):
        out[f"R2g thr {t}"] = ("bin", (r2g >= t).cpu().numpy()); out[f"V0 thr {t}"] = ("bin", (v0 >= t).cpu().numpy())
    out["chk seed g1"] = full(reseed(o.G, seed_gamma(o, 1.0)), sh)
    for gm in (0.5, 1.5, 2.0, 3.0):
        out[f"R2g gamma {gm}"] = gf(full(reseed(o.G, seed_gamma(o, gm)), sh), o.img, 0.02, 1e-3)
    return out


if __name__ == "__main__":
    run("lab14", fn, sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 0)
