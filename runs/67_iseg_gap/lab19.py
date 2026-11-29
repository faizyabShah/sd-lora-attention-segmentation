"""Run 67 lab 19 (exploratory, real dev; tags given): refinements of lab 18's joint-prompt seed (JT), using that the
joint pass puts all the photo's classes on one scale.
  JT            reference (lab 18)
  JT sub b      seed = relu(s_c - b * max_k s_k) (raw gated joint seeds), b 0.25 / 0.5
  JT share      seed = s_c * s_c / sum_k s_k  (own seed weighted by its share of the class mass)
  JT marg l     mask >= 0.55 and own raw walk >= l * max competitor raw walk, l 0.25 / 0.5
  JT K5         competitive re-seeding: re-seed only where own walk beats competitors' JT re-seeded maps
  JT K5 marg    the same with l 0.5"""
import sys; sys.path.insert(0, "/home/shafa/sd-lora-attention-segmentation/runs/65_both_explore"); sys.path.insert(0, __file__.rsplit("/", 1)[0])
import torch, torch.nn.functional as Fn
from lib65 import run, walk, reseed, full, mmt
from lab13 import gf
from lab15 import PHOTO, BY
from lab18 import rawseed, C


def fn(o):
    sh = o.t.shape; F = lambda s: gf(full(reseed(o.G, mmt(s)), sh), o.img, 0.02, 1e-3)
    up = lambda b: Fn.interpolate(b.float().reshape(1, 1, 64, 64), size=sh, mode="nearest")[0, 0] > 0.5
    d = torch.load(C / "joint" / f"{PHOTO[o.id].replace(':', '_')}.pt")
    s = rawseed(o, d["ca"], d["pos"][o.id]); JT = F(s); out = {"R2g": F(o.s), "JT": JT}
    oth = [rawseed(o, d["ca"], d["pos"][i]) for i in BY[PHOTO[o.id]] if i != o.id]
    names = ["JT sub 0.25", "JT sub 0.5", "JT share", "JT marg 0.25", "JT marg 0.5", "JT K5", "JT K5 marg"]
    if not oth:
        out.update({k: JT for k in names}); return out
    S = torch.stack(oth); mx = S.amax(0)
    for b in (0.25, 0.5): out[f"JT sub {b}"] = F((s - b * mx).clamp_min(0))
    out["JT share"] = F(s * s / (s + S.sum(0)).clamp_min(1e-12))
    own = walk(o.G, s); wm = torch.stack([walk(o.G, t) for t in oth]).amax(0)
    for l in (0.25, 0.5): out[f"JT marg {l}"] = ("bin", ((JT >= 0.55) & up(own >= l * wm)).cpu().numpy())
    M = torch.stack([reseed(o.G, mmt(t)) for t in oth]).amax(0)
    for nm, l in (("JT K5", 1.0), ("JT K5 marg", 0.5)):
        r = mmt(walk(o.G, mmt(s))); s0 = mmt(s)
        for _ in range(2):
            r = mmt(walk(o.G, torch.maximum(s0, ((r >= 0.55) & (r >= l * M)).float())))
        out[nm] = gf(full(r, sh), o.img, 0.02, 1e-3)
    return out


if __name__ == "__main__":
    run("lab19", fn, "real", int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 0)
