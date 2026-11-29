"""Run 69 lab 25 (exploratory, real dev, label-free): remove the word-independent part of the word's cross-attention.
diag24: failed items are mostly stuff words (sky, road, wall, tree, ground) whose attention sits on the photo's foreground
thing; different words' maps correlate +0.51 in a photo although their masks correlate -0.19. Per CA module, before the
gate: c = relu(c_w - lam * c_ref * mean(c_w) / mean(c_ref)), or a ratio c_w / (c_ref + mean(c_ref)), where c_ref is
  PH  the prompt's own "photograph" token (no extra pass)
  G   the mean over 8 generic single-word passes ("A photograph of a thing / object / ... / foreground")
  GZ  per-pixel z score of c_w against the 8 generic words (mean, std over words; std floored at its pixel mean)
Gate, graph, re-seeding, filter and 0.55 unchanged."""
import sys; sys.path.insert(0, "/home/shafa/sd-lora-attention-segmentation/runs/65_both_explore"); sys.path.insert(0, "/home/shafa/sd-lora-attention-segmentation/runs/67_iseg_gap")
from pathlib import Path
import torch
from lib65 import run, reseed, full, mmt, up64
from lab13 import gf
from lab15 import PHOTO
C = Path("/home/shafa/sg_comp/tmp/r69/cap/generic")


def fn(o):
    sh = o.t.shape; F = lambda s: gf(full(reseed(o.G, mmt(s)), sh), o.img, 0.02, 1e-3)
    assert o.tg[0] == 5 and int(o.ids[2]) == 8853, (o.id, o.tg, o.ids[:6])
    gen = torch.load(C / f"{PHOTO[o.id].replace(':', '_')}.pt")
    cw = {m: o.CA[m].float()[:, o.tg].mean(-1) for m in o.gates}
    ph = {m: o.CA[m].float()[:, 2] for m in o.gates}
    gs = {m: torch.stack([gen[g][m].cuda().float() for g in gen]) for m in o.gates}
    gm = {m: gs[m].mean(0) for m in o.gates}
    gate = {m: o.gates[m].float().clamp(0, 1) for m in o.gates}
    seed = lambda c: sum(up64(c[m] * gate[m]) for m in o.gates)
    sub = lambda ref, lam: seed({m: (cw[m] - lam * ref[m] * cw[m].mean() / ref[m].mean().clamp_min(1e-12)).clamp_min(0) for m in o.gates})
    rat = lambda ref: seed({m: cw[m] / (ref[m] + ref[m].mean()) for m in o.gates})
    def gz():
        z = {}
        for m in o.gates:
            sd = gs[m].std(0); sd = torch.maximum(sd, sd.mean()); z[m] = ((cw[m] - gm[m]) / sd).clamp_min(0)
        return seed(z)
    out = {"R2g": F(o.s), "chk": F(seed(cw))}
    for lam in (0.5, 1.0):
        out[f"PH {lam}"] = F(sub(ph, lam)); out[f"G {lam}"] = F(sub(gm, lam))
    out["PH ratio"] = F(rat(ph)); out["G ratio"] = F(rat(gm)); out["GZ"] = F(gz())
    return out


if __name__ == "__main__":
    run("lab25", fn, "real", int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 0)
