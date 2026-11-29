"""Run 67 lab 18 (exploratory, real dev photos): our pipeline (own gate -> re-seeding -> guided filter) on seeds from
other prompts (scripts/jc_cap67.py):
  JT     joint prompt with all the photo's dev classes (tags given)
  JTbg   joint prompt + " and other object and background" (tags given)
  SBG    single class + " and other object and background" (label-free)
  * comp argmax between the photo's classes on the common scale of the joint pass: own raw walk of the gated joint seed
         must beat every competitor's raw walk (same graph), on top of the >= 0.55 mask"""
import sys; sys.path.insert(0, "/home/shafa/sd-lora-attention-segmentation/runs/65_both_explore")
from pathlib import Path
import torch
from lib65 import run, walk, reseed, full, mmt, up64
from lab13 import gf
from lab15 import PHOTO, BY
C = Path("/home/shafa/sg_comp/tmp/r67/cap")


def rawseed(o, ca, pos):
    return sum(up64(ca[m].cuda().float()[:, pos].mean(-1) * o.gates[m].float().clamp(0, 1)) for m in o.gates)


def fn(o):
    sh = o.t.shape; F = lambda s: gf(full(reseed(o.G, mmt(s)), sh), o.img, 0.02, 1e-3)
    out = {"R2g": F(o.s)}
    for mode in ("joint", "jointbg"):
        d = torch.load(C / mode / f"{PHOTO[o.id].replace(':', '_')}.pt"); nm = "JT" if mode == "joint" else "JTbg"
        s = rawseed(o, d["ca"], d["pos"][o.id]); m = F(s); out[nm] = m
        oth = [rawseed(o, d["ca"], d["pos"][i]) for i in BY[PHOTO[o.id]] if i != o.id]
        if oth:
            own = walk(o.G, s); mx = torch.stack([walk(o.G, t) for t in oth]).amax(0)
            win = torch.nn.functional.interpolate((own >= mx).float().reshape(1, 1, 64, 64), size=sh, mode="nearest")[0, 0] > 0.5
            out[nm + " comp"] = ("bin", ((m >= 0.55) & win).cpu().numpy())
        else:
            out[nm + " comp"] = m
    d = torch.load(C / "singlebg" / f"{o.id}.pt"); out["SBG"] = F(rawseed(o, d["ca"], d["pos"][o.id]))
    return out


if __name__ == "__main__":
    run("lab18", fn, "real", int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 0)
