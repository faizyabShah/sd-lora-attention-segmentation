"""Run 67 lab 15 (exploratory, real dev photos only): competition between classes KNOWN to be in the photo
("tags given", the information the oracle iSeg row uses). Competitors of an item = the other items of the same photo,
each with its own pass and its own gated seed. Two passes:
 p1   save per item: gated seed s, R2 map (64x64, min-max)  -> /home/shafa/sg_comp/tmp/r67/p1/<id>.pt
 p2   read-outs for each item using the other items' p1 maps (own graph G).
Read-outs (all at 0.55 after the guided filter unless noted):
 K1 hard     own map wins the per-pixel max over competitors' maps (iSeg cam_to_label with bg threshold)
 K2 soft b   min-max(own - b * max competitor), b 0.5 / 1
 K4 seed b   seed minus b * max competitor seed, then re-seeding
 K5 reseed   competitive re-seeding: each round re-seeds only where own walk beats competitors' R2
 K6 absorb   walk with pixels claimed by competitors absorbing (zeroed every step)
"""
import sys, json, os; sys.path.insert(0, "/home/shafa/sd-lora-attention-segmentation/runs/65_both_explore")
from pathlib import Path
import torch
from lib65 import run, walk, reseed, full, mmt, ROOT
from lab13 import gf
P1 = Path("/home/shafa/sg_comp/tmp/r67/p1")
X = []
for s in os.environ.get("LAB_SETS", "dev,conf,conf2").split(","):
    X += json.load(open(f"/home/shafa/sg_comp/jc_lab54/{s}/items.json"))
PHOTO = {x["id"]: x["img"] for x in X}; BY = {}
for x in X: BY.setdefault(x["img"], []).append(x["id"])


def p1(o):
    P1.mkdir(parents=True, exist_ok=True)
    r2 = reseed(o.G, o.s); torch.save({"s": o.s.cpu(), "r2": r2.cpu()}, P1 / f"{o.id}.pt")
    return {}


def p2(o):
    sh = o.t.shape; out = {}
    oth = [torch.load(P1 / f"{i}.pt") for i in BY[PHOTO[o.id]] if i != o.id and (not os.environ.get("SMOKE") or (P1 / f"{i}.pt").exists())]
    r2 = reseed(o.G, o.s); R = gf(full(r2, sh), o.img, 0.02, 1e-3); out["R2g"] = R
    if not oth:                                     # single-item photo: every read-out = R2g
        for k in ("K1 hard", "K1 hard raw", "K2 soft 0.5", "K2 soft 1", "K4 seed 0.5", "K4 seed 1", "K5 reseed", "K6 absorb"):
            out[k] = R
        return out
    S = torch.stack([d["s"] for d in oth]).cuda(); M = torch.stack([d["r2"] for d in oth]).cuda()
    Mo = torch.stack([gf(full(m, sh), o.img, 0.02, 1e-3) for m in M]).amax(0)
    out["K1 hard"] = ("bin", ((R >= 0.55) & (R >= Mo)).cpu().numpy())
    Rr = full(r2, sh); Mr = torch.stack([full(m, sh) for m in M]).amax(0)
    out["K1 hard raw"] = ("bin", ((Rr >= 0.55) & (Rr >= Mr)).cpu().numpy())
    for b in (0.5, 1):
        out[f"K2 soft {b}"] = mmt((R - b * Mo).clamp_min(0))
        out[f"K4 seed {b}"] = gf(full(reseed(o.G, mmt((o.s - b * S.amax(0)).clamp_min(0))), sh), o.img, 0.02, 1e-3)
    m64 = M.amax(0)
    r = mmt(walk(o.G, o.s)); s = mmt(o.s)
    for _ in range(2):
        r = mmt(walk(o.G, torch.maximum(s, ((r >= 0.55) & (r >= m64)).float())))
    out["K5 reseed"] = gf(full(r, sh), o.img, 0.02, 1e-3)
    kill = (m64 >= 0.55) & (m64 > r2)
    r = mmt(walk(o.G, o.s, kill=kill)); s = mmt(o.s) * (~kill)
    for _ in range(2):
        r = mmt(walk(o.G, torch.maximum(s, (r >= 0.55).float() * (~kill)), kill=kill))
    out["K6 absorb"] = gf(full(r, sh), o.img, 0.02, 1e-3)
    return out


if __name__ == "__main__":
    mode = sys.argv[1]
    run(f"lab15{mode}", {"p1": p1, "p2": p2}[mode], "real", int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 0)
