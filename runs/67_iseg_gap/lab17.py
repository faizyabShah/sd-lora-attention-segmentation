"""Run 67 lab 17 (exploratory, real dev photos; tags given = the photo's other development classes).
Competition inside the cross-attention softmax, rebuilt from separate passes. In the pass for class c the target
probability is p_c = e_c / (Z + e_c), so its odds o_c = p_c / (1 - p_c) = e_c / Z (Z = the template tokens' mass,
~shared across passes of one photo). A joint prompt with all classes would give p_c' = o_c / (1 + sum_k o_k).
 p1   save per item: raw target CA per module [N] and gate per module [N]  -> tmp/r67/p1b/<id>.pt
 p2   seeds (per module, gated by the item's own gate, then the usual aggregation) -> re-seeding -> guided filter:
   J1        joint softmax, competitors' odds raw
   J1 g      joint, competitors' odds gated by their own gates
   J b       competitors' odds scaled by b (0.25, 0.5) (gated)
   J noself  o_c / (1 + sum_{k != c} o_k)  (gated)
   chk own   own odds only, o_c/(1+o_c) = p_c: must equal R2g (checks the rebuild)
   K5        lab 15's competitive re-seeding, for reference"""
import sys, os, json; sys.path.insert(0, "/home/shafa/sd-lora-attention-segmentation/runs/65_both_explore")
sys.path.insert(0, "/home/shafa/sd-lora-attention-segmentation/runs/67_iseg_gap")
from pathlib import Path
import torch
from lib65 import run, walk, reseed, full, mmt, up64
from lab13 import gf
from lab15 import PHOTO, BY, P1
P1B = Path("/home/shafa/sg_comp/tmp/r67/p1b")


def tca(o):
    return {m: A.float()[:, o.tg].mean(-1) for m, A in o.CA.items()}


def p1(o):
    P1B.mkdir(parents=True, exist_ok=True)
    torch.save({"ca": {m: v.cpu() for m, v in tca(o).items()}, "gate": {m: g.float().cpu() for m, g in o.gates.items()}}, P1B / f"{o.id}.pt")
    return {}


def seed(o, own, comp, b=1.0, self_in=True):
    acc = 0
    for m, p in own.items():
        g = o.gates[m].float().clamp(0, 1); oc = p / (1 - p).clamp_min(1e-6)
        oo = sum(c[m] for c in comp) if comp else 0
        acc = acc + up64((oc / (1 + (oc if self_in else 0) + b * oo)) * g)
    return mmt(acc)


def p2(o):
    sh = o.t.shape; R = lambda s: gf(full(reseed(o.G, s), sh), o.img, 0.02, 1e-3)
    out = {"R2g": R(o.s)}; own = tca(o)
    oth = [torch.load(P1B / f"{i}.pt") for i in BY[PHOTO[o.id]] if i != o.id]
    odds = lambda d, gated: {m: (v.cuda() / (1 - v.cuda()).clamp_min(1e-6)) * (d["gate"][m].cuda().clamp(0, 1) if gated else 1) for m, v in d["ca"].items()}
    out["chk own"] = R(seed(o, own, []))
    if not oth:
        for k in ("J1", "J1 g", "J 0.25", "J 0.5", "J noself", "K5"): out[k] = out["R2g"]
        return out
    raw = [odds(d, False) for d in oth]; gat = [odds(d, True) for d in oth]
    out["J1"] = R(seed(o, own, raw)); out["J1 g"] = R(seed(o, own, gat))
    for b in (0.25, 0.5): out[f"J {b}"] = R(seed(o, own, gat, b))
    out["J noself"] = R(seed(o, own, gat, 1.0, False))
    m64 = torch.stack([torch.load(P1 / f"{i}.pt")["r2"] for i in BY[PHOTO[o.id]] if i != o.id]).cuda().amax(0)
    r = mmt(walk(o.G, o.s)); s = mmt(o.s)
    for _ in range(2):
        r = mmt(walk(o.G, torch.maximum(s, ((r >= 0.55) & (r >= m64)).float())))
    out["K5"] = gf(full(r, sh), o.img, 0.02, 1e-3)
    return out


if __name__ == "__main__":
    mode = sys.argv[1]
    run(f"lab17{mode}", {"p1": p1, "p2": p2}[mode], "real", int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 0)
