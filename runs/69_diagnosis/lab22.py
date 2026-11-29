"""Run 69 lab 22 (exploratory, real dev): label-free competitor vocabulary in the prompt (scripts/jc_cap67.py vocabK):
"A photograph of a <w>, c1, ..., cK", c = the K most caption-frequent COCO / stuff words except the target. The seed
uses the target tokens of that pass x the item's own gate; graph, re-seeding, filter, 0.55 unchanged (as lab 18)."""
import sys; sys.path.insert(0, "/home/shafa/sd-lora-attention-segmentation/runs/65_both_explore"); sys.path.insert(0, "/home/shafa/sd-lora-attention-segmentation/runs/67_iseg_gap")
from pathlib import Path
import torch
from lib65 import run, reseed, full, mmt
from lab13 import gf
from lab18 import rawseed
C = Path("/home/shafa/sg_comp/tmp/r69/cap")


def fn(o):
    sh = o.t.shape; F = lambda s: gf(full(reseed(o.G, mmt(s)), sh), o.img, 0.02, 1e-3)
    out = {"R2g": F(o.s)}
    for k in (4, 8, 16, 24):
        d = torch.load(C / f"vocab{k}" / f"{o.id}.pt"); out[f"V{k}"] = F(rawseed(o, d["ca"], d["pos"][o.id]))
    return out


if __name__ == "__main__":
    run("lab22", fn, "real", int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 0)
