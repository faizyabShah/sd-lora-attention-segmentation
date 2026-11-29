"""Run 67 lab 16: score iSeg as released (scripts/jc_iseg67.py) on the same development items as ours, so the gap can
be split: ours R2g vs iSeg single (its attention machinery alone) vs iSeg given (plus competing true class words).
real: modes given, single; gen: single (H1 lab subset)."""
import sys; sys.path.insert(0, "/home/shafa/sd-lora-attention-segmentation/runs/65_both_explore")
from pathlib import Path
import numpy as np
from lib65 import run, reseed, full
from lab13 import gf
D = Path("/home/shafa/sg_comp/iseg67")


def fn(o):
    out = {"R2g": gf(full(reseed(o.G, o.s), o.t.shape), o.img, 0.02, 1e-3)}
    for m in (("given", "single") if o.domain == "real" else ("single_gen",)):
        k = np.load(D / m / f"{o.id}.npz")["mask"]; assert k.shape == o.t.shape, (k.shape, o.t.shape)
        out[f"iSeg {m.split('_')[0]}"] = ("bin", k)
    return out


if __name__ == "__main__":
    run("lab16", fn, sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 0)
