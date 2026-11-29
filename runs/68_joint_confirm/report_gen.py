"""runs/68_joint_confirm/PREREG.md section 4 (descriptive): caption-joint attribution prompt on COCO-Cap.
The 208 images with caption competitors take both arms from run 68's regeneration; the other images take both arms
from run 66's counts (uL|R2|g), so every pair is from one capture. Class-macro mIoU at 0.55, 2,000 image bootstrap."""
import sys; sys.path.insert(0, "scripts")
from pathlib import Path
import numpy as np
import jc_score44 as S44
T55 = S44.T55; rng = np.random.default_rng(0)
N = {f.stem: np.load(f) for f in Path("/home/shafa/sg_comp/jc_d168/scores").glob("*.npz")}
rows = []
for f in sorted(Path("/home/shafa/sg_comp/jc_d166/scores_gen_coco").glob("*.npz")):
    if ".tmp" in f.name: continue
    z = np.load(f)
    if f.stem in N:
        n = N[f.stem]; a, b = n["uL|R2|g"][T55], n["uL|JT|g"][T55]; comp = True
    else:
        a = b = z["uL|R2|g"][T55]; comp = False
    rows.append((f.stem, str(z["cls"]), bool(z["wi"]), comp, a[:3].astype(float), b[:3].astype(float)))
assert sum(r[3] for r in rows) == len(N), (sum(r[3] for r in rows), len(N))
def miou(R, k):
    I, U = {}, {}
    for r in R:
        c = r[k]; I[r[1]] = I.get(r[1], 0) + c[0]; U[r[1]] = U.get(r[1], 0) + c.sum()
    return np.mean([I[c] / max(U[c], 1) for c in I])
def line(nm, R):
    a, b = miou(R, 4), miou(R, 5); B = [rng.integers(0, len(R), len(R)) for _ in range(2000)]
    d = [miou([R[i] for i in ix], 5) - miou([R[i] for i in ix], 4) for ix in B]
    return f"| {nm} | {len(R)} | {a:.3f} | {b:.3f} | {b - a:+.3f} [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}] |"
L = ["# Run 68, generated part (descriptive): caption-joint attribution prompt on COCO-Cap\n",
     "| Subset | Images | R2g (paper 2) | JT | Δ [95%] |", "|---|---:|---:|---:|---|",
     line("COCO-Cap, all", rows), line("caption names another VOC class", [r for r in rows if r[3]]),
     line("word in prompt", [r for r in rows if r[2]]), line("word not in prompt", [r for r in rows if not r[2]]),
     line("with competitors, word in prompt", [r for r in rows if r[3] and r[2]]),
     line("with competitors, word not in prompt", [r for r in rows if r[3] and not r[2]]),
     "\nVOC-Sim: no caption names a second VOC class, so JT = R2g on every image (Δ = 0)."]
txt = "\n".join(L) + "\n"; print(txt); Path("runs/68_joint_confirm/result_gen.md").write_text(txt)
