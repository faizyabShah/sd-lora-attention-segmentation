"""Run 122b confirmation (rule fixed on dev before this set was scored). Dataset mIoU over the 18 word classes vs SegFormer
pseudo truth, image-level bootstrap (2000) for differences. Arms:
  base  = keep every queried word, things-first merge (the earlier report's merged map)
  check = presence check (max CLIP prob over 18 names of mean-fill crop and in-mask patches >= 0.2), stuff largest-first, things on top
for NEGATE (gated) and no gate; query modes all-18 (primary) and prompt-named (secondary)."""
import os, sys
import numpy as np
sys.path.insert(0, "/home/shafa/sg_comp/tmp/cs")
import pres
from pres import load, scores, truth, WORDS, IDX
from pathlib import Path

KIND, TAU = "fill+patch", 0.2


def per_image(d, arm, mode, rule):
    R, C = load(d, arm); d = Path(d); out = []
    for f in sorted(x for x in d.glob(f"*_{arm}.npz") if not x.name.startswith("clip")):
        stem = f.name[:-len(f"_{arm}.npz")]; img = f"{stem}.png"; z = np.load(f); ws = [str(w) for w in z["words"]]; M = z["maps"].astype(np.float32)
        sel = [i for i, w in enumerate(ws) if mode == "all" or R[(img, w)].get("listed")]
        if rule == "base":
            pres.MERGE = "things"; keep = sel
        else:
            pres.MERGE = "stuffarea"; sc = scores(R, C, img, [ws[i] for i in sel], KIND); keep = [i for i in sel if sc[ws[i]] >= TAU]
        L = pres.merge(M, ws, keep); T = truth(np.load(d / f"{stem}_sf.npz")["lab"]); v = T != 255
        I = np.array([((L == k) & v & (T == k)).sum() for k in range(len(WORDS))], float)
        U = np.array([(((L == k) & v) | (T == k)).sum() for k in range(len(WORDS))], float)
        out.append((img, I, U))
    return out


def miou(I, U):
    ok = U > 0; return 100 * np.mean(I[ok] / U[ok])


def main(d):
    res = {}
    for mode in ("all", "listed"):
        for arm in ("ours", "n"):
            for rule in ("base", "check"):
                pi = per_image(d, arm, mode, rule); res[(mode, arm, rule)] = pi
                I = sum(p[1] for p in pi); U = sum(p[2] for p in pi)
                pc = {WORDS[k]: 100 * I[k] / U[k] for k in range(len(WORDS)) if U[k] > 0}
                print(f"{mode:6s} {arm:4s} {rule:5s} mIoU {miou(I, U):.1f} | " + " ".join(f"{w}:{v:.0f}" for w, v in pc.items()), flush=True)
    rng = np.random.default_rng(0)
    def diff(a, b, name):
        A, B = res[a], res[b]; n = len(A); IA = np.stack([p[1] for p in A]); UA = np.stack([p[2] for p in A]); IB = np.stack([p[1] for p in B]); UB = np.stack([p[2] for p in B])
        d0 = miou(IA.sum(0), UA.sum(0)) - miou(IB.sum(0), UB.sum(0)); bs = []
        for _ in range(2000):
            j = rng.integers(0, n, n); bs.append(miou(IA[j].sum(0), UA[j].sum(0)) - miou(IB[j].sum(0), UB[j].sum(0)))
        lo, hi = np.percentile(bs, [2.5, 97.5]); print(f"{name:55s} {d0:+.1f} [{lo:+.1f}, {hi:+.1f}]  (n={n} images)")
    diff(("all", "ours", "check"), ("all", "ours", "base"), "PRIMARY all-18: NEGATE check - NEGATE base")
    diff(("listed", "ours", "check"), ("listed", "ours", "base"), "listed: NEGATE check - NEGATE base")
    diff(("all", "ours", "check"), ("all", "n", "check"), "all-18: NEGATE check - no gate check")
    diff(("listed", "ours", "check"), ("listed", "n", "check"), "listed: NEGATE check - no gate check")
    diff(("all", "ours", "check"), ("listed", "ours", "base"), "all-18 check - listed base (earlier report's setting)")

if __name__ == "__main__":
    main(sys.argv[1])
