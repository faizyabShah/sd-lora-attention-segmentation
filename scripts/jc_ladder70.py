#!/usr/bin/env python3
"""Run 70 addendum (descriptive, owner request): component ladder of the current method on all five benchmarks, with
paper 2's rows and the BRACE-era method.
  brace  : BRACE (A3 SA-weighted seed, no gate, V3 hierarchy, DenseCRF on the 0.55 mask) from run 43's saved maps on the
           generated sets (run 43 never scored w-|V3 + CRF). Run 43 is a different regeneration from run 66/70 (same truth
           masks, images differ by ~0.24/255): BRACE and NERVE rows are therefore NOT paired with the ladder.
  report : -> runs/70_unified_graph/ladder.md"""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
E43 = Path("/home/shafa/sg_comp/jc_eval43"); O66 = Path("/home/shafa/sg_comp/jc_d166"); N70 = Path("/home/shafa/sg_comp/jc_d170")


def brace_one(job):
    f, o = Path(job[0]), Path(job[1])
    if o.exists(): return
    import jc_score44 as S44
    from src.segmentation.ovam_full import _import_densecrf, apply_ovam_densecrf
    st, cc, THR, T55 = S44.st, S44.cc, S44.THR, S44.T55; _import_densecrf(st.CRF_SITE)
    z = np.load(f); truth = z["truth"].astype(bool); v = np.ones_like(truth); ot = np.zeros_like(truth); names = [str(x) for x in z["names"]]; res = {"cls": str(z["cls"])}
    for nm in ("w-|V3", "wHL|V3"):
        x = st.up(st.mm(z["maps"][names.index(nm)].astype(np.float32)), truth.shape)
        res[f"{nm}|crf"] = cc.counts(apply_ovam_densecrf(z["image"], x >= THR[T55], st.CRF_SITE).astype(bool)[None], truth, v, ot)[0]
    tmp = o.with_name(o.stem + ".tmp.npz"); np.savez(tmp, **res); os.replace(tmp, o)


def brace(a):
    from multiprocessing import get_context
    jobs = []
    for s in ("voc", "coco"):
        out = N70 / f"brace_{s}"; out.mkdir(parents=True, exist_ok=True)
        jobs += [(str(f), str(out / f.name)) for f in sorted((E43 / s).glob("*.npz")) if ".tmp" not in f.name]
    with get_context("fork").Pool(a.workers) as p:
        for _ in p.imap_unordered(brace_one, jobs, chunksize=8): pass
    print("brace scored", len(jobs))


class Set:
    """class-macro mIoU at 0.55 with a paired group (photo / image) bootstrap"""
    def __init__(self, cls, grp, nb, seed=0):
        self.C, ci = np.unique(cls, return_inverse=True); self.G, gi = np.unique(grp, return_inverse=True); self.ci, self.gi = ci, gi
        rng = np.random.default_rng(seed); self.W = np.stack([np.bincount(rng.integers(0, len(self.G), len(self.G)), minlength=len(self.G)) for _ in range(nb)]).astype(np.float32)
    def mats(self, cnt):
        tp = cnt[:, 0].astype(np.float64); un = cnt[:, :3].sum(1).astype(np.float64); P, C = len(self.G), len(self.C)
        I = np.zeros((P, C)); U = np.zeros((P, C)); np.add.at(I, (self.gi, self.ci), tp); np.add.at(U, (self.gi, self.ci), un); return I, U
    def miou(self, cnt):
        I, U = self.mats(cnt); i, u = I.sum(0), U.sum(0); return float(np.mean(i[u > 0] / u[u > 0]))
    def boot(self, cnt):
        I, U = self.mats(cnt); i, u = self.W @ I, self.W @ U
        with np.errstate(invalid="ignore", divide="ignore"): r = np.where(u > 0, i / u, np.nan)
        return np.nanmean(r, 1)
    def delta(self, a, b):
        d = self.boot(a) - self.boot(b); return self.miou(a) - self.miou(b), np.percentile(d, 2.5), np.percentile(d, 97.5)


def report(a):
    import jc_score44 as S44
    from jc_real44 import WORK as W44
    T55 = S44.T55
    at = lambda v: v[T55] if v.ndim == 2 else v          # per item: [thresholds, 5] -> 0.55 row
    def load(d):
        fs = sorted(f for f in d.glob("*.npz") if ".tmp" not in f.name); return {f.stem: np.load(f) for f in fs}
    LAD = [("cross-attention only (no gate)", "u-|seed|raw"), ("+ self-attention walk", "u-|D1|raw"), ("+ gate", "uL|D1|raw"),
           ("+ re-seeding", "uL|R2|raw"), ("+ guided filter (= current method)", "uL|R2|g")]
    L = ["# Component ladder on all benchmarks, with paper 2 and BRACE (descriptive, owner request)\n",
         "Class-macro mIoU at 0.55. Steps are paired within one capture (image / photo bootstrap 2000). "
         "Generated, current: graph from one t = 100 pass over the image (run 70). Generated, paper 2: generation-time graph (run 66, same images and seeds). "
         "Real: run 66 (real photos already use the one-pass graph). BRACE and NERVE on generated come from run 43's regeneration "
         "(identical truth masks, images differ by ~0.24/255), so they are not paired with the ladder; no BRACE run exists on the real benchmarks.\n"]
    cols = []
    for s, nm in (("voc", "VOC-Sim"), ("coco", "COCO-Cap")):
        N, O = load(N70 / f"scores_gen_{s}"), load(O66 / f"scores_gen_{s}"); ids = sorted(O); assert sorted(N) == ids
        S = Set(np.array([str(O[i]["cls"]) for i in ids]), np.array(ids), a.boot)
        g = lambda D, k: np.stack([at(D[i][k]) for i in ids])
        B = load(E43 / f"{s}_scores"); bc = load(N70 / f"brace_{s}"); bi = sorted(B); SB = Set(np.array([str(B[i]["cls"]) for i in bi]), np.array(bi), a.boot)
        gb = lambda D, k: np.stack([at(D[i][k]) for i in bi])
        cols.append((nm, S, {"cur": {k: g(N, k) for _, k in LAD}, "p2": {k: g(O, k) for _, k in LAD} | {"V0": g(O, "uL|V0|raw"), "crf": g(O, "uL|R2|crf")}},
                     {"BRACE (CA seed + hierarchy + DenseCRF)": SB.miou(gb(bc, "w-|V3|crf")), "BRACE without DenseCRF": SB.miou(gb(B, "w-|V3|raw")),
                      "BRACE + gate": SB.miou(gb(bc, "wHL|V3|crf")), "NERVE (as released)": SB.miou(gb(B, "nerve|own")), "SCLIP": SB.miou(gb(B, "sclip|own"))}))
    for s, nm in (("voc", "PASCAL VOC"), ("context", "PASCAL Context"), ("coco", "COCO-Object")):
        O = load(O66 / f"scores_real_{s}"); ids = sorted(O)
        S = Set(np.array([str(O[i]["cls"]) for i in ids]), np.array([str(O[i]["img"]) for i in ids]), a.boot)
        g = lambda k: np.stack([at(O[i][k]) for i in ids]); base = {}
        for b in ("nerve|own", "iseg|own"):
            v = []
            for i in ids:
                f = W44 / f"scores_{s}" / f"{i}.npz"
                z = np.load(f) if f.exists() else None
                if z is None or b not in z.files: v = None; break
                v.append(at(z[b]))
            if v is not None: base[{"nerve|own": "NERVE (as released)", "iseg|own": "iSeg (as released)"}[b]] = S.miou(np.stack(v))
        cur = {k: g(k) for _, k in LAD}
        cols.append((nm, S, {"cur": cur, "p2": cur | {"V0": g("uL|V0|raw"), "crf": g("uL|R2|crf")}}, base))
    hdr = "| | " + " | ".join(c[0] for c in cols) + " |"; sep = "|---|" + "---:|" * len(cols)
    L += ["## 1. Ladder of the current method (mIoU; step Δ vs the row above [95%])\n", hdr, sep]
    for j, (lab, k) in enumerate(LAD):
        cells = []
        for nm, S, M, _ in cols:
            m = S.miou(M["cur"][k])
            if j == 0: cells.append(f"{m:.3f}")
            else:
                d = S.delta(M["cur"][k], M["cur"][LAD[j - 1][1]]); cells.append(f"{m:.3f} ({d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}])")
        L.append(f"| {lab} | " + " | ".join(cells) + " |")
    L += ["\n## 2. Current method vs paper 2 and BRACE (mIoU)\n", hdr, sep]
    rows = [("**current method** (one-pass graph everywhere)", lambda nm, S, M, X: f"**{S.miou(M['cur']['uL|R2|g']):.3f}**"),
            ("paper 2 now (generation-time graph on generated)", lambda nm, S, M, X: f"{S.miou(M['p2']['uL|R2|g']):.3f}"),
            ("paper 2 now, DenseCRF instead of filter", lambda nm, S, M, X: f"{S.miou(M['p2']['crf']):.3f}"),
            ("paper 2 earlier (gated seed + two-step propagation)", lambda nm, S, M, X: f"{S.miou(M['p2']['V0']):.3f}")]
    for lab in ("BRACE (CA seed + hierarchy + DenseCRF)", "BRACE without DenseCRF", "BRACE + gate", "NERVE (as released)", "iSeg (as released)", "SCLIP"):
        rows.append((lab, lambda nm, S, M, X, lab=lab: f"{X[lab]:.3f}" if lab in X else "—"))
    for lab, f in rows: L.append(f"| {lab} | " + " | ".join(f(*c) for c in cols) + " |")
    L += ["\n## 3. Paired differences of the current method [95%]\n", hdr, sep]
    for lab, k in (("− paper 2 now", "uL|R2|g"), ("− paper 2 earlier", "V0"), ("− paper 2 now with DenseCRF", "crf")):
        L.append(f"| {lab} | " + " | ".join("{:+.3f} [{:+.3f}, {:+.3f}]".format(*S.delta(M["cur"]["uL|R2|g"], M["p2"][k])) for nm, S, M, _ in cols) + " |")
    (ROOT / "runs/70_unified_graph/ladder.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("brace"); p.add_argument("--workers", type=int, default=16)
    p = sp.add_parser("report"); p.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args(); {"brace": brace, "report": report}[a.cmd](a)
