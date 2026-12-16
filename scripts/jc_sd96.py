#!/usr/bin/env python3
"""Run 96 (runs/96_sd35_b9/PLAN.md): SD 3.5 Medium again, seeded from block 9 (the "semantic grounding expert layer"
reported for SD 3 / SD 3.5 by Seg4Diff, arXiv 2509.18096) and from its neighbours, with sink-free token variants.

Same pipeline, code and search stages as run 95 (scripts/jc_sd35.py); only stage 1's seed options change:
  seed blocks  b8, b9, b10 (single blocks; 0-based, so both readings of "block 9" are covered), b8-10, and b0-23 (run 95's pick)
  seed types   jx, tx, cs as in run 95, plus
               jn = joint softmax with the text keys restricted to the prompt's content tokens (no start token, no end
                    token, no padding: the likely attention sinks), tn = the same with text keys only.
  diagnostic   every single block b0..b23 at r512 / s0.4 / both tokens for jx and tx (not eligible; per-block profile).
Stages 2-4, profiles, fits, thresholds: unchanged (run 95 rules). Eval adds run 95's ungated settings in the same capture.
"""
from __future__ import annotations

import json, os, sys
from pathlib import Path

os.environ.setdefault("SD35_WORK", "/home/shafa/sg_comp/jc_sd96")
os.environ.setdefault("SD35_OUT", "runs/96_sd35_b9")
os.environ.setdefault("SD35_RUN", "96")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import jc_sd35 as S                                                       # noqa: E402

import numpy as np                                                        # noqa: E402

S.TYPES = ("jx", "tx", "jn", "tn", "cs")
ELIG_SB = ("b8", "b9", "b10", "b8-10", "b0-23")
S.SEEDB = {f"b{i}": range(i, i + 1) for i in range(S.NB)}
S.SEEDB.update({"b8-10": range(8, 11), "b0-23": range(0, 24)})
S.STAGE_TXT[1] = "resolution, noise level, seed (blocks 8 / 9 / 10 / 8-10 / all; sink-free token variants; no gate; walk g12-23, tau 0.6, alpha 0.9)"
R95 = json.loads((S.ROOT / "runs/95_sd35/choice4.json").read_text())["arm"]   # run 95's final settings
_word_maps = S.word_maps


def content(I):
    """content-token positions of the encoder copies that I uses: CLIP 1..last word token (start token 0, end token and
    padding dropped), T5 77..last word token (end token and padding dropped)."""
    c, t = [i for i in I if i < S.MAXLEN], [i for i in I if i >= S.MAXLEN]
    return (list(range(1, max(c) + 1)) if c else []) + (list(range(S.MAXLEN, max(t) + 1)) if t else [])


def word_maps(typ, Is, q, k, kt, oi, ot, chunk=1024):
    if typ not in ("jn", "tn"):
        return _word_maps(typ, Is, q, k, kt, oi, ot, chunk)
    out = {}
    for n, I in Is.items():
        C = content(I); pos = {c: j for j, c in enumerate(C)}
        out.update(_word_maps(typ[0] + "x", {n: [pos[i] for i in I]}, q, k, kt[:, C], oi, ot[C], chunk))
    return out


S.word_maps = word_maps
_arms_for = S.arms_for


def arms_for(stage):
    if stage != 1:
        return _arms_for(stage)
    A = [(dict(S.DEF, res=r, sigma=s, typ=t, tok=k, sb=b), True)
         for r in S.RESS for s in S.SIGMAS for t in S.TYPES for k in S.TOKS for b in ELIG_SB]
    A += [(dict(S.DEF, res=512, sigma=0.4, typ=t, tok="both", sb=f"b{i}"), False) for t in ("jx", "tx") for i in range(S.NB)]
    U = {}
    for x, e in A:
        U[S.name(x)] = (x, U[S.name(x)][1] or e) if S.name(x) in U else (x, e)
    return list(U.values())


S.arms_for = arms_for


def eval_arms():
    c = S.choice(4)["arm"]
    return {"none": dict(c, src="none"), "gate": c, "r95none": dict(R95, src="none")}


S.eval_arms = eval_arms


def report(a):
    """run 96 ungated / gated, run 95's ungated settings (same capture), SD 1.5 NEGATE (run 94 capture), NERVE."""
    from collections import defaultdict
    import jc_eval43 as E
    import jc_score44 as S44
    from jc_ladder70 import Set
    from jc_real44 import WORK as W44
    _, H30 = S.S93.split30(); THRG = [round(float(v), 3) for v in S44.THR]; c4 = S.choice(4)
    thr = {"none": c4.get("thr_none", 0.55), "gate": c4.get("thr", 0.55)}
    sets = [("real", "voc", "PASCAL VOC"), ("real", "context", "PASCAL Context"), ("real", "coco", "COCO-Object"),
            ("gen", "voc", "VOC-Sim"), ("gen", "coco", "COCO-Cap")]
    D = {}
    for dom, s, nm in sets:
        d35 = S.W / "eval" / f"scores_{dom}_{s}"; d15 = S.W94 / "sd15" / "eval" / f"scores_{dom}_{s}"
        if not d35.exists():
            continue
        fs = sorted(f for f in d35.glob("*.npz") if ".tmp" not in f.name)
        cls, grp, V = [], [], defaultdict(list)
        for f in fs:
            f15 = d15 / f.name
            nb = (W44 / f"scores_{s}" / f.name) if dom == "real" else (E.WORK / f"{s}_scores" / f.name)
            if not (f15.exists() and nb.exists()):
                continue
            z, z15 = np.load(f), np.load(f15)
            cls.append(str(z["cls"])); grp.append(str(z["img"]))
            V["96:none"].append(z["none|R2|g"][THRG.index(thr["none"])]); V["96:gate"].append(z["gate|R2|g"][THRG.index(thr["gate"])])
            V["95:none"].append(z["r95none|R2|g"][THRG.index(0.55)])
            V["sd15:new"].append(z15["new-g|R2|g"][THRG.index(0.55)]); V["sd15:none"].append(z15["new-n|R2|g"][THRG.index(0.55)])
            V["nerve"].append(np.load(nb)["nerve|own"])
        if not cls:
            continue
        cls, grp = np.array(cls), np.array(grp); V = {k: np.stack(v) for k, v in V.items()}
        subs = [(nm, np.ones(len(cls), bool))] + ([("COCO, 30 held-out classes", np.isin(cls, H30))] if nm == "COCO-Object" else [])
        for lab, sel in subs:
            D[lab] = (Set(cls[sel], grp[sel], a.boot, seed=S.SEED), {k: v[sel] for k, v in V.items()}, int(sel.sum()))
    rows = [("SD 3.5, no gate (run 96 settings)", "96:none"), ("SD 3.5, NEGATE (run 96 settings)", "96:gate"),
            ("SD 3.5, no gate (run 95 settings, same capture)", "95:none"), ("SD 1.5, no gate (adopted)", "sd15:none"),
            ("SD 1.5, NEGATE (adopted, protocol 144)", "sd15:new"), ("NERVE (as released)", "nerve")]
    L = ["# Run 96: SD 3.5 Medium seeded from block 9 (`PLAN.md`)\n",
         f"Run 96 settings: `{c4['name']}`; threshold no gate {thr['none']:g}, gated {thr['gate']:g}. Run 95 ungated settings "
         f"`{S.name(dict(R95, src='none'))}` at 0.55, same capture. SD 1.5 from run 94's capture (0.55); NERVE from runs 43 / 44. "
         f"Same items in every row; class-macro mIoU; paired photo / image bootstrap ({a.boot}).\n",
         "| | " + " | ".join(f"{k} ({v[2]})" for k, v in D.items()) + " |", "|---|" + "---:|" * len(D)]
    for lab, k in rows:
        L.append(f"| {lab} | " + " | ".join(f"{St.miou(V[k]):.3f}" for St, V, _ in D.values()) + " |")
    L += ["\n## Differences [95%]\n", "| | " + " | ".join(D) + " |", "|---|" + "---|" * len(D)]
    comps = (("Run 96 no gate − run 95 no gate", "96:none", "95:none"), ("Gate gain (run 96)", "96:gate", "96:none"),
             ("Run 96 NEGATE − SD 1.5 NEGATE (adopted)", "96:gate", "sd15:new"), ("Run 96 no gate − SD 1.5 no gate", "96:none", "sd15:none"),
             ("Run 96 NEGATE − NERVE", "96:gate", "nerve"))
    for lab, x, y in comps:
        c = []
        for St, V, _ in D.values():
            d = St.boot(V[x]) - St.boot(V[y]); c.append(f"{St.miou(V[x]) - St.miou(V[y]):+.3f} [{np.nanpercentile(d, 2.5):+.3f}, {np.nanpercentile(d, 97.5):+.3f}]")
        L.append(f"| {lab} | " + " | ".join(c) + " |")
    real = [k for k in ("PASCAL VOC", "PASCAL Context", "COCO-Object") if k in D]
    if len(real) == 3:
        for lab, x, y in (("Primary: run 96 NEGATE − SD 1.5 NEGATE (adopted)", "96:gate", "sd15:new"),
                          ("Secondary 1: run 96 no gate − run 95 no gate (same capture)", "96:none", "95:none"),
                          ("Secondary 2: run 96 gate gain", "96:gate", "96:none")):
            pt = np.mean([D[k][0].miou(D[k][1][x]) - D[k][0].miou(D[k][1][y]) for k in real])
            bd = np.mean([D[k][0].boot(D[k][1][x]) - D[k][0].boot(D[k][1][y]) for k in real], 0)
            lo, hi = np.nanpercentile(bd, 2.5), np.nanpercentile(bd, 97.5)
            L.append(f"\n**{lab}, mean over the three real sets = {pt:+.3f} [{lo:+.3f}, {hi:+.3f}] → {'PASSED' if lo > 0 else 'FAILED'}** (lower bound must be > 0)\n")
    txt = "\n".join(L) + "\n"; print(txt); S.OUT.mkdir(parents=True, exist_ok=True); (S.OUT / f"result{a.tag}.md").write_text(txt)


S.report = report

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    for c in ("emb", "dev", "score", "select", "prof", "fit", "eval", "report"):
        p = sp.add_parser(c); p.add_argument("--stage", type=int, default=1); p.add_argument("--blocks", default=",".join(map(str, S.GCAND)))
        p.add_argument("--src", choices=["voc", "context", "coco", "gvoc", "gcoco"], default="voc")
        p.add_argument("--shard", type=int, default=0); p.add_argument("--num-shards", type=int, default=1)
        p.add_argument("--limit", type=int, default=0); p.add_argument("--workers", type=int, default=16)
        p.add_argument("--boot", type=int, default=2000); p.add_argument("--tag", default="")
        p.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    {"emb": S.emb, "dev": S.dev, "score": S.score, "select": S.select, "prof": S.prof, "fit": S.fit, "eval": S.eval_,
     "report": S.report}[a.cmd](a)
