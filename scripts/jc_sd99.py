#!/usr/bin/env python3
"""Run 99 (runs/99_sd35_walk/PLAN.md): SD 3.5 Medium walk graph built differently, with run 98's output-space seed, no gate.

Arm = seed (sigma, typ, tok, sb) + graph (gs source, gb blocks, gr pass resolution, tau) + walk (alpha, rs re-seeding threshold).
  gs  jq  joint-attention image q . image k per head (current graph)
      sa  image-only self-attention (attn2, blocks 0-12) q . k per head
      of  cosine of the image attention outputs (pre-projection), per head (24 x 64), logits cos / 0.1
      hf  cosine of the block-output hidden states (whole vector), logits cos / 0.1
  rows softmax(logits / tau), mean over the block group; gr 1024 = second pass of the photo at the same sigma (seed upsampled).
Stage 1 graph (alpha 0.9, rs 0.55), stage 2 alpha x rs; eval N / W / A / A+new walk.
"""
from __future__ import annotations

import argparse, json, math, os, sys, time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("SD35_WORK", "/home/shafa/sg_comp/jc_sd99")
os.environ.setdefault("SD35_OUT", "runs/99_sd35_walk")
os.environ.setdefault("SD35_RUN", "99")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import jc_sd98 as M                                                       # noqa: E402
S = M.S

import numpy as np                                                        # noqa: E402

GB = {"g0-11": range(0, 12), "g6-17": range(6, 18), "g12-23": range(12, 24), "b7-11": range(7, 12),
      "s0-12": range(0, 13), "s0-5": range(0, 6), "s6-12": range(6, 13)}
GSRC = {"jq": ("g0-11", "g6-17", "g12-23", "b7-11"), "of": ("g0-11", "g6-17", "g12-23", "b7-11"),
        "hf": ("g0-11", "g6-17", "g12-23", "b7-11"), "sa": ("s0-12", "s0-5", "s6-12")}
GRES = (512, 1024)
TAUS = (0.4, 0.6, 0.8, 1.0)
ALPHAS, RSS = (0.8, 0.9, 0.95), (0.45, 0.55, 0.65)
SEEDW = dict(sigma=0.4, typ="ao.k0", tok="clip", sb="b7-11")
SEEDA = dict(sigma=0.25, typ="tn", tok="clip", sb="b9")
INC = dict(SEEDW, gs="jq", gb="g12-23", gr=512, tau=0.6, alpha=0.9, rs=0.55, src="none")
MARGIN, GUARD = 0.005, 0.010
STAGE_TXT = {1: "walk graph: source x blocks x graph resolution x tau (seed W, no gate, alpha 0.9, re-seeding 0.55)",
             2: "walk constants: alpha x re-seeding threshold (stage 1 graph)"}


def name(x):
    f = lambda v: f"{float(v):g}"
    return (f"s{f(x['sigma'])}|{x['typ']}-{x['tok']}|{x['sb']}|{x['gs']}.{x['gb']}|gr{x['gr']}|tau{f(x['tau'])}"
            f"|a{f(x['alpha'])}|rs{f(x['rs'])}")


def choice(k):
    return json.loads((S.W / f"choice{k}.json").read_text())


# ---------------------------------------------------------------- model: run 98's + attn2 queries / keys
def load():
    import torch
    from diffusers.models.attention_processor import JointAttnProcessor2_0
    pipe, rec = M.load(); rec.d2 = {}
    base = JointAttnProcessor2_0()

    class Proc2:
        def __init__(self, i):
            self.i = i

        def __call__(self, attn, hidden_states, *args, **kwargs):
            if rec.mode == "full":
                B = hidden_states.shape[0]; q = attn.to_q(hidden_states); k = attn.to_k(hidden_states); hd = k.shape[-1] // attn.heads
                sh = lambda x: x.view(B, -1, attn.heads, hd).transpose(1, 2)
                q, k = sh(q), sh(k)
                if attn.norm_q is not None:
                    q = attn.norm_q(q)
                if attn.norm_k is not None:
                    k = attn.norm_k(k)
                rec.d2[self.i] = dict(q=q[0].detach().clone(), k=k[0].detach().clone())
            return base(attn, hidden_states, *args, **kwargs)
    n2 = 0
    for i, blk in enumerate(pipe.transformer.transformer_blocks):
        if getattr(blk, "use_dual_attention", False):
            blk.attn2.set_processor(Proc2(i)); n2 += 1
    assert n2 == 13, n2
    _clear = rec.clear

    def clear():
        _clear(); rec.d2 = {}
    rec.clear = clear
    return pipe, rec


# ---------------------------------------------------------------- graphs, walk
def build_graph(rec, gs, gb, tau):
    import torch
    import torch.nn.functional as F
    bl = list(GB[gb])
    if gs == "jq":
        return S.S92.graph([(rec.d[b]["q"], rec.d[b]["k"]) for b in bl], tau)
    if gs == "sa":
        return S.S92.graph([(rec.d2[b]["q"], rec.d2[b]["k"]) for b in bl], tau)
    G = 0
    for b in bl:
        if gs == "of":
            o = rec.d[b]["oi"].float(); N = o.shape[0]; u = F.normalize(o.view(N, S.NH, -1).transpose(0, 1), dim=-1)
        else:
            u = F.normalize(rec.h[b][0].float(), dim=-1)[None]
        G = G + torch.softmax(torch.bmm(u, u.transpose(1, 2)) / (0.1 * tau), dim=-1)
    return G / len(bl)


def r2(G, Sd, alpha, rs):
    import torch
    r = S.mm(S.S92.walk(G, Sd, alpha))
    for _ in range(2):
        r = S.mm(S.S92.walk(G, torch.maximum(Sd, (r >= rs).float()), alpha))
    return r


def seed_maps(rec, idx, cr, word, seeds):
    """seed dicts -> {seed key: [N] on the pass grid}"""
    import torch
    out = {}
    for sd in seeds:
        ms = []
        for b in S.SEEDB[sd["sb"]]:
            if M.is_new(sd["typ"]):
                sp, cs = sd["typ"].split(".")
                ms.append(S.mm(M.concept_map(rec, b, sp, cs, sd["tok"], cr, [word])))
            else:
                d = rec.d[b]; ms.append(S.mm(S.word_maps(sd["typ"], {0: idx[sd["tok"]]}, d["q"], d["k"], d["kt"], d["oi"], d["ot"])[0]))
        out[skey(sd)] = S.mm(torch.stack(ms).mean(0))
    return out


def skey(x):
    return (float(x["sigma"]), x["typ"], x["tok"], x["sb"])


def compute(pipe, rec, img, key, word, arms, fits=None, noise_seed=0):
    """-> {name: (seed [4096], R2 [4096])} on the 64 x 64 grid."""
    import torch
    out = {}; z = {512: S.latent(pipe, img, 512)}
    for sg in sorted({float(x["sigma"]) for x in arms}):
        As = [x for x in arms if float(x["sigma"]) == sg]
        seeds = {skey(x): x for x in As}
        rec.mode = "full"; rec.clear(); idx, cr = M.forward(pipe, rec, z[512], sg, word, [word], noise_seed)
        SM = seed_maps(rec, idx, cr, word, list(seeds.values()))                   # [1024] each (32 x 32)
        SM64 = {k: S.up64(v[None], 32)[0] for k, v in SM.items()}
        for gr in sorted({x["gr"] for x in As}):
            Ag = [x for x in As if x["gr"] == gr]
            if gr == 1024:
                if 1024 not in z:
                    z[1024] = S.latent(pipe, img, 1024)
                rec.clear(); M.forward(pipe, rec, z[1024], sg, word, [word], noise_seed)
            for gk in sorted({(x["gs"], x["gb"], float(x["tau"])) for x in Ag}):
                G = build_graph(rec, *gk); Ak = [x for x in Ag if (x["gs"], x["gb"], float(x["tau"])) == gk]
                for wk in sorted({(float(x["alpha"]), float(x["rs"])) for x in Ak}):
                    Aw = [x for x in Ak if (float(x["alpha"]), float(x["rs"])) == wk]
                    src = SM64 if gr == 1024 else SM
                    Sd = torch.stack([src[skey(x)] for x in Aw]); R = r2(G, Sd, *wk)
                    Rx = R if gr == 1024 else S.up64(R, 32)
                    for j, x in enumerate(Aw):
                        out[name(x)] = (SM64[skey(x)], Rx[j])
                del G
        rec.clear()
    torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------- arms
def arms_for(stage):
    if stage == 1:
        A = [(dict(INC, gs=g, gb=b, gr=r, tau=t), True) for g, bs in GSRC.items() for b in bs for r in GRES for t in TAUS]
    else:
        c = choice(1)["arm"]; A = [(c, True)] + [(dict(c, alpha=a, rs=r), True) for a in ALPHAS for r in RSS]
    U = {}
    for x, e in A:
        U.setdefault(name(x), (x, e))
    return list(U.values())


def select(a):
    X = json.loads((S.W94 / "dev94" / "items.json").read_text()); sd = S.W / f"s{a.stage}"; per = {}
    for f in sorted((sd / "scores").glob("*.npz")):
        if ".tmp" not in f.name:
            z = np.load(f); per[f.stem] = {str(k): c for k, c in zip(z["keys"], z["c"])}
    it = [x for x in X if x["id"] in per]; keys = sorted(set.intersection(*[set(per[x["id"]]) for x in it]))
    C = {k: np.stack([per[x["id"]][k] for x in it]) for k in keys}; E = S.S94.Cols(it, a.boot)
    AE = arms_for(a.stage); arm_of = {name(x): x for x, _ in AE}; el = {name(x) for x, e in AE if e}
    assert set(arm_of) == set(C), sorted(set(arm_of) ^ set(C))[:5]
    sc = {k: E.score(v[:, S.I55]) for k, v in C.items()}; cl = {k: E.cols(v[:, S.I55]) for k, v in C.items()}
    ki = name(INC) if a.stage == 1 else name(choice(1)["arm"])
    bi = E.boot(C[ki][:, S.I55]); lb = {k: float(np.percentile(E.boot(C[k][:, S.I55]) - bi, 2.5)) for k in C}
    ok = {k for k in el if all(cl[k][c] >= cl[ki][c] - GUARD for c in cl[ki])}
    ad = {k for k in ok if k != ki and sc[k] >= sc[ki] + MARGIN and lb[k] > 0}
    win = max(ad, key=lambda k: sc[k]) if ad else ki; best = max(el, key=lambda k: sc[k])
    res = {"arm": arm_of[win], "name": win, "score": sc[win], "incumbent": ki, "inc_score": sc[ki], "best": best, "items": len(it)}
    (S.W / f"choice{a.stage}.json").write_text(json.dumps(res, indent=1))
    L = [f"# Run 99 stage {a.stage} (SD 3.5 Medium): {STAGE_TXT[a.stage]}\n",
         f"dev94, {len(it)} of {len(X)} items; guided filter; class-macro mIoU at 0.55, mean of the columns "
         f"({', '.join(f'{c} {len(E.ix[c])}' for c in E.S)}). Rule: ≥ +{MARGIN} over the incumbent, paired bootstrap lower bound > 0, "
         f"no column down by more than {GUARD}.\n",
         f"Incumbent `{ki}` {sc[ki]:.4f}; best `{best}` {sc[best]:.4f}; **chosen `{win}` {sc[win]:.4f}**.\n",
         "| Arm | Score | − inc. [LB] | " + " | ".join(E.S) + " | guard |", "|---|---:|---:|" + "---:|" * len(E.S) + "---|"]
    order = sorted(sc, key=lambda k: -sc[k])
    for k in order[:50] + [k for k in order[50:] if k == ki]:
        L.append(f"| `{k}` | {sc[k]:.4f} | {sc[k] - sc[ki]:+.4f} [{lb[k]:+.4f}] | " + " | ".join(f"{cl[k][c]:.4f}" for c in E.S) +
                 f" | {'ok' if k in ok else 'fails'} |")
    if a.stage == 1:
        get = {"gs": lambda x: x["gs"], "gr": lambda x: x["gr"], "tau": lambda x: x["tau"], "gs.gb": lambda x: f"{x['gs']}.{x['gb']}"}
        for fld, vals in (("gs", tuple(GSRC)), ("gr", GRES), ("tau", TAUS), ("gs.gb", tuple(f"{g}.{b}" for g, bs in GSRC.items() for b in bs))):
            L.append(f"\nBest arm per {fld}: " + "; ".join(f"{v}: {max(sc[k] for k in el if get[fld](arm_of[k]) == v):.4f}" for v in vals))
    txt = "\n".join(L) + "\n"; print(txt); S.OUT.mkdir(parents=True, exist_ok=True); (S.OUT / f"stage{a.stage}.md").write_text(txt)


# ---------------------------------------------------------------- eval / report
def eval_arms():
    c = choice(2)["arm"]
    return {"N": c, "W": INC, "A": dict(INC, **SEEDA), "AN": dict(c, **SEEDA)}


def report(a):
    import jc_eval43 as E
    import jc_score44 as S44
    from jc_ladder70 import Set
    from jc_real44 import WORK as W44
    _, H30 = S.S93.split30(); THRG = [round(float(v), 3) for v in S44.THR]; i55 = THRG.index(0.55); P = eval_arms()
    sets = [("real", "voc", "PASCAL VOC"), ("real", "context", "PASCAL Context"), ("real", "coco", "COCO-Object"),
            ("gen", "voc", "VOC-Sim"), ("gen", "coco", "COCO-Cap")]
    D = {}
    for dom, s, nm in sets:
        d35 = S.W / "eval" / f"scores_{dom}_{s}"; d15 = S.W94 / "sd15" / "eval" / f"scores_{dom}_{s}"
        if not d35.exists():
            continue
        cls, grp, V = [], [], defaultdict(list)
        for f in sorted(f for f in d35.glob("*.npz") if ".tmp" not in f.name):
            f15 = d15 / f.name
            nb = (W44 / f"scores_{s}" / f.name) if dom == "real" else (E.WORK / f"{s}_scores" / f.name)
            if not (f15.exists() and nb.exists()):
                continue
            z, z15 = np.load(f), np.load(f15)
            cls.append(str(z["cls"])); grp.append(str(z["img"]))
            for n in P:
                V[n].append(z[f"{n}|R2|g"][i55])
            V["sd15:none"].append(z15["new-n|R2|g"][i55]); V["sd15:new"].append(z15["new-g|R2|g"][i55]); V["nerve"].append(np.load(nb)["nerve|own"])
        if not cls:
            continue
        cls, grp = np.array(cls), np.array(grp); V = {k: np.stack(v) for k, v in V.items()}
        subs = [(nm, np.ones(len(cls), bool))] + ([("COCO, 30 held-out classes", np.isin(cls, H30))] if nm == "COCO-Object" else [])
        for lab, sel in subs:
            D[lab] = (Set(cls[sel], grp[sel], a.boot, seed=S.SEED), {k: v[sel] for k, v in V.items()}, int(sel.sum()))
    rows = [("SD 3.5, N: W seed + run 99 walk", "N"), ("SD 3.5, W: W seed + old walk (run 98)", "W"),
            ("SD 3.5, A: attention-map seed + old walk", "A"), ("SD 3.5, A seed + run 99 walk", "AN"),
            ("SD 1.5, no gate (adopted)", "sd15:none"), ("SD 1.5, NEGATE (adopted, protocol 144)", "sd15:new"), ("NERVE (as released)", "nerve")]
    L = ["# Run 99: SD 3.5 Medium walk graph, no gate (`PLAN.md`)\n",
         "Arms: " + "; ".join(f"{n} `{name(x)}`" for n, x in P.items()) + ". Threshold 0.55, guided filter; SD 1.5 from run 94's capture; "
         f"NERVE from runs 43 / 44. Same items in every row; class-macro mIoU; paired photo / image bootstrap ({a.boot}).\n",
         "| | " + " | ".join(f"{k} ({v[2]})" for k, v in D.items()) + " |", "|---|" + "---:|" * len(D)]
    for lab, k in rows:
        L.append(f"| {lab} | " + " | ".join(f"{St.miou(V[k]):.3f}" for St, V, _ in D.values()) + " |")
    L += ["\n## Differences [95%]\n", "| | " + " | ".join(D) + " |", "|---|" + "---|" * len(D)]
    for lab, x, y in (("N − W", "N", "W"), ("N − A", "N", "A"), ("A + new walk − A", "AN", "A"), ("N − SD 1.5 no gate", "N", "sd15:none"),
                      ("N − SD 1.5 NEGATE", "N", "sd15:new"), ("N − NERVE", "N", "nerve")):
        c = []
        for St, V, _ in D.values():
            d = St.boot(V[x]) - St.boot(V[y]); c.append(f"{St.miou(V[x]) - St.miou(V[y]):+.3f} [{np.nanpercentile(d, 2.5):+.3f}, {np.nanpercentile(d, 97.5):+.3f}]")
        L.append(f"| {lab} | " + " | ".join(c) + " |")
    real = [k for k in ("PASCAL VOC", "PASCAL Context", "COCO-Object") if k in D]
    if len(real) == 3:
        m = lambda x: np.mean([D[k][0].miou(D[k][1][x]) for k in real])
        for lab, x, y in (("Primary: N − W (same capture)", "N", "W"), ("Secondary: N − SD 1.5 no gate", "N", "sd15:none")):
            pt = m(x) - m(y); bd = np.mean([D[k][0].boot(D[k][1][x]) - D[k][0].boot(D[k][1][y]) for k in real], 0)
            lo, hi = np.nanpercentile(bd, 2.5), np.nanpercentile(bd, 97.5)
            L.append(f"\n**{lab}, mean over the three real sets = {pt:+.3f} [{lo:+.3f}, {hi:+.3f}] → {'PASSED' if lo > 0 else 'FAILED'}** (lower bound must be > 0)\n")
        gap = m("sd15:none") - m("A")
        L.append(f"Ungated gap to SD 1.5 closed (vs A): (N − A) / (SD 1.5 no gate − A) = {m('N') - m('A'):+.3f} / {gap:+.3f}"
                 f" = {(m('N') - m('A')) / gap if gap > 0 else float('nan'):.2f}\n")
    txt = "\n".join(L) + "\n"; print(txt); S.OUT.mkdir(parents=True, exist_ok=True); (S.OUT / f"result{a.tag}.md").write_text(txt)


S.load, S.compute, S.arms_for, S.eval_arms, S.name = load, compute, arms_for, eval_arms, name

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    for c in ("dev", "score", "select", "eval", "report"):
        p = sp.add_parser(c); p.add_argument("--stage", type=int, default=1)
        p.add_argument("--src", choices=["voc", "context", "coco", "gvoc", "gcoco"], default="voc")
        p.add_argument("--shard", type=int, default=0); p.add_argument("--num-shards", type=int, default=1)
        p.add_argument("--limit", type=int, default=0); p.add_argument("--workers", type=int, default=16)
        p.add_argument("--boot", type=int, default=2000); p.add_argument("--tag", default="")
        p.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    {"dev": S.dev, "score": S.score, "select": select, "eval": S.eval_, "report": report}[a.cmd](a)
