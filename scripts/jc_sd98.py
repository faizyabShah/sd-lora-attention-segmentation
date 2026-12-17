#!/usr/bin/env python3
"""Run 98 (runs/98_sd35_readout/PLAN.md): SD 3.5 Medium seed read-outs in the attention-output space (ConceptAttention-style),
no gate.

Built on run 95 / 96 (scripts/jc_sd35.py, scripts/jc_sd96.py). Changes:
  concept stream  content-token embeddings of each concept word are appended after the prompt's 154 text tokens; an attention
                  mask makes image and prompt tokens ignore them (the image stream is unchanged), concept tokens attend to image
                  and concept tokens.
  read-outs       typ "<space>.<set>": space ao (attention outputs, pre-projection, dot), ap (after the output projections,
                  dot), hs (block outputs, cosine); set k0 (query word, raw), k1 (+ "background", softmax), k2 (+ 12 generic
                  background words, softmax). Per block: score -> softmax over concepts (k1 / k2) -> query channel -> min-max;
                  mean over the block group.
  reference A     run 96's best attention-map seed r512|s0.25|tn-clip|b9 in the same capture.
Stage 1 only (walk g12-23, tau 0.6, alpha 0.9), then eval of A / W / ALT (/ K1) ungated, threshold 0.55.
"""
from __future__ import annotations

import argparse, json, math, os, sys, time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("SD35_WORK", "/home/shafa/sg_comp/jc_sd98")
os.environ.setdefault("SD35_OUT", "runs/98_sd35_readout")
os.environ.setdefault("SD35_RUN", "98")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import jc_sd96 as S96                                                     # noqa: E402  (patches jc_sd35: tn / jn types, single blocks)
S = S96.S

import numpy as np                                                        # noqa: E402

T_PROMPT = 2 * S.MAXLEN
GENERIC = ("background", "sky", "wall", "floor", "ground", "grass", "tree", "water", "road", "building", "ceiling", "field")
CSETS = {"k0": (), "k1": ("background",), "k2": GENERIC}
SPACES = ("ao", "ap", "hs")
HS_TAU = 0.1
NEWB = {"b9": range(9, 10), "b7-11": range(7, 12), "b12-22": range(12, 23), "b0-22": range(0, 23)}
S.SEEDB.update(NEWB)
SIG98 = (0.25, 0.4)
REF_A = dict(S.DEF, res=512, sigma=0.25, typ="tn", tok="clip", sb="b9")
S.STAGE_TXT[1] = "seed read-out (attention-output space, concept stream; no gate; r512; walk g12-23, tau 0.6, alpha 0.9)"


def is_new(typ):
    return "." in typ


def concepts_for(word):
    """query word first, then every generic word that differs from it."""
    return [word] + [c for c in GENERIC if c != word]


# ---------------------------------------------------------------- model with the concept stream
class Rec98(S.Rec):
    def __init__(self):
        super().__init__(); self.nc = 0; self.h = {}

    def clear(self):
        self.d = {}; self.h = {}


def make_proc(i, rec):
    import torch
    import torch.nn.functional as F

    class Proc:
        def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, *args, **kwargs):
            assert encoder_hidden_states is not None
            B, N, L = hidden_states.shape[0], hidden_states.shape[1], encoder_hidden_states.shape[1]
            q = attn.to_q(hidden_states); k = attn.to_k(hidden_states); v = attn.to_v(hidden_states)
            hd = k.shape[-1] // attn.heads
            sh = lambda x: x.view(B, -1, attn.heads, hd).transpose(1, 2)
            q, k, v = sh(q), sh(k), sh(v)
            if attn.norm_q is not None:
                q = attn.norm_q(q)
            if attn.norm_k is not None:
                k = attn.norm_k(k)
            cq, ck, cv = sh(attn.add_q_proj(encoder_hidden_states)), sh(attn.add_k_proj(encoder_hidden_states)), sh(attn.add_v_proj(encoder_hidden_states))
            if attn.norm_added_q is not None:
                cq = attn.norm_added_q(cq)
            if attn.norm_added_k is not None:
                ck = attn.norm_added_k(ck)
            Q, K, V = torch.cat([q, cq], 2), torch.cat([k, ck], 2), torch.cat([v, cv], 2)
            nc = L - T_PROMPT; assert nc == rec.nc, (nc, rec.nc)
            mask = None
            if nc > 0:                                           # image / prompt queries ignore concept keys; concepts attend to image + concepts
                Lt = N + L; mask = torch.ones(Lt, Lt, dtype=torch.bool, device=Q.device)
                mask[: N + T_PROMPT, N + T_PROMPT:] = False
                mask[N + T_PROMPT:, N: N + T_PROMPT] = False
                mask = mask[None, None]
            o = F.scaled_dot_product_attention(Q, K, V, attn_mask=mask, dropout_p=0.0, is_causal=False)
            o = o.transpose(1, 2).reshape(B, -1, attn.heads * hd).to(Q.dtype)
            oi, ot = o[:, :N], o[:, N:]
            oi2 = attn.to_out[1](attn.to_out[0](oi))
            ot2 = attn.to_add_out(ot) if not attn.context_pre_only else ot
            if rec.mode == "full":
                rec.d[i] = dict(q=q[0].detach().clone(), k=k[0].detach().clone(), kt=ck[0, :, :T_PROMPT].detach().clone(),
                                oi=oi[0].detach().clone(), ot=ot[0, :T_PROMPT].detach().clone(),
                                oc=ot[0, T_PROMPT:].detach().clone(), pi=oi2[0].detach().clone(),
                                pc=None if attn.context_pre_only else ot2[0, T_PROMPT:].detach().clone())
            return oi2, ot2
    return Proc()


def load():
    import torch
    from diffusers import StableDiffusion3Pipeline
    torch.set_grad_enabled(False)
    pipe = StableDiffusion3Pipeline.from_pretrained(S.model_path(), text_encoder=None, text_encoder_2=None, text_encoder_3=None,
                                                    torch_dtype=torch.float16)
    pipe.transformer.to("cuda"); pipe.vae.to("cuda", torch.float32); pipe._enc_dev = None
    pipe.set_progress_bar_config(disable=True)
    rec = Rec98(); T = pipe.transformer
    assert len(T.transformer_blocks) == S.NB
    for i, blk in enumerate(T.transformer_blocks):
        blk.attn.set_processor(make_proc(i, rec))

        def hook(mod, inp, out, i=i):
            if rec.mode == "full" and rec.nc > 0:
                enc, hid = out
                rec.h[i] = (hid[0].detach().clone(), None if enc is None else enc[0, T_PROMPT:].detach().clone())
        blk.register_forward_hook(hook)
    pipe._emb = {}
    return pipe, rec


def forward(pipe, rec, z0, sigma, word, concepts, noise_seed=0):
    """one pass with the word's prompt and the concept stream -> (word idx, {concept: {clip: rows, t5: rows}})"""
    import torch
    eps = torch.randn(z0.shape, generator=torch.Generator(device="cpu").manual_seed(noise_seed)).cuda()
    zt = ((1 - sigma) * z0 + sigma * eps).half()
    pe, pooled, idx = S.embed(pipe, word)
    rows, cr, r = [], {}, 0
    for c in concepts:
        cpe, _, cidx = S.embed(pipe, c); cr[c] = {}
        for part in ("clip", "t5"):
            J = cidx[part]; rows.append(cpe[0, J]); cr[c][part] = list(range(r, r + len(J))); r += len(J)
    rec.nc = r
    ehs = torch.cat([pe, torch.cat(rows)[None]], 1) if rows else pe
    with torch.no_grad():
        pipe.transformer(hidden_states=zt, timestep=torch.full((1,), sigma * 1000.0, device="cuda"),
                         encoder_hidden_states=ehs, pooled_projections=pooled, return_dict=False)
    return idx, cr


def concept_map(rec, b, space, cset, tok, cr, concepts):
    """-> [N] query-word map for one block."""
    import torch
    import torch.nn.functional as F
    names = concepts[:1] + [c for c in concepts[1:] if c in CSETS[cset]]
    parts = ("clip", "t5") if tok == "both" else (tok,)
    if space == "hs":
        img, cc = rec.h[b]
    elif space == "ap":
        img, cc = rec.d[b]["pi"], rec.d[b]["pc"]
    else:
        img, cc = rec.d[b]["oi"], rec.d[b]["oc"]
    img = img.float()
    vecs = torch.stack([cc[[r for p in parts for r in cr[c][p]]].float().mean(0) for c in names])    # [C, D]
    if space == "hs":
        s = F.normalize(img, dim=-1) @ F.normalize(vecs, dim=-1).T
        if cset != "k0":
            s = s / HS_TAU
    else:
        s = img @ vecs.T
    if cset == "k0":
        return s[:, 0]
    return torch.softmax(s, -1)[:, 0]


def compute(pipe, rec, img, key, word, arms, fits=None, noise_seed=0):
    """-> {name: (seed [4096], R2 [4096])}; arms: new read-outs and / or attention-map types (no gate)."""
    import torch
    assert all(x["src"] == "none" for x in arms)
    out = {}; concepts = concepts_for(word)
    for res in sorted({x["res"] for x in arms}):
        z0 = S.latent(pipe, img, res); side = res // 16; Ar = [x for x in arms if x["res"] == res]
        for sg in sorted({x["sigma"] for x in Ar}):
            As = [x for x in Ar if x["sigma"] == sg]
            rec.mode = "full"; rec.clear(); idx, cr = forward(pipe, rec, z0, sg, word, concepts, noise_seed)
            bm = {}
            for x in As:
                for b in S.SEEDB[x["sb"]]:
                    kk = (x["typ"], x["tok"], b)
                    if kk in bm:
                        continue
                    if is_new(x["typ"]):
                        sp, cs = x["typ"].split(".")
                        bm[kk] = S.mm(concept_map(rec, b, sp, cs, x["tok"], cr, concepts))
                    else:
                        d = rec.d[b]
                        bm[kk] = S.mm(S.word_maps(x["typ"], {0: idx[x["tok"]]}, d["q"], d["k"], d["kt"], d["oi"], d["ot"])[0])
            Sd = torch.stack([S.mm(torch.stack([bm[(x["typ"], x["tok"], b)] for b in S.SEEDB[x["sb"]]]).mean(0)) for x in As])
            for gb in sorted({x["gb"] for x in As}):
                for tau in sorted({float(x["tau"]) for x in As if x["gb"] == gb}):
                    G = S.graph(rec, S.GRAPHB[gb], tau)
                    for al in sorted({float(x["alpha"]) for x in As if x["gb"] == gb and float(x["tau"]) == tau}):
                        ii = [j for j, x in enumerate(As) if x["gb"] == gb and float(x["tau"]) == tau and float(x["alpha"]) == al]
                        R = S.S92.r2(G, Sd[ii], al)
                        Sx, Rx = S.up64(Sd[ii], side), S.up64(R, side)
                        for j, i in enumerate(ii):
                            out[S.name(As[i])] = (Sx[j], Rx[j])
                    del G
            rec.clear()
    torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------- arms
def arms_for(stage):
    assert stage == 1, "run 98 has stage 1 only"
    A = [(dict(S.DEF, res=512, sigma=s, typ=f"{sp}.{cs}", tok=k, sb=b), True)
         for s in SIG98 for sp in SPACES for cs in CSETS for k in S.TOKS for b in NEWB]
    A += [(REF_A, False)]
    A += [(dict(S.DEF, res=512, sigma=0.25, typ="ap.k2", tok="both", sb=f"b{i}"), False) for i in range(23)]
    U = {}
    for x, e in A:
        U[S.name(x)] = (x, U[S.name(x)][1] or e) if S.name(x) in U else (x, e)
    return list(U.values())


def picks():
    """W (best eligible), ALT (best of the other family), K1 (best k1 arm, only if W uses k2), from the stage 1 scores."""
    c = S.choice(1); sc = c["scores"]; arm_of = {S.name(x): x for x, e in arms_for(1) if e}
    fam = lambda k: "k0" if arm_of[k]["typ"].endswith("k0") else "soft"
    W = c["name"]; P = {"A": REF_A, "W": arm_of[W]}
    alt = [k for k in arm_of if fam(k) != fam(W)]; P["ALT"] = arm_of[max(alt, key=lambda k: sc[k])]
    if arm_of[W]["typ"].endswith("k2"):
        k1 = [k for k in arm_of if arm_of[k]["typ"].endswith("k1")]; P["K1"] = arm_of[max(k1, key=lambda k: sc[k])]
    return P


def eval_arms():
    return picks()


def select(a):
    """stage 1 rule of run 95 (W = best eligible arm), all scores, dev W - A (paired bootstrap), marginals, per-block profile."""
    X = json.loads((S.W94 / "dev94" / "items.json").read_text()); sd = S.W / "s1"; per = {}
    for f in sorted((sd / "scores").glob("*.npz")):
        if ".tmp" not in f.name:
            z = np.load(f); per[f.stem] = {str(k): c for k, c in zip(z["keys"], z["c"])}
    it = [x for x in X if x["id"] in per]; keys = sorted(set.intersection(*[set(per[x["id"]]) for x in it]))
    C = {k: np.stack([per[x["id"]][k] for x in it]) for k in keys}; E = S.S94.Cols(it, a.boot)
    AE = arms_for(1); arm_of = {S.name(x): x for x, _ in AE}; el = {S.name(x) for x, e in AE if e}
    assert set(arm_of) == set(C), sorted(set(arm_of) ^ set(C))[:5]
    sc = {k: E.score(v[:, S.I55]) for k, v in C.items()}; cl = {k: E.cols(v[:, S.I55]) for k, v in C.items()}
    kw = max(el, key=lambda k: sc[k]); ka = S.name(REF_A)
    res = {"arm": arm_of[kw], "name": kw, "score": sc[kw], "incumbent": ka, "inc_score": sc[ka], "items": len(it), "scores": sc}
    (S.W / "choice1.json").write_text(json.dumps(res, indent=1))
    d = E.boot(C[kw][:, S.I55]) - E.boot(C[ka][:, S.I55])
    L = [f"# Run {S.RUN} stage 1 (SD 3.5 Medium): {S.STAGE_TXT[1]}\n",
         f"dev94, {len(it)} of {len(X)} items; guided filter; class-macro mIoU at 0.55, mean of the columns "
         f"({', '.join(f'{c} {len(E.ix[c])}' for c in E.S)}).\n",
         f"Reference A `{ka}` {sc[ka]:.4f}; chosen W `{kw}` {sc[kw]:.4f}.\n",
         f"Dev W − A: {sc[kw] - sc[ka]:+.4f} [{np.percentile(d, 2.5):+.4f}, {np.percentile(d, 97.5):+.4f}] (descriptive)\n",
         "| Arm | Score | − A | " + " | ".join(E.S) + " | eligible |", "|---|---:|---:|" + "---:|" * len(E.S) + "---|"]
    order = sorted(sc, key=lambda k: -sc[k])
    for k in order[:60] + [k for k in order[60:] if k == ka]:
        L.append(f"| `{k}` | {sc[k]:.4f} | {sc[k] - sc[ka]:+.4f} | " + " | ".join(f"{cl[k][c]:.4f}" for c in E.S) + f" | {'yes' if k in el else 'no'} |")
    get = {"space": lambda x: x["typ"].split(".")[0], "set": lambda x: x["typ"].split(".")[1], "tok": lambda x: x["tok"],
           "sb": lambda x: x["sb"], "sigma": lambda x: x["sigma"]}
    for fld, vals in (("space", SPACES), ("set", tuple(CSETS)), ("tok", S.TOKS), ("sb", tuple(NEWB)), ("sigma", SIG98)):
        L.append(f"\nBest eligible arm per {fld}: " + "; ".join(f"{v}: {max(sc[k] for k in el if get[fld](arm_of[k]) == v):.4f}" for v in vals))
    L.append("\nPer-block profile (`ap.k2-both`, σ 0.25; diagnostic): " +
             "; ".join(f"b{i} {sc[S.name(dict(S.DEF, res=512, sigma=0.25, typ='ap.k2', tok='both', sb=f'b{i}'))]:.4f}" for i in range(23)))
    p = picks(); L.append("\nEval picks: " + "; ".join(f"{n} `{S.name(x)}` {sc[S.name(x)]:.4f}" for n, x in p.items()))
    txt = "\n".join(L) + "\n"; print(txt); S.OUT.mkdir(parents=True, exist_ok=True); (S.OUT / "stage1.md").write_text(txt)


# ---------------------------------------------------------------- embeddings
def emb(a):
    S.emb(a)
    import torch
    from diffusers import StableDiffusion3Pipeline
    torch.set_grad_enabled(False)
    pipe = StableDiffusion3Pipeline.from_pretrained(S.model_path(), text_encoder=None, text_encoder_2=None, text_encoder_3=None,
                                                    torch_dtype=torch.float16)
    pipe._enc_dev = None; pipe._emb = {}
    for w in GENERIC:
        S.embed(pipe, w); pipe._emb.clear()
    print(f"[sd98:emb] {len(GENERIC)} concept words cached", flush=True)


# ---------------------------------------------------------------- checks (smoke)
def check(a):
    """the concept stream must not change the image stream: maps of A and the walk graph with and without concepts."""
    import torch
    from PIL import Image
    import jc_ours44 as O44
    import jc_realvoc as R
    pipe, rec = load(); Wm = R.word_map(); x = S.dev_items(argparse.Namespace(shard=0, num_shards=1, limit=2))[0]
    key, word = O44.keyword({"coco60d": "coco"}.get(x["col"], x["col"]), x["name"], Wm)
    img = np.asarray(Image.open(S.ROOT / x["path"]).convert("RGB")); z0 = S.latent(pipe, img, 512)
    rec.mode = "full"; rec.clear(); forward(pipe, rec, z0, 0.25, word, concepts_for(word)); d1 = {b: rec.d[b]["oi"].float() for b in range(S.NB)}
    rec.clear(); forward(pipe, rec, z0, 0.25, word, []); d0 = {b: rec.d[b]["oi"].float() for b in range(S.NB)}
    err = max(float((d1[b] - d0[b]).abs().max() / d0[b].abs().max()) for b in range(S.NB))
    print(f"[sd98:check] {x['id']} {word}: max relative image-output difference with / without concepts = {err:.2e}", flush=True)
    assert err < 2e-2, err
    rec.clear(); torch.cuda.empty_cache()


# ---------------------------------------------------------------- report
def report(a):
    import jc_eval43 as E
    import jc_score44 as S44
    from jc_ladder70 import Set
    from jc_real44 import WORK as W44
    _, H30 = S.S93.split30(); THRG = [round(float(v), 3) for v in S44.THR]; i55 = THRG.index(0.55); P = picks()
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
            for n in P:
                V[n].append(z[f"{n}|R2|g"][i55])
            for n in ("A", "W"):
                V[f"{n}:seed"].append(z[f"{n}|seed|raw"][i55])
            V["sd15:none"].append(z15["new-n|R2|g"][i55]); V["sd15:new"].append(z15["new-g|R2|g"][i55])
            V["nerve"].append(np.load(nb)["nerve|own"])
        if not cls:
            continue
        cls, grp = np.array(cls), np.array(grp); V = {k: np.stack(v) for k, v in V.items()}
        subs = [(nm, np.ones(len(cls), bool))] + ([("COCO, 30 held-out classes", np.isin(cls, H30))] if nm == "COCO-Object" else [])
        for lab, sel in subs:
            D[lab] = (Set(cls[sel], grp[sel], a.boot, seed=S.SEED), {k: v[sel] for k, v in V.items()}, int(sel.sum()))
    rows = [("SD 3.5, A: attention map (run 96 seed)", "A"), ("SD 3.5, W: best output-space read-out", "W"),
            ("SD 3.5, ALT: best of the other family", "ALT")] + ([("SD 3.5, K1: best k1 read-out", "K1")] if "K1" in P else []) + \
           [("SD 3.5, A seed only (no walk)", "A:seed"), ("SD 3.5, W seed only (no walk)", "W:seed"),
            ("SD 1.5, no gate (adopted)", "sd15:none"), ("SD 1.5, NEGATE (adopted, protocol 144)", "sd15:new"), ("NERVE (as released)", "nerve")]
    L = ["# Run 98: SD 3.5 Medium read-outs, no gate (`PLAN.md`)\n",
         "Picks: " + "; ".join(f"{n} `{S.name(x)}`" for n, x in P.items()) + ". All rows threshold 0.55, guided filter (seed-only rows "
         f"raw); SD 1.5 from run 94's capture; NERVE from runs 43 / 44. Same items in every row; class-macro mIoU; paired photo / "
         f"image bootstrap ({a.boot}).\n", "| | " + " | ".join(f"{k} ({v[2]})" for k, v in D.items()) + " |", "|---|" + "---:|" * len(D)]
    for lab, k in rows:
        L.append(f"| {lab} | " + " | ".join(f"{St.miou(V[k]):.3f}" for St, V, _ in D.values()) + " |")
    L += ["\n## Differences [95%]\n", "| | " + " | ".join(D) + " |", "|---|" + "---|" * len(D)]
    comps = [("W − A", "W", "A"), ("ALT − A", "ALT", "A"), ("W − ALT", "W", "ALT"), ("W − SD 1.5 no gate", "W", "sd15:none"),
             ("A − SD 1.5 no gate", "A", "sd15:none"), ("W − SD 1.5 NEGATE", "W", "sd15:new"), ("W seed − A seed", "W:seed", "A:seed")]
    if "K1" in P:
        comps.append(("K1 − A", "K1", "A"))
    for lab, x, y in comps:
        c = []
        for St, V, _ in D.values():
            d = St.boot(V[x]) - St.boot(V[y]); c.append(f"{St.miou(V[x]) - St.miou(V[y]):+.3f} [{np.nanpercentile(d, 2.5):+.3f}, {np.nanpercentile(d, 97.5):+.3f}]")
        L.append(f"| {lab} | " + " | ".join(c) + " |")
    real = [k for k in ("PASCAL VOC", "PASCAL Context", "COCO-Object") if k in D]
    if len(real) == 3:
        m = lambda x: np.mean([D[k][0].miou(D[k][1][x]) for k in real])
        for lab, x, y in (("Primary: W − A (same capture)", "W", "A"), ("Secondary: W − SD 1.5 no gate", "W", "sd15:none")):
            pt = m(x) - m(y); bd = np.mean([D[k][0].boot(D[k][1][x]) - D[k][0].boot(D[k][1][y]) for k in real], 0)
            lo, hi = np.nanpercentile(bd, 2.5), np.nanpercentile(bd, 97.5)
            L.append(f"\n**{lab}, mean over the three real sets = {pt:+.3f} [{lo:+.3f}, {hi:+.3f}] → {'PASSED' if lo > 0 else 'FAILED'}** (lower bound must be > 0)\n")
        gap = m("sd15:none") - m("A")
        L.append(f"Ungated gap closed: (W − A) / (SD 1.5 no gate − A) = {m('W') - m('A'):+.3f} / {gap:+.3f} = "
                 f"{(m('W') - m('A')) / gap if gap > 0 else float('nan'):.2f}\n")
    txt = "\n".join(L) + "\n"; print(txt); S.OUT.mkdir(parents=True, exist_ok=True); (S.OUT / f"result{a.tag}.md").write_text(txt)


S.load, S.compute, S.arms_for, S.eval_arms, S.report, S.select = load, compute, arms_for, eval_arms, report, select

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    for c in ("emb", "check", "dev", "score", "select", "eval", "report"):
        p = sp.add_parser(c); p.add_argument("--stage", type=int, default=1)
        p.add_argument("--src", choices=["voc", "context", "coco", "gvoc", "gcoco"], default="voc")
        p.add_argument("--shard", type=int, default=0); p.add_argument("--num-shards", type=int, default=1)
        p.add_argument("--limit", type=int, default=0); p.add_argument("--workers", type=int, default=16)
        p.add_argument("--boot", type=int, default=2000); p.add_argument("--tag", default="")
        p.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    {"emb": emb, "check": check, "dev": S.dev, "score": S.score, "select": select, "eval": S.eval_, "report": report}[a.cmd](a)
