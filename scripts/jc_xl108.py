#!/usr/bin/env python3
"""Run 108 (runs/108_sdxl_lab/PLAN.md; env trdp): SDXL base-map and gate lab, then one evaluation.

The run 108 diagnosis (runs/108_sdxl_lab/diag.md) found that SDXL's seed ranks pixels worse than SD 1.5's (per-item oracle
threshold), that SDXL loses small objects and stuff, that the walk helps it less, and that its gate fails on large items.
Base C = run 107's ungated choice `t200|T5|goca|we|all|tau0.8|a0.8`; G = run 107's gate (T5, k 8, gamma 1, on the seed).

Phase A (dev94, ungated, one factor at a time from C):
  px        768 / 1280 (C 1024)                     tok   e (end token) / wpad (word, end, pads) / wmid (word mid-prompt)
  enc       L / G: keys from one text encoder only   ns    4 noise draws averaged (graph from draw 0)
  graph     t100 / t50 pass for the graph; fx64 (cosine graph on up_blocks.1 attn1 outputs, tau 0.05 / 0.1);
            fx32 (DiffCut-style: last down_blocks.2 attn1 output at 32 x 32, added to the 64 x 64 graph)
  head      fitT5 / fitL60: class-agnostic logistic head weights fitted on fresh labelled train photos (fit108)
  A* = C with the best helpful level of each factor (>= +0.005 on dev, column guard 0.010).
Phase B (dev94, on A*): gate source {T5 (run 107 fits), T5t100, U1 (64 x 64 up_blocks.1), D1 (64 x 64 down_blocks.1),
  T5U1} x position {seed g1, post-walk g0.5, post g1, both g1}; oracle gate (descriptive bound); per-block gate AUC.
Evaluation once: run 107 (C, C+G) and run 108 (A*, chosen gate) in one capture per item; vs SD 1.5 run 94.

items  (CPU)  fit108 items + masks                          hcap (GPU) per-head maps on fit108   hfit (CPU) head weights
dev    (GPU) --stage A|B ; score / select (CPU) --stage A|B prof (GPU) new gate blocks           gfit (CPU) --mods
eval   (GPU) --src ; scored with jc_d166.py score            report (CPU)
"""
from __future__ import annotations

import argparse, json, math, os, random, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import jc_sd92 as S92                                                     # noqa: E402
import jc_sd93 as S93                                                     # noqa: E402
import jc_xl107 as X7                                                     # noqa: E402

CACHE = Path("/home/shafa/sg_comp")
W = Path(os.environ.get("XL108_WORK", str(CACHE / "jc_xl108")))
OUT = ROOT / os.environ.get("XL108_OUT", "runs/108_sdxl_lab")
W107 = CACHE / "jc_xl107"; DEVD = X7.DEVD; W94 = X7.W94
NIT, RESEED, SPLIT = 60, 0.55, 768
THRS = S92.THRS; I55 = THRS.index(0.55)
MARGIN, GUARD = 0.005, 0.010
SEED = 108
blk = X7.blk; LOW, T5, PM, FAMS = X7.LOW, X7.T5, X7.PM, X7.FAMS
U1 = [blk(f"up_blocks.1.attentions.{i}", j) for i in range(3) for j in range(2)]
D1 = [blk(f"down_blocks.1.attentions.{i}", j) for i in range(2) for j in range(2)]
GM = [f"{m}@t200" for m in U1 + D1] + [f"{m}@t100" for m in T5]           # new gate profile blocks (label = module@t)
G_ALL = X7.G_ALL
FX32 = "down_blocks.2.attentions.1.transformer_blocks.9.attn1"
HFIT = {"fitT5": T5, "fitL60": LOW}
GSRC = {"T5": list(T5), "T5t100": [f"{m}@t100" for m in T5], "U1": [f"{m}@t200" for m in U1],
        "D1": [f"{m}@t200" for m in D1], "T5U1": list(T5) + [f"{m}@t200" for m in U1]}
C = dict(px=1024, tok="we", enc="both", ns=1, head="goca", fam="T5", graph="all", gt=200, tau=0.8, alpha=0.8,
         gsrc="none", gpos="seed", gain=8.0, gamma=1.0)
FACTORS = {"px": [("px", 768), ("px", 1280)], "tok": [("tok", "e"), ("tok", "wpad"), ("tok", "wmid")],
           "enc": [("enc", "L"), ("enc", "G")], "ns": [("ns", 4)],
           "graph": [("gt", 100), ("gt", 50), (("graph", "tau"), ("fx64", 0.05)), (("graph", "tau"), ("fx64", 0.1)),
                     (("graph", "tau"), ("fx32", 0.1))],
           "head": [("head", "fitT5"), ("head", "fitL60")]}
FIT_NPH = {"voc": 80, "context": 80, "coco": 100}


def name(x):
    f = lambda v: f"{float(v):g}"
    n = (f"px{x['px']}|{x['tok']}|{x['enc']}|ns{x['ns']}|{x['head']}|{x['fam']}|{x['graph']}|gt{x['gt']}|"
         f"tau{f(x['tau'])}|a{f(x['alpha'])}")
    return n if x["gsrc"] == "none" else n + f"|{x['gsrc']}|{x['gpos']}|k{f(x['gain'])}|g{f(x['gamma'])}"


def jload(p):
    return json.loads(Path(p).read_text())


def choice(k):
    return jload(W / f"choice{k}.json")


def mm(x):
    lo, hi = x.min(-1, keepdim=True).values, x.max(-1, keepdim=True).values
    return (x - lo) / (hi - lo).clamp_min(1e-12)


def rs(v, R):
    """[N] square map -> [R*R] (bilinear)"""
    import torch.nn.functional as F
    s = math.isqrt(v.numel())
    if s == R:
        return v.float().reshape(-1)
    return F.interpolate(v.float().reshape(1, 1, s, s), size=(R, R), mode="bilinear", align_corners=False).reshape(-1)


def check_c():
    c3 = jload(W107 / "choice3.json")["arm"]
    assert (c3["t"], c3["fam"], c3["head"], c3["tok"], c3["graph"], float(c3["tau"]), float(c3["alpha"])) == \
        (200, C["fam"], C["head"], C["tok"], C["graph"], C["tau"], C["alpha"]), c3
    assert (c3["src"], float(c3["gain"]), float(c3["gamma"])) == ("T5", 8.0, 1.0), c3


# ---------------------------------------------------------------- recording processor
class St:
    def __init__(self):
        self.ca, self.qm, self.sa, self.fx = set(), set(), set(), set(); self.need = set(); self.goca = False
        self.tsets = {}; self.clear()

    def clear(self):
        self.pt, self.wt, self.q, self.sak, self.fo = {}, {}, {}, {}, {}


class Proc:
    def __init__(self, name, st):
        self.name, self.st = name, st

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None, **kw):
        import torch
        import torch.nn.functional as F
        st, nm = self.st, self.name
        if attn.spatial_norm is not None or attn.group_norm is not None or hidden_states.ndim != 3 or attention_mask is not None:
            raise ValueError(f"unexpected attention configuration at {nm}")
        b, n, _ = hidden_states.shape; cross = encoder_hidden_states is not None
        ctx = encoder_hidden_states if cross else hidden_states
        if cross and attn.norm_cross:
            ctx = attn.norm_encoder_hidden_states(ctx)
        q, k, v = attn.to_q(hidden_states), attn.to_k(ctx), attn.to_v(ctx)
        hd = attn.heads; d = q.shape[-1] // hd
        sp = lambda x: x.view(b, -1, hd, d).transpose(1, 2)
        q, k, v = sp(q), sp(k), sp(v)
        if not cross and nm in st.sa:
            st.sak[nm] = (q[0].detach().half().clone(), k[0].detach().half().clone())
        if cross and nm in st.qm:
            st.q[nm] = q[0].detach().float()
        if cross and nm in st.ca:
            with torch.no_grad():
                for e in sorted({e for e, _ in st.need} | ({"both"} if st.goca else set())):
                    if e == "both":
                        kk = k[0]
                    else:
                        assert attn.to_k.bias is None
                        sl = slice(0, SPLIT) if e == "L" else slice(SPLIT, None)
                        kk = sp(F.linear(ctx[..., sl], attn.to_k.weight[:, sl]))[0]
                    P = (q[0].float() @ kk.float().transpose(-1, -2) * attn.scale).softmax(-1)          # [h, n, 77]
                    for e2, ts in st.need:
                        if e2 == e:
                            st.pt[(nm, e, ts)] = P[..., st.tsets[ts]].mean(-1)
                    if e == "both" and st.goca:                                                     # GoCA head weights (run 78)
                        o = P @ v[0].float(); Wo = attn.to_out[0].weight.float().view(-1, hd, d)
                        c = torch.einsum("hnd,chd->hnc", o, Wo); wt = (c * c.sum(0, keepdim=True)).sum(-1); del c
                        st.wt[nm] = torch.nan_to_num(wt / wt.sum(0, keepdim=True))
                    del P
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False)
        out = out.transpose(1, 2).reshape(b, -1, hd * d).to(q.dtype)
        out = attn.to_out[1](attn.to_out[0](out))
        if not cross and nm in st.fx:
            st.fo[nm] = out[0].detach().float()
        return out / attn.rescale_output_factor


def load():
    import jc_lab76 as L76
    pipe, _rec, _g = L76.load("sdxl"); st = St()
    names = {n.removesuffix(".processor") for n in pipe.unet.attn_processors}
    miss = (set(LOW) | set(PM) | set(U1) | set(D1) | set(G_ALL) | {FX32}) - names
    assert not miss, sorted(miss)
    pipe.unet.set_attn_processor({n: Proc(n.removesuffix(".processor"), st) for n in pipe.unet.attn_processors})
    return pipe, st


PROMPT = {"base": "A photograph of a {}", "mid": "A photograph of a {} in the scene."}


def one_pass(pipe, st, img_u8, word, t, px, ns_i=0, prompt="base"):
    """run 107's pass with px, noise draw (seed NOISE_SEED + ns_i) and prompt as parameters."""
    import torch
    import torch.nn.functional as F
    import jc_realvoc as R
    import jc_d175 as D
    from src.segmentation.attention_aggregation import find_token_subsequence
    tok = pipe.tokenizer; pr = PROMPT[prompt].format(word)
    ids = tok(pr, padding="max_length", max_length=77, truncation=True)["input_ids"]
    tg = list(find_token_subsequence(ids, tok(word, add_special_tokens=False)["input_ids"])); eos = ids.index(tok.eos_token_id)
    assert tg and eos > max(tg)
    st.clear(); st.tsets = {"w": tg, "e": [eos], "pad": list(range(eos + 1, 77)) or [eos], "mid": list(range(tg[0], eos + 1))}
    with torch.no_grad():
        x = torch.from_numpy(np.ascontiguousarray(img_u8)).permute(2, 0, 1)[None].float().to(R.DEV) / 127.5 - 1
        x = F.interpolate(x, size=(px, px), mode="bicubic", align_corners=False).clamp(-1, 1)
        z0 = pipe.vae.encode(x.to(pipe.vae.dtype)).latent_dist.mean * pipe.vae.config.scaling_factor
        eps = torch.randn(z0.shape, generator=torch.Generator(device="cpu").manual_seed(R.NOISE_SEED + ns_i)).to(R.DEV, z0.dtype)
        ac = pipe.scheduler.alphas_cumprod.to(R.DEV); zt = ac[t].sqrt() * z0 + (1 - ac[t]).sqrt() * eps
        pe, pooled = D._xl_embed(pipe, pr); tid = torch.tensor([[px, px, 0, 0, px, px]], device=R.DEV, dtype=pe.dtype)
        pipe.unet(zt.to(pe.dtype), torch.tensor(t, device=R.DEV), encoder_hidden_states=pe,
                  added_cond_kwargs={"text_embeds": pooled, "time_ids": tid}, return_dict=False)


# ---------------------------------------------------------------- seeds, graphs, gates
def tokmap(st, m, enc, tok):
    g = lambda ts: st.pt[(m, enc, ts)]
    return {"we": lambda: 0.5 * (g("w") + g("e")), "e": lambda: g("e"), "wpad": lambda: (g("w") + g("e") + g("pad")) / 3,
            "wmid": lambda: g("mid")}[tok]()


def zheads(X):
    return (X - X.mean(1, keepdim=True)) / X.std(1, keepdim=True).clamp_min(1e-8)


def seed_native(st, x, HF):
    """-> [N] native-resolution seed (not min-maxed)"""
    import torch
    if x["head"] == "goca":
        ms = FAMS[x["fam"]]
        return sum((tokmap(st, m, x["enc"], x["tok"]) * st.wt[m]).sum(0) for m in ms) / len(ms)
    w, b = HF[x["head"]]
    Fz = torch.cat([zheads(tokmap(st, m, x["enc"], x["tok"])) for m in HFIT[x["head"]]], 0)
    return torch.sigmoid(w @ Fz + b)


def pass_key(x, role):
    prompt = "mid" if x["tok"] == "wmid" else "base"
    if role == "graph":
        return (x["px"], x["gt"], 0, prompt)
    if role == "gate":
        return (1024, 200, 0, "base")
    raise ValueError(role)


def seed_keys(x):
    prompt = "mid" if x["tok"] == "wmid" else "base"
    return [(x["px"], 200, i, prompt) for i in range(x["ns"])]


def gate_labels(x):
    if x["gsrc"] in ("none", "oracle"):
        return []
    return GSRC[x["gsrc"]]


def lab_t(lab):
    return (lab.split("@t")[0], int(lab.split("@t")[1])) if "@t" in lab else (lab, 200)


def cb_of(Q, FO, FN, key, labels, gain):
    """mean head-MK4 gate over the labels at 64 x 64 [4096], or None (Q[t][module] = query [h, N, d])"""
    import torch.nn.functional as F
    g = []
    for lab in labels:
        m, t = lab_t(lab); fits = FN if "@t" in lab else FO
        mo, neg = fits["mo"].get((key, lab)), fits["neg"].get((key, lab))
        if mo is None or neg is None:
            continue
        q = Q[t][m]; U = F.normalize(q.permute(1, 0, 2).reshape(q.shape[1], -1), dim=-1)
        g.append(rs(S93.g_multi(S93.heads_split(U, q.shape[0]), mo, neg[4], gain), 64))
    return (sum(g) / len(g)).clamp(0, 1) if g else None


def walk_op(op, S, al):
    import torch
    x = S.float().T.contiguous(); r = torch.zeros_like(x)
    for n in range(1, NIT + 1):
        x = op(x); r += (al ** n) * x
    return r.T


def r2_op(op, S, al):
    import torch
    r = mm(walk_op(op, S, al))
    for _ in range(2):
        r = mm(walk_op(op, torch.maximum(S, (r >= RESEED).float()), al))
    return r


def make_graph(st, graph, tau):
    """-> function (S [B, N], alpha) -> R2 [B, N]"""
    import torch
    import torch.nn.functional as F
    if graph == "all":
        G = S92.graph([st.sak[m] for m in G_ALL], tau)
        return lambda S, al: S92.r2(G, S, al)
    if graph == "fx64":
        G = 0
        for m in G_ALL:
            f = F.normalize(st.fo[m], dim=-1); G = G + torch.softmax(f @ f.T / tau, -1)
        G = G / len(G_ALL)
        return lambda S, al: r2_op(lambda x: G @ x, S, al)
    if graph == "fx32":
        G64 = S92.graph([st.sak[m] for m in G_ALL], C["tau"]).mean(0)
        f = F.normalize(st.fo[FX32], dim=-1); G32 = torch.softmax(f @ f.T / tau, -1); R = math.isqrt(G64.shape[0]); r = R // 2

        def op(x):
            B = x.shape[1]
            dn = F.avg_pool2d(x.T.reshape(B, 1, R, R), 2).reshape(B, r * r).T
            u = F.interpolate((G32 @ dn).T.reshape(B, 1, r, r), scale_factor=2, mode="nearest").reshape(B, R * R).T
            return 0.5 * (G64 @ x + u)
        return lambda S, al: r2_op(op, S, al)
    raise ValueError(graph)


def compute(pipe, st, img, key, word, arms, HF=None, FO=None, FN=None, truth64=None, auc_labels=()):
    """-> ({name: (seed [R*R], R2 [R*R])}, {label: AUC})  (R = px / 16)"""
    import torch
    passes = defaultdict(lambda: {"seed": set(), "graph": set(), "gate": False})
    for x in arms:
        for pk in seed_keys(x):
            passes[pk]["seed"].add((x["tok"], x["enc"], x["head"], x["fam"]))
        passes[pass_key(x, "graph")]["graph"].add((x["graph"], float(x["tau"])))
        if gate_labels(x):
            for lab in gate_labels(x):
                passes[(1024, lab_t(lab)[1], 0, "base")]["gate"] = True
    if auc_labels:
        for lab in auc_labels:
            passes[(1024, lab_t(lab)[1], 0, "base")]["gate"] = True
    seeds, graphs, Q = defaultdict(list), {}, defaultdict(dict)
    with torch.no_grad():
        for pk in sorted(passes):
            px, t, ns_i, prompt = pk; req = passes[pk]
            need = set()
            for tok, enc, head, fam in req["seed"]:
                tss = {"we": ("w", "e"), "e": ("e",), "wpad": ("w", "e", "pad"), "wmid": ("mid",)}[tok]
                need |= {(enc, ts) for ts in tss}
            st.need = need; st.goca = any(h == "goca" for _, _, h, _ in req["seed"])
            st.ca = set(LOW) if need else set()
            st.qm = {lab_t(l)[0] for l in (list(PM) + [g.split("@t")[0] for g in GM])} if req["gate"] else set()
            st.sa = set(G_ALL) if req["graph"] else set()
            st.fx = (set(G_ALL) | {FX32}) if any(g in ("fx64", "fx32") for g, _ in req["graph"]) else set()
            one_pass(pipe, st, img, word, t, px, ns_i, prompt)
            for sk in req["seed"]:
                tok, enc, head, fam = sk
                seeds[(px, prompt) + sk].append(seed_native(st, dict(tok=tok, enc=enc, head=head, fam=fam), HF))
            for gk in req["graph"]:
                graphs[(pk, gk)] = make_graph(st, *gk)
            if req["gate"]:
                for m in st.q:
                    Q[t][m] = st.q[m]
            st.clear()
        out = {}; cbs = {}
        for x in arms:
            R = x["px"] // 16; prompt = "mid" if x["tok"] == "wmid" else "base"
            L = seeds[(x["px"], prompt, x["tok"], x["enc"], x["head"], x["fam"])][: x["ns"]]
            assert len(L) == x["ns"]
            s = mm(sum(rs(v, R) for v in L) / len(L))
            cb = None
            if x["gsrc"] == "oracle":
                cb = 0.1 + 0.9 * truth64
            elif x["gsrc"] != "none":
                kk = (x["gsrc"], float(x["gain"]))
                if kk not in cbs:
                    cbs[kk] = cb_of(Q, FO, FN, key, gate_labels(x), x["gain"])
                cb = cbs[kk]
            if cb is not None:
                cbr = rs(cb, R).clamp(0, 1) ** float(x["gamma"])
                if x["gpos"] in ("seed", "both"):
                    s = mm(s * cbr)
            r = graphs[(pass_key(x, "graph"), (x["graph"], float(x["tau"])))](s[None], float(x["alpha"]))[0]
            if cb is not None and x["gpos"] in ("post", "both"):
                r = mm(r * cbr)
            out[name(x)] = (s, r)
        auc = {}
        if auc_labels and truth64 is not None:
            pos = truth64 >= 0.5
            if 0 < int(pos.sum()) < pos.numel():
                for lab in auc_labels:
                    c = cb_of(Q, FO, FN, key, [lab], 8.0)
                    if c is not None:
                        rk = torch.argsort(torch.argsort(c)).double() + 1; npos = int(pos.sum()); nneg = pos.numel() - npos
                        auc[lab] = float((rk[pos].sum() - npos * (npos + 1) / 2) / (npos * nneg))
        del graphs, Q
    torch.cuda.empty_cache()
    return out, auc


# ---------------------------------------------------------------- arms
def arms_for(stage):
    """-> [(arm, eligible, factor)]"""
    if stage == "A":
        A = [(dict(C), False, None)]
        for fac, lv in FACTORS.items():
            for k, v in lv:
                x = dict(C)
                if isinstance(k, tuple):
                    x.update(dict(zip(k, v)))
                else:
                    x[k] = v
                A.append((x, True, fac))
        return A
    base = choice("A")["arm"]; g = []
    for s in GSRC:
        for pos, gam in (("seed", 1.0), ("post", 0.5), ("post", 1.0), ("both", 1.0)):
            g.append((dict(base, gsrc=s, gpos=pos, gamma=gam), True, "gate"))
    g += [(dict(base, gsrc="oracle", gpos=p, gamma=1.0), False, "oracle") for p in ("seed", "post")]
    A = [(dict(base), False, None), (dict(C), False, None), (dict(C, gsrc="T5", gpos="seed", gamma=1.0), False, "r107")] + g
    U = {}
    for x, e, f in A:
        U.setdefault(name(x), (x, e, f))
    return list(U.values())


_HF = _FO = _FN = None


def hfits():
    global _HF
    if _HF is None:
        import torch
        z = torch.load(W / "hfit.pt", weights_only=False)
        _HF = {k: (v["w"].cuda().float(), float(v["b"])) for k, v in z.items()}
    return _HF


def fits_old():
    global _FO
    if _FO is None:
        X7.W = W107; X7._FITS = None; _FO = X7.fits()
    return _FO


def fits_new():
    global _FN
    if _FN is None:
        import torch
        import jc_mneg as M
        d = {"mo": {}, "neg": {}}; fl = sorted(p for p in (W / "g" / "fit").glob("m*.pt") if ".tmp" not in p.name)
        assert len(fl) == len(GM), f"{len(fl)} of {len(GM)} new gate fit files"
        for p in fl:
            z = torch.load(p, weights_only=False); d["mo"].update(z["mo"]); d["neg"].update(z["neg"])
        _FN = M.to_dev(d)
    return _FN


def truth_at(mk, R=64):
    import torch
    import torch.nn.functional as F
    m = np.load(mk); t = torch.from_numpy(m["truth"].astype(np.float32))[None, None]
    return F.interpolate(t, size=(R, R), mode="area").reshape(-1).cuda()


# ---------------------------------------------------------------- fit108 items, head maps, head fit
def items(a):
    import jc_lab54 as L
    import jc_ov42 as O
    D30, H30 = S93.split30()
    nph = {"voc": 3, "context": 2, "coco": 3} if a.smoke else FIT_NPH
    ex = L.excluded(); md = W / "fit108" / "masks"; md.mkdir(parents=True, exist_ok=True); X = []; taken = set()
    for p in ("dev", "conf", "conf2", "conf3", "conf4"):
        taken |= {x["img"].split(":", 1)[1] for x in jload(L.W / p / "items.json")}
    for f in (CACHE / "jc_lab76/dev76/items.json", CACHE / "jc_lab78/dev78/items.json", CACHE / "jc_sd92/dev92/items.json",
              CACHE / "jc_sd93/dev93/items.json", DEVD / "items.json"):
        taken |= {x["img"].split(":", 1)[1] for x in jload(f)}
    prof = {int(x["img"]) for x in jload(S92.W90 / "jobs.json")}
    vt = sorted(l.strip() for l in open(L.VOC_TRAIN) if l.strip()); random.Random(SEED).shuffle(vt)
    ctx_val = {l.strip() for l in open(L.CTX_VAL) if l.strip()}
    ct = sorted(p.stem for p in L.CTX_SEG.glob("*.png") if p.stem not in ctx_val); random.Random(SEED + 1).shuffle(ct)
    for col, pool in (("voc", vt), ("context", ct)):
        n = k = 0
        while n < nph[col] and k < len(pool):
            pid = pool[k]; k += 1
            if pid in ex["pascal"] or pid in taken:
                continue
            Lx = [x for x in L.pascal_items(col, pid, md) if x["name"] not in H30]
            if Lx:
                X += Lx; n += 1; taken.add(pid)
    d = jload(O.COCO / "annotations/instances_train2017.json")
    cat = {c["id"]: O.C2V.get(c["name"], c["name"]) for c in d["categories"]}; imgs = {i["id"]: i for i in d["images"]}
    by = defaultdict(list)
    for an in d["annotations"]:
        by[an["image_id"]].append((cat[an["category_id"]], an))
    pool = sorted(by); random.Random(SEED + 2).shuffle(pool); n = k = 0
    while n < nph["coco"]:
        i = pool[k]; k += 1
        if i in ex["coco"] or i in prof or str(i) in taken:
            continue
        Lx = [x for x in L.coco_items(i, imgs[i], by[i], md, O.C40, O.C2V, O.CLS80) if x["name"] not in H30]
        if Lx:
            X += Lx; n += 1; taken.add(str(i))
    assert not any(x["name"] in H30 for x in X)
    (W / "fit108" / "items.json").write_text(json.dumps(X, indent=0))
    for col in FIT_NPH:
        Lc = [x for x in X if x["col"] == col]
        print(f"fit108 {col}: {len({x['img'] for x in Lc})} photos, {len(Lc)} items, {len({x['name'] for x in Lc})} classes", flush=True)


def hcap(a):
    """per-head word maps (tok we, both encoders, t 200, 1024 px) of all 60 low blocks + truth at 32 x 32, on fit108"""
    import torch
    from PIL import Image
    import jc_ours44 as O44
    import jc_realvoc as R
    pipe, st = load(); Wm = R.word_map(); X = jload(W / "fit108" / "items.json")[a.shard::a.num_shards][: a.limit or None]
    out = W / "hcap"; out.mkdir(parents=True, exist_ok=True)
    for x in X:
        o = out / f"{x['id']}.npz"
        if o.exists():
            continue
        t0 = time.perf_counter(); key, word = O44.keyword(x["col"], x["name"], Wm)
        img = np.asarray(Image.open(ROOT / x["path"]).convert("RGB"))
        st.need = {("both", "w"), ("both", "e")}; st.goca = False; st.ca = set(LOW); st.qm = set(); st.sa = set(); st.fx = set()
        with torch.no_grad():
            one_pass(pipe, st, img, word, 200, 1024)
            Xh = torch.stack([tokmap(st, m, "both", "we") for m in LOW]).cpu().numpy().astype(np.float16)     # [60, 20, 1024]
        mk = W / "fit108" / "masks" / f"{x['id']}.npz"; m = np.load(mk)
        import torch.nn.functional as F
        tr = F.interpolate(torch.from_numpy(m["truth"].astype(np.float32))[None, None], size=(32, 32), mode="area").reshape(-1)
        ig = F.interpolate(torch.from_numpy(m["ignore"].astype(np.float32))[None, None], size=(32, 32), mode="area").reshape(-1)
        st.clear(); tmp = o.with_name(o.stem + ".tmp.npz"); np.savez(tmp, X=Xh, truth=tr.numpy(), ignore=ig.numpy()); os.replace(tmp, o)
        print(f"[xl108:hcap] {x['id']} {x['name']} ({word}) {time.perf_counter() - t0:.1f}s", flush=True)


def hfit(a):
    """class-agnostic logistic head weights (per-item z-scored head maps -> object pixel), L2, LBFGS"""
    import torch
    fs = sorted(f for f in (W / "hcap").glob("*.npz") if ".tmp" not in f.name); rng = np.random.default_rng(SEED)
    idx = {"fitT5": [LOW.index(m) for m in T5], "fitL60": list(range(len(LOW)))}
    rows = {k: [] for k in idx}; ys = []
    for f in fs:
        z = np.load(f); Xh = torch.from_numpy(z["X"].astype(np.float32)); y = z["truth"] >= 0.5; ok = z["ignore"] < 0.5
        sel = np.flatnonzero(ok)
        if not len(sel) or not y[sel].any():
            continue
        pos = sel[y[sel]]; neg = sel[~y[sel]]
        pk = rng.choice(pos, min(len(pos), 150), replace=False); nk = rng.choice(neg, min(len(neg), 150), replace=False) if len(neg) else neg
        take = np.concatenate([pk, nk]); ys.append(torch.from_numpy(y[take].astype(np.float32)))
        for k, ii in idx.items():
            Z = zheads(Xh[ii].reshape(-1, Xh.shape[-1]))          # [heads, 1024]
            rows[k].append(Z[:, take].T)
    y = torch.cat(ys); res = {}
    print(f"[xl108:hfit] {len(fs)} items, {len(y)} pixels, positive share {float(y.mean()):.3f}", flush=True)
    for k in idx:
        Xm = torch.cat(rows[k]); n, p = Xm.shape; w = torch.zeros(p, requires_grad=True); b = torch.zeros(1, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], max_iter=300, line_search_fn="strong_wolfe"); lam = 1e-3
        pw = (1 - y).sum() / y.sum()

        def clo():
            opt.zero_grad(); l = torch.nn.functional.binary_cross_entropy_with_logits(Xm @ w + b, y, pos_weight=pw) + lam * (w * w).sum()
            l.backward(); return l
        opt.step(clo)
        with torch.no_grad():
            s = Xm @ w + b; rk = torch.argsort(torch.argsort(s)).double() + 1; npos = float(y.sum())
            auc = float((rk[y > 0].sum() - npos * (npos + 1) / 2) / (npos * (n - npos)))
            s0 = Xm.mean(1); rk = torch.argsort(torch.argsort(s0)).double() + 1
            auc0 = float((rk[y > 0].sum() - npos * (npos + 1) / 2) / (npos * (n - npos)))
        res[k] = {"w": w.detach(), "b": float(b.detach()), "train_auc": auc, "mean_auc": auc0}
        print(f"[xl108:hfit] {k}: {p} heads, train AUC {auc:.4f} (head mean {auc0:.4f}), "
              f"positive weights {int((w > 0).sum())}", flush=True)
    torch.save(res, W / "hfit.pt")


# ---------------------------------------------------------------- dev
def dev(a):
    from PIL import Image
    import jc_ours44 as O44
    import jc_realvoc as R
    check_c(); A = arms_for(a.stage); arms = [x for x, _, _ in A]; pipe, st = load(); Wm = R.word_map()
    HF = hfits() if any(x["head"] != "goca" for x in arms) else None
    gated = any(x["gsrc"] not in ("none", "oracle") for x in arms)
    FO = fits_old() if gated else None; FN = fits_new() if gated else None
    aucl = list(PM) + list(GM) if a.stage == "B" else []
    out = W / f"s{a.stage}" / "maps"; out.mkdir(parents=True, exist_ok=True); ad = W / f"s{a.stage}" / "auc"; ad.mkdir(parents=True, exist_ok=True)
    X = jload(DEVD / "items.json")[a.shard::a.num_shards][: a.limit or None]
    print(f"[xl108:dev{a.stage}] {len(arms)} arms", flush=True)
    for x in X:
        o = out / f"{x['id']}.npz"
        if o.exists():
            continue
        t0 = time.perf_counter(); key, word = O44.keyword({"coco60d": "coco"}.get(x["col"], x["col"]), x["name"], Wm)
        img = np.asarray(Image.open(ROOT / x["path"]).convert("RGB")); tr = truth_at(DEVD / "masks" / f"{x['id']}.npz")
        res, auc = compute(pipe, st, img, key, word, arms, HF, FO, FN, tr, aucl)
        d = {k: v[1].reshape(math.isqrt(v[1].numel()), -1).float().cpu().numpy().astype(np.float16) for k, v in res.items()}
        assert all(np.isfinite(v).all() for v in d.values()) and len(d) == len(arms)
        tmp = o.with_name(o.stem + ".tmp.npz"); np.savez(tmp, **d); os.replace(tmp, o)
        if auc:
            np.savez(ad / f"{x['id']}.npz", labels=np.array(list(auc)), auc=np.array(list(auc.values())))
        print(f"[xl108:dev{a.stage}] {x['id']} {x['name']} ({word}) {time.perf_counter() - t0:.1f}s", flush=True)


def score(a):
    from multiprocessing import get_context
    X = {x["id"]: x for x in jload(DEVD / "items.json")}; sd = W / f"s{a.stage}"
    od = sd / "scores"; od.mkdir(parents=True, exist_ok=True)
    jobs = [(str(f), str(ROOT / X[f.stem]["path"]), str(DEVD / "masks" / f.name), str(od / f.name))
            for f in sorted((sd / "maps").glob("*.npz")) if ".tmp" not in f.name]
    with get_context("fork").Pool(a.workers) as p:
        for i, _ in enumerate(p.imap_unordered(S92._score_one, jobs, chunksize=4)):
            if i % 500 == 0:
                print(f"scored {i + 1} / {len(jobs)}", flush=True)
    print(f"scored {len(jobs)} map files (stage {a.stage})", flush=True)


def load_stage(stage):
    X = jload(DEVD / "items.json"); per = {}
    for f in sorted((W / f"s{stage}" / "scores").glob("*.npz")):
        if ".tmp" not in f.name:
            z = np.load(f); per[f.stem] = {str(k): c for k, c in zip(z["keys"], z["c"])}
    it = [x for x in X if x["id"] in per]
    keys = sorted(set.intersection(*[set(per[x["id"]]) for x in it]))
    return it, {k: np.stack([per[x["id"]][k] for x in it]) for k in keys}, len(X)


def select(a):
    it, Cn, nall = load_stage(a.stage); E = X7.Cols(it, a.boot); A = arms_for(a.stage); arm_of = {name(x): x for x, _, _ in A}
    fac_of = {name(x): f for x, _, f in A}
    sc = {k: E.score(v[:, I55]) for k, v in Cn.items()}; cl = {k: E.cols(v[:, I55]) for k, v in Cn.items()}
    ref = name(C) if a.stage == "A" else name(choice("A")["arm"])
    ok = lambda k: all(cl[k][c] >= cl[ref][c] - GUARD for c in cl[ref])
    L = [f"# Run 108 stage {a.stage} (SDXL lab)\n",
         f"dev94, {len(it)} of {nall} items; guided filter; class-macro mIoU at 0.55, mean of the columns "
         f"({', '.join(f'{c} {len(E.ix[c])}' for c in E.S)}).\n"]
    if a.stage == "A":
        best = dict(C); picked = {}
        for fac in FACTORS:
            cand = [k for k in sc if fac_of.get(k) == fac and ok(k) and sc[k] >= sc[ref] + MARGIN]
            if cand:
                k = max(cand, key=lambda k: sc[k]); picked[fac] = k; x = arm_of[k]
                for f_ in ("px", "tok", "enc", "ns", "head", "graph", "gt", "tau"):
                    if x[f_] != C[f_]:
                        best[f_] = x[f_]
        win = name(best)
        res = {"arm": best, "name": win, "picked": picked, "ref": ref, "ref_score": sc[ref], "items": len(it)}
        L.append(f"Rule: per factor, the best level ≥ {MARGIN} above C with no column more than {GUARD} below C; A* = C with every "
                 f"such level. C `{ref}` {sc[ref]:.4f}. Picked: " + (", ".join(f"{f} → `{k}` ({sc[k] - sc[ref]:+.4f})" for f, k in picked.items()) or "none")
                 + f". **A* = `{win}`** (scored in stage B).\n")
    else:
        elig = [k for k in sc if fac_of.get(k) == "gate"]; okk = [k for k in elig if ok(k)]
        win = max(okk or elig, key=lambda k: sc[k]); res = {"arm": arm_of[win], "name": win, "score": sc[win], "ref": ref,
                                                             "ref_score": sc[ref], "guard_passed": bool(okk), "items": len(it)}
        ts = {th: E.score(Cn[win][:, i]) for i, th in enumerate(THRS)}; bt = max(ts, key=lambda th: (ts[th], th == 0.55))
        thr = bt if ts[bt] >= ts[0.55] + MARGIN else 0.55; res["thr"] = thr
        d = E.boot(Cn[win][:, I55]) - E.boot(Cn[ref][:, I55])
        L += [f"Rule: best gated arm with no column more than {GUARD} below A* ungated (else best gated). Reference A* `{ref}` {sc[ref]:.4f}; "
              f"chosen **`{win}`** {sc[win]:.4f} ({sc[win] - sc[ref]:+.4f} [{np.percentile(d, 2.5):+.4f}, {np.percentile(d, 97.5):+.4f}]).\n",
              "Threshold on the chosen arm: " + ", ".join(f"{th:g} {v:.4f}" for th, v in ts.items()) + f" → **{thr:g}**\n"]
    L += ["| Arm | factor | Score | − ref. | " + " | ".join(E.S) + " | guard |", "|---|---|---:|---:|" + "---:|" * len(E.S) + "---|"]
    for k in sorted(sc, key=lambda k: -sc[k]):
        d = E.boot(Cn[k][:, I55]) - E.boot(Cn[ref][:, I55])
        L.append(f"| `{k}`{' (ref.)' if k == ref else ''} | {fac_of.get(k) or '—'} | {sc[k]:.4f} | {sc[k] - sc[ref]:+.4f} "
                 f"[{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}] | " + " | ".join(f"{cl[k][c]:.4f}" for c in E.S)
                 + f" | {'ok' if ok(k) else 'fails'} |")
    if a.stage == "B":                  # per-block gate AUC (descriptive)
        A_ = defaultdict(list)
        for f in sorted((W / "sB" / "auc").glob("*.npz")):
            z = np.load(f)
            for lab, v in zip(z["labels"], z["auc"]):
                A_[str(lab)].append(float(v))
        L += ["\n## Gate AUC per block (object vs rest at 64 x 64, gain 8; mean over dev items with a profile)\n",
              "| Block | t | items | AUC |", "|---|---:|---:|---:|"]
        for lab in sorted(A_, key=lambda l: -np.mean(A_[l])):
            m, t = lab_t(lab); L.append(f"| {m} | {t} | {len(A_[lab])} | {np.mean(A_[lab]):.4f} |")
    txt = "\n".join(L) + "\n"; print(txt)
    (W / f"choice{a.stage}.json").write_text(json.dumps(res, indent=1)); OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"stage{a.stage}.md").write_text(txt)


# ---------------------------------------------------------------- new gate profiles and fits
def prof(a):
    import torch
    import torch.nn.functional as F
    from PIL import Image
    import jc_ov42 as O, jc_ours44 as O44
    import jc_realvoc as R
    import jc_d175 as D
    from src.segmentation.attention_aggregation import find_token_subsequence
    pipe, st = load(); Wm = R.word_map(); tok = pipe.tokenizer
    mods = {lab_t(l)[0]: pipe.unet.get_submodule(lab_t(l)[0]) for l in GM}; KC = {}
    out = W / "g" / "prof"; out.mkdir(parents=True, exist_ok=True)
    byt = defaultdict(list)
    for i, l in enumerate(GM):
        byt[lab_t(l)[1]].append((i, lab_t(l)[0]))

    def keys(v):
        if v not in KC:
            ids = tok(v, padding="max_length", max_length=77, truncation=True)["input_ids"]
            tg = list(find_token_subsequence(ids, tok(v, add_special_tokens=False)["input_ids"])); assert tg, v
            pe, _ = D._xl_embed(pipe, v)
            KC[v] = ({m: mod.to_k(pe).view(1, -1, mod.heads, mod.to_k.out_features // mod.heads).transpose(1, 2)[0].float()
                      for m, mod in mods.items()}, tg)
        return KC[v]
    X7.W = W / "g"
    with torch.no_grad():
        for x in X7.prof_jobs(a):
            o = out / f"{x['img']}.npz"
            if o.exists():
                continue
            t0 = time.perf_counter(); w = x["own"]; pw = w if w in O44.SYN44 else O.pword(w, Wm)
            img = np.asarray(Image.open(O.COCO / x["path"]).convert("RGB")); d = {"labels": np.array(GM)}
            for t, ml in sorted(byt.items()):
                st.need = set(); st.ca = set(); st.sa = set(); st.fx = set(); st.qm = {m for _, m in ml}
                one_pass(pipe, st, img, pw, t, 1024)
                for kind, vs, frac in (("p", [v for v in (x["pos42"], x["pos44"]) if v], X7.TOP_P), ("n", x["neg42"] + x["neg44"], X7.TOP_N)):
                    for v in vs:
                        K, tg = keys(v)
                        for mi, m in ml:
                            q = st.q[m]; N = q.shape[1]; k = max(1, round(frac * N))
                            U = F.normalize(q.permute(1, 0, 2).reshape(N, -1), dim=-1)
                            a_ = (q @ K[m].transpose(-1, -2) * mods[m].scale).softmax(-1)[..., tg].mean(-1).mean(0)
                            d[f"{kind}.{v}.{mi:02d}"] = U[a_.topk(k).indices].cpu().numpy().astype(np.float16)
                st.clear()
            tmp = o.with_name(o.stem + ".tmp.npz"); np.savez(tmp, **d); os.replace(tmp, o)
            print(f"[xl108:prof] {x['img']} own {w} {time.perf_counter() - t0:.1f}s", flush=True)


def gfit(a):
    X7.W = W / "g"; X7.PM = list(GM); X7.fit(a)


# ---------------------------------------------------------------- evaluation and report
def eval_arms():
    ca = choice("A")["arm"]; cb = choice("B")["arm"]
    return {"r107-n": dict(C), "r107-g": dict(C, gsrc="T5", gpos="seed", gamma=1.0), "new-n": dict(ca), "new-g": dict(cb)}


def eval_(a):
    import jc_realvoc as R
    check_c(); arms = eval_arms(); U = list({name(v): v for v in arms.values()}.values())
    pipe, st = load(); Wm = R.word_map()
    HF = hfits() if any(x["head"] != "goca" for x in U) else None; FO = fits_old(); FN = fits_new()
    dom = "real" if a.src in ("voc", "context", "coco") else "gen"; s = a.src if dom == "real" else a.src[1:]
    out = W / "eval" / f"cap_{dom}_{s}"; out.mkdir(parents=True, exist_ok=True); ref = W107 / "eval" / f"cap_{dom}_{s}"; nchk = 0
    print(f"[xl108:eval:{a.src}] " + "; ".join(f"{k} {name(v)}" for k, v in arms.items()), flush=True)
    for x in S92.eval_items(a):
        o = out / f"{x['id']}.npz"
        if o.exists():
            continue
        t0 = time.perf_counter(); img, key, word, cls = S92.eval_image(a.src, x, Wm)
        res, _ = compute(pipe, st, img, key, word, U, HF, FO, FN)
        nm = list(arms)
        arr = [rs(res[name(arms[n])][0], 64) for n in nm] + [rs(res[name(arms[n])][1], 64) for n in nm]
        arr = np.stack([v.float().cpu().numpy() for v in arr]).reshape(-1, 64, 64); assert np.isfinite(arr).all()
        extra = {"cls": cls}
        if dom == "real":
            extra["area"] = float(x["area"])
        else:
            z = np.load(x["gen"]); extra.update(truth=z["truth"], image=z["image"], half=z["half"], wi=z["wi"])
        if nchk < 5 and (ref / f"{x['id']}.npz").exists():           # run 107 arms vs run 107's capture (other GPU: ~1e-2)
            zr = np.load(ref / f"{x['id']}.npz"); rn = [str(v) for v in zr["names"]]
            mine = {f"{n}|R2": arr[len(nm) + i] for i, n in enumerate(nm)}
            print("  check vs run 107 capture: " + ", ".join(
                f"{p} {float(np.abs(mine[p] - zr['maps'][rn.index(q)].astype(np.float32)).max()):.1e}"
                for p, q in (("r107-n|R2", "new-n|R2"), ("r107-g|R2", "new-g|R2")) if q in rn), flush=True)
            nchk += 1
        tmp = o.with_name(o.stem + ".tmp.npz")
        np.savez(tmp, maps=arr.astype(np.float16), names=np.array([f"{n}|seed" for n in nm] + [f"{n}|R2" for n in nm]), **extra)
        os.replace(tmp, o)
        print(f"[xl108:eval:{a.src}] {x['id']} {cls} {time.perf_counter() - t0:.1f}s", flush=True)


def report(a):
    import jc_score44 as S44
    from jc_ladder70 import Set
    from jc_real44 import VOC20
    D30, H30 = S93.split30(); THRG = [round(float(v), 3) for v in S44.THR]
    sets = [("real", "voc", "PASCAL VOC"), ("real", "context", "PASCAL Context"), ("real", "coco", "COCO-Object"),
            ("gen", "voc", "VOC-Sim"), ("gen", "coco", "COCO-Cap")]
    thr_new = choice("B").get("thr", 0.55); thr15 = jload(W94 / "sd15" / "choice2.json").get("thr", 0.55)
    thr107 = jload(W107 / "choice3.json").get("thr", 0.55); src = {"xl": W / "eval", "sd15": W94 / "sd15" / "eval"}

    def ld(k, dom, s):
        d = src[k] / f"scores_{dom}_{s}"
        fs = sorted(f for f in d.glob("*.npz") if ".tmp" not in f.name) if d.exists() else []
        return {f.stem: np.load(f) for f in fs} if fs else None
    D = {}
    for dom, s, nm in sets:
        Zs = {k: ld(k, dom, s) for k in src}
        if any(z is None for z in Zs.values()):
            continue
        ids = sorted(set(Zs["xl"]) & set(Zs["sd15"]))
        z0 = Zs["xl"]; cls = np.array([str(z0[i]["cls"]) for i in ids]); grp = np.array([str(z0[i]["img"]) for i in ids])
        val = {}
        for n in ("r107-n", "r107-g", "new-n", "new-g"):
            th = thr_new if n.startswith("new") else thr107
            val[f"xl:{n}"] = np.stack([Zs["xl"][i][f"{n}|R2|g"][THRG.index(th)] for i in ids])
        for n in ("new-n", "new-g"):
            val[f"sd15:{n}"] = np.stack([Zs["sd15"][i][f"{n}|R2|g"][THRG.index(thr15)] for i in ids])
        subs = [(nm, np.ones(len(ids), bool))]
        if nm in ("COCO-Object", "PASCAL Context"):
            pre = "COCO" if nm == "COCO-Object" else "Context"
            subs += [(f"{pre}, 20 VOC classes", np.isin(cls, VOC20)), (f"{pre}, 30 dev classes", np.isin(cls, D30)),
                     (f"{pre}, 30 held-out classes", np.isin(cls, H30))]
        for lab, sel in subs:
            if sel.sum():
                D[lab] = (Set(cls[sel], grp[sel], a.boot, seed=SEED), {k: v[sel] for k, v in val.items()}, int(sel.sum()))
    rows = [("SD 1.5, run 94 settings, no gate", "sd15:new-n"), ("SD 1.5, run 94 settings, NEGATE", "sd15:new-g"),
            ("SDXL, run 107 settings, no gate", "xl:r107-n"), ("SDXL, run 107 settings, NEGATE", "xl:r107-g"),
            ("SDXL, run 108 settings, no gate", "xl:new-n"), ("SDXL, run 108 settings, NEGATE", "xl:new-g")]
    L = ["# Run 108: SDXL lab choice vs run 107 and SD 1.5 NEGATE (`PLAN.md`)\n",
         f"Class-macro mIoU, guided filter; thresholds run 107 {thr107:g}, run 108 {thr_new:g}, SD 1.5 {thr15:g}. Run 107 and 108 arms "
         f"share one SDXL capture per item; SD 1.5 is a separate capture of the same items; photo / image bootstrap ({a.boot}).",
         f"- run 108 no gate `{choice('A')['name']}`; NEGATE `{choice('B')['name']}`", "",
         "| | " + " | ".join(f"{k} ({v[2]})" for k, v in D.items()) + " |", "|---|" + "---:|" * len(D)]
    for lab, k in rows:
        L.append(f"| {lab} | " + " | ".join(f"{S.miou(V[k]):.3f}" for S, V, _ in D.values()) + " |")
    L += ["\n## Differences [95%]\n", "| | " + " | ".join(D) + " |", "|---|" + "---|" * len(D)]
    comps = (("SDXL run 108 − SD 1.5 (NEGATE)", "xl:new-g", "sd15:new-g"), ("SDXL run 108 − SD 1.5 (no gate)", "xl:new-n", "sd15:new-n"),
             ("SDXL run 108 − run 107 (NEGATE)", "xl:new-g", "xl:r107-g"), ("SDXL run 108 − run 107 (no gate)", "xl:new-n", "xl:r107-n"),
             ("SDXL gate gain, run 108", "xl:new-g", "xl:new-n"), ("SD 1.5 gate gain", "sd15:new-g", "sd15:new-n"))
    for lab, x, y in comps:
        c = []
        for S, V, _ in D.values():
            d = S.boot(V[x]) - S.boot(V[y]); c.append(f"{S.miou(V[x]) - S.miou(V[y]):+.3f} [{np.nanpercentile(d, 2.5):+.3f}, {np.nanpercentile(d, 97.5):+.3f}]")
        L.append(f"| {lab} | " + " | ".join(c) + " |")
    real = [k for k in ("PASCAL VOC", "PASCAL Context", "COCO-Object") if k in D]

    def mean3(x, y):
        pt = np.mean([D[k][0].miou(D[k][1][x]) - D[k][0].miou(D[k][1][y]) for k in real])
        bd = np.mean([D[k][0].boot(D[k][1][x]) - D[k][0].boot(D[k][1][y]) for k in real], 0)
        return pt, np.nanpercentile(bd, 2.5), np.nanpercentile(bd, 97.5)
    if len(real) == 3:
        for lab, x, y, bar, kind in (("Primary: SDXL NEGATE (run 108) − SD 1.5 NEGATE", "xl:new-g", "sd15:new-g", -0.010, "non-inferiority"),
                                     ("Secondary 1: SDXL NEGATE run 108 − run 107", "xl:new-g", "xl:r107-g", 0.0, "improvement"),
                                     ("Secondary 2: SDXL no gate (run 108) − SD 1.5 no gate", "xl:new-n", "sd15:new-n", -0.010, "non-inferiority"),
                                     ("Secondary 3: SDXL gate gain (run 108)", "xl:new-g", "xl:new-n", 0.0, "gain")):
            pt, lo, hi = mean3(x, y)
            L.append(f"\n**{lab}, mean over the three real sets = {pt:+.3f} [{lo:+.3f}, {hi:+.3f}] → {'PASSED' if lo > bar else 'FAILED'}** "
                     f"({kind}: lower bound must be > {bar:+.3f})")
    txt = "\n".join(L) + "\n"; print(txt); OUT.mkdir(parents=True, exist_ok=True); (OUT / f"result{a.tag}.md").write_text(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    for c in ("items", "hcap", "hfit", "dev", "score", "select", "prof", "gfit", "eval", "report"):
        p = sp.add_parser(c); p.add_argument("--stage", choices=["A", "B"], default="A"); p.add_argument("--mods", default="")
        p.add_argument("--src", choices=["voc", "context", "coco", "gvoc", "gcoco"], default="voc")
        p.add_argument("--shard", type=int, default=0); p.add_argument("--num-shards", type=int, default=1)
        p.add_argument("--limit", type=int, default=0); p.add_argument("--workers", type=int, default=16)
        p.add_argument("--boot", type=int, default=2000); p.add_argument("--tag", default="")
        p.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    {"items": items, "hcap": hcap, "hfit": hfit, "dev": dev, "score": score, "select": select, "prof": prof, "gfit": gfit,
     "eval": eval_, "report": report}[a.cmd](a)
