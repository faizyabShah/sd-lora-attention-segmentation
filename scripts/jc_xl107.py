#!/usr/bin/env python3
"""Run 107 (runs/107_sdxl_match15/PLAN.md; env trdp): make SDXL NEGATE comparable to SD 1.5 NEGATE (run 94 settings),
with a good ungated base and a real gate gain. Searched on SDXL itself, on run 94's development photos (dev94), in run 94's
framework (class-macro mIoU at 0.55 with the guided filter, mean of the four dev columns, column guard 0.010).

Run 88 located SDXL's gap in the seed (-0.08 VOC / -0.10 COCO on the same graph); the word takes ~10x more attention mass
than on SD 1.5 (0.12 vs 0.012) everywhere, so the raw word map has less contrast. Stage 1 therefore searches the seed:
  t {50, 100, 200} x block family {L60 (run 79), D2, MID, U0, MU, DM, U0a0, T5}
  x head aggregation {mean (run 79), hmm (per-head min-max, then mean), goca (GoCA per-pixel head weights, run 78)}
  x token read-out {w (word, run 79), we (word and end token averaged), rt (word / all tokens but the start token)}
Stage 2: walk graph {first (run 76/79), all (six up_blocks.1 blocks), fl32 (first + 32 x 32 up_blocks.0 graph)} x tau x alpha.
Stage 3: gate = run 94's SD 1.5 recipe on SDXL (head-normalised MK4, p5q1F, K 4) refit from a new SDXL profile pass over
  run 90's 2,260 COCO profile photos at stage 1's t, applied to the min-maxed seed (run 79); source x gain x gamma; threshold.
Evaluation once: run 79 (old) and run 107 (new), ungated and gated, one capture per item; vs SD 1.5 run 94 (jc_sd94 eval).

items   (CPU)                          dev94 is reused as is (jc_sd94/dev94)
dev     (GPU) --stage 1|2|3 --shard --num-shards     R2 maps of every arm               -> <W>/s<k>/maps/
score   (CPU) --stage ; select (CPU) --stage                                             -> <W>/choice<k>.json, <OUT>/stage<k>.md
prof    (GPU) --shard --num-shards     profile queries at choice1's t (12 profile blocks) -> <W>/prof/<img>.npz
fit     (CPU) --mods i,j               head MK4 p5q1F K4 per profile block               -> <W>/fit/m<i>.pt
eval    (GPU) --src voc|context|coco|gvoc|gcoco --shard --num-shards                     -> <W>/eval/cap_<dom>_<set>/
        scored with jc_d166.py score (D166_WORK=<W>/eval D166_GUIDED=R2 D166_CRF=)
report  (CPU)                                                                            -> <OUT>/result.md
"""
from __future__ import annotations

import argparse, json, math, os, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import jc_sd92 as S92                                                     # noqa: E402
import jc_sd93 as S93                                                     # noqa: E402

CACHE = Path("/home/shafa/sg_comp")
W = Path(os.environ.get("XL107_WORK", str(CACHE / "jc_xl107")))
OUT = ROOT / os.environ.get("XL107_OUT", "runs/107_sdxl_match15")
W94 = CACHE / "jc_sd94"; DEVD = W94 / "dev94"
W77 = CACHE / "jc_lab77"; W79 = CACHE / "jc_lab79"
PX, NIT, RESEED = 1024, 60, 0.55
TS = (50, 100, 200)
THRS = S92.THRS; I55 = THRS.index(0.55)
MARGIN, GUARD = 0.005, 0.010
COLS = ("voc", "coco", "context", "coco60d")
SEED = 107

TR = {"D2": [f"down_blocks.2.attentions.{i}" for i in (0, 1)], "MID": ["mid_block.attentions.0"],
      "U0": [f"up_blocks.0.attentions.{i}" for i in (0, 1, 2)]}
blk = lambda tr, b: f"{tr}.transformer_blocks.{b}.attn2"
LOW = [blk(tr, b) for k in ("D2", "MID", "U0") for tr in TR[k] for b in range(10)]
T5 = json.loads((W77 / "sets.json").read_text())["T5"] if (W77 / "sets.json").exists() else []
FAMS = {"L60": LOW, "D2": [m for m in LOW if m.startswith("down_blocks.2.")], "MID": [m for m in LOW if m.startswith("mid_block.")],
        "U0": [m for m in LOW if m.startswith("up_blocks.0.")],
        "MU": [m for m in LOW if not m.startswith("down_blocks.2.")], "DM": [m for m in LOW if not m.startswith("up_blocks.0.")],
        "U0a0": [m for m in LOW if m.startswith("up_blocks.0.attentions.0.")], "T5": T5}
HEADS = ("mean", "hmm", "goca")
TOKS = ("w", "we", "rt")
# profile (gate) blocks: run 77's T5 + spread over mid / up_blocks.0 / down_blocks.2
PM = sorted(set(T5) | {blk("mid_block.attentions.0", 0), blk("mid_block.attentions.0", 9), blk("up_blocks.0.attentions.1", 5),
                       blk("up_blocks.0.attentions.2", 0), blk("up_blocks.0.attentions.2", 5),
                       blk("down_blocks.2.attentions.1", 0), blk("down_blocks.2.attentions.1", 9)})
SRCS = {"T5": T5, "MID": [m for m in PM if m.startswith("mid_block.")], "U0": [m for m in PM if m.startswith("up_blocks.0.")],
        "D2": [m for m in PM if m.startswith("down_blocks.2.")], "MU": [m for m in PM if not m.startswith("down_blocks.2.")], "ALL": PM}
GAINS, GAMMAS = (2.0, 4.0, 8.0), (0.5, 1.0, 2.0)
G_FIRST = [f"up_blocks.1.attentions.{i}.transformer_blocks.0.attn1" for i in range(3)]
G_ALL = [f"up_blocks.1.attentions.{i}.transformer_blocks.{j}.attn1" for i in range(3) for j in range(2)]
G_L32 = [f"up_blocks.0.attentions.{i}.transformer_blocks.0.attn1" for i in range(3)]
GRAPHS = ("first", "all", "fl32")
TAUS, ALPHAS = (0.6, 0.8, 1.0), (0.8, 0.9)
TOP_P, TOP_N = 0.05, 0.01
INC = dict(t=100, fam="L60", head="mean", tok="w", graph="first", tau=0.6, alpha=0.9, src="none", gain=4.0, gamma=1.0)  # run 79
STAGE_TXT = {1: "seed: noise step, blocks, head aggregation, token read-out", 2: "walk graph, temperature, alpha",
             3: "gate (run 94 recipe refit on SDXL): source, gain, gamma; threshold"}


def name(x):
    f = lambda v: f"{float(v):g}"
    n = f"t{x['t']}|{x['fam']}|{x['head']}|{x['tok']}|{x['graph']}|tau{f(x['tau'])}|a{f(x['alpha'])}"
    if x["src"] == "none":
        return n
    return n + (f"|{x['src']}" if x["src"] == "r79" else f"|{x['src']}|k{f(x['gain'])}|g{f(x['gamma'])}")


def choice(k):
    return json.loads((W / f"choice{k}.json").read_text())


def mm(x):
    return S92.mm(x)


def mmr(X):
    lo, hi = X.min(-1, keepdim=True).values, X.max(-1, keepdim=True).values
    return (X - lo) / (hi - lo).clamp_min(1e-12)


# ---------------------------------------------------------------- recording processor
class St:
    def __init__(self):
        self.tok = None; self.need_goca = True; self.qmods = set(PM); self.clear()

    def clear(self):
        self.pw, self.pe, self.p0, self.wt, self.q, self.sa = {}, {}, {}, {}, {}, {}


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
        if not cross and nm in st.sa_mods:
            st.sa[nm] = (q[0].detach().half().clone(), k[0].detach().half().clone())
        if cross and (nm in st.ca_mods or nm in st.qmods):
            with torch.no_grad():
                if nm in st.qmods:
                    st.q[nm] = q[0].detach().float()
                if nm in st.ca_mods:
                    P = (q[0].float() @ k[0].float().transpose(-1, -2) * attn.scale).softmax(-1)        # [h, n, 77]
                    tg, eos = st.tok
                    st.pw[nm] = P[..., tg].mean(-1); st.pe[nm] = P[..., eos]; st.p0[nm] = P[..., 0]
                    if st.need_goca:                                                                    # run 78 / GoCA head weights
                        o = P @ v[0].float(); Wo = attn.to_out[0].weight.float().view(-1, hd, d)
                        c = torch.einsum("hnd,chd->hnc", o, Wo); wt = (c * c.sum(0, keepdim=True)).sum(-1); del c
                        st.wt[nm] = torch.nan_to_num(wt / wt.sum(0, keepdim=True))
                    del P
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False)
        out = out.transpose(1, 2).reshape(b, -1, hd * d).to(q.dtype)
        out = attn.to_out[1](attn.to_out[0](out))
        return out / attn.rescale_output_factor


def load():
    import jc_lab76 as L76
    pipe, _rec, _g = L76.load("sdxl"); st = St()
    names = {n.removesuffix(".processor") for n in pipe.unet.attn_processors}
    miss = (set(LOW) | set(PM) | set(G_ALL) | set(G_L32)) - names
    assert not miss, sorted(miss)
    pipe.unet.set_attn_processor({n: Proc(n.removesuffix(".processor"), st) for n in pipe.unet.attn_processors})
    st.ca_mods = set(LOW); st.sa_mods = set(G_ALL) | set(G_L32)
    return pipe, st


def one_pass(pipe, st, img_u8, prompt, word, t):
    """run 76 / 79's SDXL pass (fixed noise seed 0, no guidance, 1024 px, micro-conditioning (px, px, 0, 0, px, px))."""
    import torch
    import torch.nn.functional as F
    import jc_realvoc as R
    import jc_d175 as D
    from src.segmentation.attention_aggregation import find_token_subsequence
    tok = pipe.tokenizer
    ids = tok(prompt, padding="max_length", max_length=77, truncation=True)["input_ids"]
    tgt = list(find_token_subsequence(ids, tok(word, add_special_tokens=False)["input_ids"])); eos = ids.index(tok.eos_token_id)
    assert tgt and eos > max(tgt)
    st.clear(); st.tok = (tgt, eos)
    with torch.no_grad():
        x = torch.from_numpy(np.ascontiguousarray(img_u8)).permute(2, 0, 1)[None].float().to(R.DEV) / 127.5 - 1
        x = F.interpolate(x, size=(PX, PX), mode="bicubic", align_corners=False).clamp(-1, 1)
        z0 = pipe.vae.encode(x.to(pipe.vae.dtype)).latent_dist.mean * pipe.vae.config.scaling_factor
        eps = torch.randn(z0.shape, generator=torch.Generator(device="cpu").manual_seed(R.NOISE_SEED)).to(R.DEV, z0.dtype)
        ac = pipe.scheduler.alphas_cumprod.to(R.DEV); zt = ac[t].sqrt() * z0 + (1 - ac[t]).sqrt() * eps
        pe, pooled = D._xl_embed(pipe, prompt); tid = torch.tensor([[PX, PX, 0, 0, PX, PX]], device=R.DEV, dtype=pe.dtype)
        pipe.unet(zt.to(pe.dtype), torch.tensor(t, device=R.DEV), encoder_hidden_states=pe,
                  added_cond_kwargs={"text_embeds": pooled, "time_ids": tid}, return_dict=False)
    return tgt, eos


# ---------------------------------------------------------------- seeds, gate, walk
def up64(v):
    import torch.nn.functional as F
    s = math.isqrt(v.numel())
    return F.interpolate(v.float().reshape(1, 1, s, s), size=(64, 64), mode="bilinear", align_corners=False)[0, 0]


def seed_maps(st, combos):
    """combos: {(fam, head, tok)} -> {combo: min-maxed seed [4096]} (mean over the family's blocks of the 64 x 64 map)."""
    cache = {}

    def per_module(m, head, tok):
        k = (m, head, tok)
        if k not in cache:
            X = {"w": st.pw[m], "we": 0.5 * (st.pw[m] + st.pe[m]), "rt": st.pw[m] / (1 - st.p0[m]).clamp_min(1e-6)}[tok]   # [h, N]
            v = {"mean": lambda: X.mean(0), "hmm": lambda: mmr(X).mean(0), "goca": lambda: (X * st.wt[m]).sum(0)}[head]()
            cache[k] = up64(v)
        return cache[k]
    out = {}
    for fam, head, tok in combos:
        ms = FAMS[fam]; out[(fam, head, tok)] = mm((sum(per_module(m, head, tok) for m in ms) / len(ms)).reshape(-1))
    return out


def gate_cb(st, fits, key, src, gain):
    """consensus gate at 64 x 64 [4096] (mean of the source blocks' head-MK4 gates, bilinear 32 -> 64), or None."""
    import torch.nn.functional as F
    g = []
    for m in SRCS[src]:
        mo, neg = fits["mo"].get((key, m)), fits["neg"].get((key, m))
        if mo is None or neg is None:
            continue
        U = F.normalize(st.q[m].permute(1, 0, 2).reshape(st.q[m].shape[1], -1), dim=-1)
        g.append(up64(S93.g_multi(S93.heads_split(U, st.q[m].shape[0]), mo, neg[4], gain)))
    return (sum(g) / len(g)).clamp(0, 1).reshape(-1) if g else None


def gate_r79(st, P79, key):
    """run 79's gate: run 77's raw MK4 fit ('20') on the T5 blocks, consensus at 64 (as jc_lab79)."""
    import torch.nn.functional as F
    import jc_realvoc37 as R37
    g = []
    for m in T5:
        U = F.normalize(st.q[m].permute(1, 0, 2).reshape(st.q[m].shape[1], -1), dim=-1); v = R37.g_mk4(P79, key, m, U)
        if v is not None:
            g.append(up64(v))
    return (sum(g) / len(g)).clamp(0, 1).reshape(-1) if g else None


def graph_op(st, graph, tau):
    import torch
    import torch.nn.functional as F
    if graph in ("first", "all"):
        G = S92.graph([st.sa[m] for m in (G_FIRST if graph == "first" else G_ALL)], tau)          # [heads, 4096, 4096]
        return lambda S, al: S92.r2(G, S, al)
    G64 = S92.graph([st.sa[m] for m in G_FIRST], tau).mean(0); G32 = S92.graph([st.sa[m] for m in G_L32], tau).mean(0)

    def op(x):                                      # x [4096, B]
        B = x.shape[1]
        d = F.avg_pool2d(x.T.reshape(B, 1, 64, 64), 2).reshape(B, 1024).T
        u = F.interpolate((G32 @ d).T.reshape(B, 1, 32, 32), scale_factor=2, mode="nearest").reshape(B, 4096).T
        return 0.5 * (G64 @ x + u)

    def walk(S, al):
        x = S.float().T.contiguous(); r = torch.zeros_like(x)
        for n in range(1, NIT + 1):
            x = op(x); r += (al ** n) * x
        return r.T

    def r2(S, al):
        r = mm(walk(S, al))
        for _ in range(2):
            r = mm(walk(torch.maximum(S, (r >= RESEED).float()), al))
        return r
    return r2


def compute(pipe, st, img, key, word, arms, fits=None, P79=None):
    """one pass per t -> {name: (seed [4096], R2 [4096])}"""
    import torch
    out = {}; prompt = f"A photograph of a {word}"
    with torch.no_grad():
        for t in sorted({x["t"] for x in arms}):
            At = [x for x in arms if x["t"] == t]
            st.need_goca = any(x["head"] == "goca" for x in At)
            one_pass(pipe, st, img, prompt, word, t)
            SD = seed_maps(st, {(x["fam"], x["head"], x["tok"]) for x in At}); S = []; cbs = {}
            for x in At:
                s = SD[(x["fam"], x["head"], x["tok"])]
                if x["src"] == "r79":
                    cb = gate_r79(st, P79, key); s = mm(s * cb) if cb is not None else s
                elif x["src"] != "none":
                    kk = (x["src"], float(x["gain"]))
                    if kk not in cbs:
                        cbs[kk] = gate_cb(st, fits, key, *kk)
                    cb = cbs[kk]; s = mm(s * cb ** float(x["gamma"])) if cb is not None else s
                S.append(s)
            S = torch.stack(S); groups = defaultdict(list)
            for i, x in enumerate(At):
                groups[(x["graph"], float(x["tau"]), float(x["alpha"]))].append(i)
            ops = {}
            for (gr, tau, al), idx in groups.items():
                if (gr, tau) not in ops:
                    ops[(gr, tau)] = graph_op(st, gr, tau)
                Rr = ops[(gr, tau)](S[idx], al)
                for j, i in enumerate(idx):
                    out[name(At[i])] = (S[i], Rr[j])
            del ops
            st.clear()
    torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------- arms
def arms_for(stage):
    """-> [(arm, eligible)]"""
    if stage == 1:
        A = [(dict(INC, t=t, fam=f, head=h, tok=k), True) for t in TS for f in FAMS for h in HEADS for k in TOKS]
    elif stage == 2:
        c = choice(1)["arm"]
        A = [(c, True)] + [(dict(c, graph=g, tau=tau, alpha=al), True) for g in GRAPHS for tau in TAUS for al in ALPHAS]
    else:
        c = choice(2)["arm"]
        A = [(c, False)] + [(dict(c, src=s, gain=k, gamma=g), True) for s in SRCS for k in GAINS for g in GAMMAS]
        if c["t"] == 100:
            A.append((dict(c, src="r79"), False))
    U = {}
    for x, e in A:
        U.setdefault(name(x), (x, e))
    return list(U.values())


_FITS = None


def fits():
    global _FITS
    if _FITS is None:
        import torch
        import jc_mneg as M
        d = {"mo": {}, "neg": {}}; fl = sorted(p for p in (W / "fit").glob("m*.pt") if ".tmp" not in p.name)
        assert len(fl) == len(PM), f"{len(fl)} of {len(PM)} fit files"
        for p in fl:
            z = torch.load(p, weights_only=False); d["mo"].update(z["mo"]); d["neg"].update(z["neg"])
        _FITS = M.to_dev(d)
    return _FITS


def p79():
    import torch
    import jc_mneg as M
    return M.to_dev({k: dict(v) for k, v in torch.load(W77 / "ov42" / "fit.pt", weights_only=False)["fit"]["20"].items()})


# ---------------------------------------------------------------- dev
def dev_items(a):
    X = json.loads((DEVD / "items.json").read_text())
    return X[a.shard::a.num_shards][: a.limit or None]


def dev(a):
    from PIL import Image
    import jc_ours44 as O44
    import jc_realvoc as R
    arms = [x for x, _ in arms_for(a.stage)]; pipe, st = load(); Wm = R.word_map()
    F_ = fits() if any(x["src"] not in ("none", "r79") for x in arms) else None
    P_ = p79() if any(x["src"] == "r79" for x in arms) else None
    out = W / f"s{a.stage}" / "maps"; out.mkdir(parents=True, exist_ok=True)
    print(f"[xl107:dev{a.stage}] {len(arms)} arms; profile blocks {len(PM)}; T5 {len(T5)}", flush=True)
    for x in dev_items(a):
        o = out / f"{x['id']}.npz"
        if o.exists():
            continue
        t0 = time.perf_counter(); key, word = O44.keyword({"coco60d": "coco"}.get(x["col"], x["col"]), x["name"], Wm)
        img = np.asarray(Image.open(ROOT / x["path"]).convert("RGB"))
        res = compute(pipe, st, img, key, word, arms, F_, P_)
        d = {k: v[1].reshape(64, 64).float().cpu().numpy().astype(np.float16) for k, v in res.items()}
        assert all(np.isfinite(v).all() for v in d.values()) and len(d) == len(arms)
        tmp = o.with_name(o.stem + ".tmp.npz"); np.savez(tmp, **d); os.replace(tmp, o)
        print(f"[xl107:dev{a.stage}] {x['id']} {x['name']} ({word}) {time.perf_counter() - t0:.1f}s", flush=True)


def score(a):
    from multiprocessing import get_context
    X = {x["id"]: x for x in json.loads((DEVD / "items.json").read_text())}; sd = W / f"s{a.stage}"
    od = sd / "scores"; od.mkdir(parents=True, exist_ok=True)
    jobs = [(str(f), str(ROOT / X[f.stem]["path"]), str(DEVD / "masks" / f.name), str(od / f.name))
            for f in sorted((sd / "maps").glob("*.npz")) if ".tmp" not in f.name]
    with get_context("fork").Pool(a.workers) as p:
        for i, _ in enumerate(p.imap_unordered(S92._score_one, jobs, chunksize=4)):
            if i % 500 == 0:
                print(f"scored {i + 1} / {len(jobs)}", flush=True)
    print(f"scored {len(jobs)} map files (stage {a.stage})", flush=True)


class Cols(S92.Cols):
    def __init__(self, it, nb=2000):
        from jc_ladder70 import Set
        self.ix = {c: np.array([i for i, x in enumerate(it) if x["col"] == c]) for c in COLS}
        self.S = {c: Set(np.array([it[i]["cls"] for i in ix]), np.array([it[i]["img"] for i in ix]), nb, seed=SEED)
                  for c, ix in self.ix.items() if len(ix)}


def load_stage(stage):
    X = json.loads((DEVD / "items.json").read_text()); per = {}
    for f in sorted((W / f"s{stage}" / "scores").glob("*.npz")):
        if ".tmp" not in f.name:
            z = np.load(f); per[f.stem] = {str(k): c for k, c in zip(z["keys"], z["c"])}
    it = [x for x in X if x["id"] in per]
    keys = sorted(set.intersection(*[set(per[x["id"]]) for x in it]))
    return it, {k: np.stack([per[x["id"]][k] for x in it]) for k in keys}, len(X)


def select(a):
    it, C, nall = load_stage(a.stage); E = Cols(it, a.boot); A = arms_for(a.stage); arm_of = {name(x): x for x, _ in A}
    elig = {name(x) for x, e in A if e}
    ref = name(INC) if a.stage == 1 else name(choice(a.stage - 1)["arm"])
    assert ref in C, (ref, list(C)[:5])
    sc = {k: E.score(v[:, I55]) for k, v in C.items()}; cl = {k: E.cols(v[:, I55]) for k, v in C.items()}
    ok = {k for k in sc if k in elig and all(cl[k][c] >= cl[ref][c] - GUARD for c in cl[ref])}
    top = max((k for k in sc if k in elig), key=lambda k: sc[k])
    if a.stage < 3:                     # incumbent kept unless a guarded arm is >= MARGIN better
        best = max(ok | {ref}, key=lambda k: (sc[k], k == ref)); adopt = best != ref and sc[best] >= sc[ref] + MARGIN
        win = best if adopt else ref; rule = f"best arm with no column more than {GUARD} below the incumbent replaces it if ≥ {MARGIN} better"
    else:                               # NEGATE needs a gate: best guarded gated arm (vs the ungated stage 2 choice), else best gated arm
        best = max(ok, key=lambda k: sc[k]) if ok else top; adopt = True; win = best
        rule = f"best gated arm with no column more than {GUARD} below the ungated stage 2 choice (if none passes the guard: best gated arm)"
    res = {"arm": arm_of[win], "name": win, "score": sc[win], "ref": ref, "ref_score": sc[ref], "best": best, "best_score": sc[best],
           "top_unguarded": top, "adopted": bool(adopt), "guard_passed": best in ok, "items": len(it), "items_all": nall}
    L = [f"# Run 107 stage {a.stage} (SDXL): {STAGE_TXT[a.stage]}\n",
         f"dev94, {len(it)} of {nall} items; guided filter; class-macro mIoU at 0.55, mean of the columns "
         f"({', '.join(f'{c} {len(E.ix[c])}' for c in E.S)}). Rule: {rule}.\n",
         f"Reference `{ref}` {sc[ref]:.4f}; best allowed `{best}` {sc[best]:.4f}; chosen **`{win}`** {sc[win]:.4f}. "
         f"Best without the guard: `{top}` {sc[top]:.4f}.\n"]
    d = E.boot(C[win][:, I55]) - E.boot(C[ref][:, I55])
    L.append(f"Chosen − reference {sc[win] - sc[ref]:+.4f} [{np.percentile(d, 2.5):+.4f}, {np.percentile(d, 97.5):+.4f}] (descriptive)\n")
    if a.stage == 3:
        ts = {th: E.score(C[win][:, i]) for i, th in enumerate(THRS)}; bt = max(ts, key=lambda th: (ts[th], th == 0.55))
        thr = bt if ts[bt] >= ts[0.55] + MARGIN else 0.55; res["thr"] = thr; res["thr_scores"] = ts
        L.append("Threshold on the chosen arm: " + ", ".join(f"{th:g} {v:.4f}" for th, v in ts.items()) + f" → **{thr:g}**\n")
    L += ["| Arm | Score | − ref. | " + " | ".join(E.S) + " | guard |", "|---|---:|---:|" + "---:|" * len(E.S) + "---|"]
    order = sorted(sc, key=lambda k: -sc[k]); show = order[:40] + [k for k in order[40:] if k == ref]
    for k in show:
        L.append(f"| `{k}`{' (ref.)' if k == ref else ''} | {sc[k]:.4f} | {sc[k] - sc[ref]:+.4f} | "
                 + " | ".join(f"{cl[k][c]:.4f}" for c in E.S) + f" | {'ok' if k in ok else ('—' if k not in elig else 'fails')} |")
    if a.stage == 1:                    # marginal means per factor (descriptive)
        L += ["\n## Factor means (stage 1, all arms with that level)\n", "| Factor | Level | mean score |", "|---|---|---:|"]
        for fac, lv in (("t", TS), ("fam", list(FAMS)), ("head", HEADS), ("tok", TOKS)):
            for v in lv:
                ks = [k for k in sc if arm_of[k][fac] == v]; L.append(f"| {fac} | {v} | {np.mean([sc[k] for k in ks]):.4f} |")
    txt = "\n".join(L) + "\n"; print(txt)
    (W / f"choice{a.stage}.json").write_text(json.dumps(res, indent=1)); OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"stage{a.stage}.md").write_text(txt)


# ---------------------------------------------------------------- profile pass and fits
def prof_jobs(a):
    J = sorted(json.loads((S92.W90 / "jobs.json").read_text()), key=lambda x: int(x["img"]))
    if a.smoke:                         # a few photos of common words, so dev / eval items get a gate in the smoke test
        J = [x for x in J if x["pos42"] in ("person", "dog", "car", "chair", "cat")][:30]
    return J[a.shard::a.num_shards][: a.limit or None]


def prof(a):
    import torch
    import torch.nn.functional as F
    from PIL import Image
    import jc_ov42 as O, jc_ours44 as O44
    import jc_realvoc as R
    import jc_d175 as D
    from src.segmentation.attention_aggregation import find_token_subsequence
    t = choice(1)["arm"]["t"]; pipe, st = load(); st.ca_mods = set(); st.sa_mods = set(); st.need_goca = False; Wm = R.word_map()
    tok = pipe.tokenizer; mods = {m: pipe.unet.get_submodule(m) for m in PM}; KC = {}
    out = W / "prof"; out.mkdir(parents=True, exist_ok=True)

    def keys(v):                                    # jc_trio.class_keys on SDXL: the word's own padded prompt
        if v not in KC:
            ids = tok(v, padding="max_length", max_length=77, truncation=True)["input_ids"]
            tg = list(find_token_subsequence(ids, tok(v, add_special_tokens=False)["input_ids"])); assert tg, v
            pe, _ = D._xl_embed(pipe, v); KC[v] = (pe, tg)
        pe, tg = KC[v]
        return {m: mod.to_k(pe).view(1, -1, mod.heads, mod.to_k.out_features // mod.heads).transpose(1, 2)[0].float()
                for m, mod in mods.items()}, tg
    with torch.no_grad():
        for x in prof_jobs(a):
            o = out / f"{x['img']}.npz"
            if o.exists():
                continue
            t0 = time.perf_counter(); w = x["own"]; pw = w if w in O44.SYN44 else O.pword(w, Wm)
            one_pass(pipe, st, np.asarray(Image.open(O.COCO / x["path"]).convert("RGB")), f"A photograph of a {pw}", pw, t)
            d = {"modules": np.array(PM), "t": t}
            for kind, vs, frac in (("p", [v for v in (x["pos42"], x["pos44"]) if v], TOP_P), ("n", x["neg42"] + x["neg44"], TOP_N)):
                for v in vs:
                    K, tg = keys(v)
                    for mi, m in enumerate(PM):
                        q = st.q[m]; N = q.shape[1]; k = max(1, round(frac * N))
                        U = F.normalize(q.permute(1, 0, 2).reshape(N, -1), dim=-1)
                        a_ = (q @ K[m].transpose(-1, -2) * mods[m].scale).softmax(-1)[..., tg].mean(-1).mean(0)
                        d[f"{kind}.{v}.{mi:02d}"] = U[a_.topk(k).indices].cpu().numpy().astype(np.float16)
            tmp = o.with_name(o.stem + ".tmp.npz"); np.savez(tmp, **d); os.replace(tmp, o)
            print(f"[xl107:prof:t{t}] {x['img']} own {w} neg {len(x['neg42'])}+{len(x['neg44'])} {time.perf_counter() - t0:.1f}s", flush=True)
            st.clear()


def fit(a):
    """head MK4, p5q1F, K 4 (run 94's SD 1.5 recipe) per profile block of the shard."""
    import torch
    import torch.nn.functional as F
    import jc_mneg as M
    J = prof_jobs(argparse.Namespace(smoke=a.smoke, shard=0, num_shards=1, limit=0)); pd = W / "prof"
    fs = [pd / f"{x['img']}.npz" for x in J]; miss = [f for f in fs if not f.exists()]
    assert not miss, f"{len(miss)} profile files missing"
    mis = [int(v) for v in a.mods.split(",")] if a.mods else list(range(len(PM)))
    od = W / "fit"; od.mkdir(parents=True, exist_ok=True); torch.manual_seed(SEED)
    for mi in mis:
        m = PM[mi]; o = od / f"m{mi:02d}.pt"
        if o.exists():
            continue
        t0 = time.perf_counter(); pos = defaultdict(list); neg = defaultdict(list)
        for f in fs:
            z = np.load(f)
            for k in z.files:
                if k.endswith(f".{mi:02d}"):
                    kind, v, _ = k.split(".")
                    (pos if kind == "p" else neg)[v].append(z[k])
        H = None; res = {"mo": {}, "neg": {}, "module": m, "stats": {}}
        for v in sorted(pos):
            Pf = torch.from_numpy(np.concatenate(pos[v]).astype(np.float32)); D_ = Pf.shape[1]; H = D_ // 64
            Pf = S93.heads_split(Pf, H); mo = Pf.mean(0); res["mo"][(v, m)] = mo
            if v not in neg:
                continue
            X = F.normalize(S93.heads_split(torch.from_numpy(np.concatenate(neg[v]).astype(np.float32)), H), dim=1)
            mon = F.normalize(mo, dim=0); tau = float((F.normalize(Pf, dim=1) @ mon).median()); kk = (X @ mon) < tau
            n0 = X.shape[0]; X = X[kk] if int(kk.sum()) > 0 else X
            C4, _, _ = M.cluster(X, 4); res["neg"][(v, m)] = {4: C4}; res["stats"][v] = (len(pos[v]), int(Pf.shape[0]), n0, int(X.shape[0]))
        res["H"] = H
        tmp = o.with_name(o.stem + ".tmp.pt"); torch.save(res, tmp); os.replace(tmp, o)
        print(f"[xl107:fit] {mi} {m} H{H}: {len(res['mo'])} profiles, {len(res['neg'])} with negatives "
              f"{time.perf_counter() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------- evaluation
def eval_arms():
    o = dict(INC); n = choice(3)["arm"]
    return {"old-n": o, "old-g": dict(o, src="r79"), "new-n": dict(n, src="none"), "new-g": n}


def eval_(a):
    import jc_realvoc as R
    arms = eval_arms(); U = list({name(v): v for v in arms.values()}.values())
    pipe, st = load(); Wm = R.word_map(); F_ = fits(); P_ = p79()
    dom = "real" if a.src in ("voc", "context", "coco") else "gen"; s = a.src if dom == "real" else a.src[1:]
    out = W / "eval" / f"cap_{dom}_{s}"; out.mkdir(parents=True, exist_ok=True); ref = W79 / f"cap_real_{s}"; nchk = 0
    print(f"[xl107:eval:{a.src}] " + "; ".join(f"{k} {name(v)}" for k, v in arms.items()), flush=True)
    for x in S92.eval_items(a):
        o = out / f"{x['id']}.npz"
        if o.exists():
            continue
        t0 = time.perf_counter(); img, key, word, cls = S92.eval_image(a.src, x, Wm)
        res = compute(pipe, st, img, key, word, U, F_, P_)
        nm = list(arms); arr = np.stack([res[name(arms[n])][0].float().cpu().numpy() for n in nm] +
                                        [res[name(arms[n])][1].float().cpu().numpy() for n in nm]).reshape(-1, 64, 64)
        assert np.isfinite(arr).all()
        extra = {"cls": cls}
        if dom == "real":
            extra["area"] = float(x["area"])
        else:
            z = np.load(x["gen"]); extra.update(truth=z["truth"], image=z["image"], half=z["half"], wi=z["wi"])
        if nchk < 5 and dom == "real" and (ref / f"{x['id']}.npz").exists():       # old arms vs run 79's capture (other GPU: ~1e-2)
            zr = np.load(ref / f"{x['id']}.npz"); rn = [str(v) for v in zr["names"]]
            mine = {f"{n}|R2": arr[len(nm) + i] for i, n in enumerate(nm)}
            print("  check vs run 79 capture: " + ", ".join(
                f"{p} {float(np.abs(mine[p] - zr['maps'][rn.index(q)].astype(np.float32)).max()):.1e}"
                for p, q in (("old-n|R2", "u-|R2"), ("old-g|R2", "ours|R2")) if q in rn), flush=True)
            nchk += 1
        tmp = o.with_name(o.stem + ".tmp.npz")
        np.savez(tmp, maps=arr.astype(np.float16), names=np.array([f"{n}|seed" for n in nm] + [f"{n}|R2" for n in nm]), **extra)
        os.replace(tmp, o)
        print(f"[xl107:eval:{a.src}] {x['id']} {cls} {time.perf_counter() - t0:.1f}s", flush=True)


# ---------------------------------------------------------------- report
def report(a):
    import jc_score44 as S44
    from jc_ladder70 import Set
    from jc_real44 import VOC20
    D30, H30 = S93.split30(); THRG = [round(float(v), 3) for v in S44.THR]
    sets = [("real", "voc", "PASCAL VOC"), ("real", "context", "PASCAL Context"), ("real", "coco", "COCO-Object"),
            ("gen", "voc", "VOC-Sim"), ("gen", "coco", "COCO-Cap")]
    thr_xl = choice(3).get("thr", 0.55); thr15 = json.loads((W94 / "sd15" / "choice2.json").read_text()).get("thr", 0.55)
    src = {"xl": W / "eval", "sd15": W94 / "sd15" / "eval"}

    def load(k, dom, s):
        d = src[k] / f"scores_{dom}_{s}"
        fs = sorted(f for f in d.glob("*.npz") if ".tmp" not in f.name) if d.exists() else []
        return {f.stem: np.load(f) for f in fs} if fs else None
    D = {}
    for dom, s, nm in sets:
        Zs = {k: load(k, dom, s) for k in src}
        if any(z is None for z in Zs.values()):
            continue
        ids = sorted(set(Zs["xl"]) & set(Zs["sd15"]))
        z0 = Zs["xl"]; cls = np.array([str(z0[i]["cls"]) for i in ids]); grp = np.array([str(z0[i]["img"]) for i in ids])
        val = {}
        for n in ("old-n", "old-g", "new-n", "new-g"):
            th = thr_xl if n.startswith("new") else 0.55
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
            ("SDXL, run 79 settings, no gate", "xl:old-n"), ("SDXL, run 79 settings, NEGATE", "xl:old-g"),
            ("SDXL, run 107 settings, no gate", "xl:new-n"), ("SDXL, run 107 settings, NEGATE", "xl:new-g")]
    L = ["# Run 107: SDXL NEGATE vs SD 1.5 NEGATE (`PLAN.md`)\n",
         f"Class-macro mIoU, guided filter; threshold 0.55 for run 79, the selected one for run 107 ({thr_xl:g}) and SD 1.5 run 94 "
         f"({thr15:g}). SDXL and SD 1.5 are separate captures of the same items; photo / image bootstrap ({a.boot}) on the shared items.",
         f"- SDXL run 79: `{name(INC)}` with run 77's T5 gate on the seed; run 107: `{choice(3)['name']}`", "",
         "| | " + " | ".join(f"{k} ({v[2]})" for k, v in D.items()) + " |", "|---|" + "---:|" * len(D)]
    for lab, k in rows:
        L.append(f"| {lab} | " + " | ".join(f"{S.miou(V[k]):.3f}" for S, V, _ in D.values()) + " |")
    L += ["\n## Differences [95%]\n", "| | " + " | ".join(D) + " |", "|---|" + "---|" * len(D)]
    comps = (("SDXL run 107 − SD 1.5 run 94 (NEGATE)", "xl:new-g", "sd15:new-g"),
             ("SDXL run 107 − SD 1.5 run 94 (no gate)", "xl:new-n", "sd15:new-n"),
             ("SDXL gate gain, run 107", "xl:new-g", "xl:new-n"), ("SD 1.5 gate gain, run 94", "sd15:new-g", "sd15:new-n"),
             ("SDXL run 107 − run 79 (NEGATE)", "xl:new-g", "xl:old-g"), ("SDXL run 107 − run 79 (no gate)", "xl:new-n", "xl:old-n"))
    for lab, x, y in comps:
        c = []
        for S, V, _ in D.values():
            d = S.boot(V[x]) - S.boot(V[y]); c.append(f"{S.miou(V[x]) - S.miou(V[y]):+.3f} [{np.nanpercentile(d, 2.5):+.3f}, {np.nanpercentile(d, 97.5):+.3f}]")
        L.append(f"| {lab} | " + " | ".join(c) + " |")
    real = [k for k in ("PASCAL VOC", "PASCAL Context", "COCO-Object") if k in D]

    def mean3(x, y):
        pt = np.mean([D[k][0].miou(D[k][1][x]) - D[k][0].miou(D[k][1][y]) for k in real])
        bd = np.mean([D[k][0].boot(D[k][1][x]) - D[k][0].boot(D[k][1][y]) for k in real], 0)
        return pt, np.nanpercentile(bd, 2.5), np.nanpercentile(bd, 97.5), bd
    if len(real) == 3:
        pt, lo, hi, _ = mean3("xl:new-g", "sd15:new-g")
        L += [f"\n**Primary: SDXL NEGATE (run 107) − SD 1.5 NEGATE (run 94), mean over the three real sets = {pt:+.3f} [{lo:+.3f}, {hi:+.3f}] → "
              f"{'PASSED' if lo > -0.010 else 'FAILED'}** (non-inferiority: lower bound must be > −0.010; "
              f"{'also' if lo > 0 else 'not'} superior, lower bound {'>' if lo > 0 else '≤'} 0)\n"]
        pt, lo, hi, _ = mean3("xl:new-n", "sd15:new-n")
        L += [f"**Secondary 1: SDXL no gate (run 107) − SD 1.5 no gate (run 94) = {pt:+.3f} [{lo:+.3f}, {hi:+.3f}] → "
              f"{'PASSED' if lo > -0.010 else 'FAILED'}** (lower bound > −0.010)\n"]
        pt, lo, hi, bx = mean3("xl:new-g", "xl:new-n")
        _, _, _, b15 = mean3("sd15:new-g", "sd15:new-n"); pt15 = mean3("sd15:new-g", "sd15:new-n")[0]
        dd = bx - b15
        L += [f"**Secondary 2: SDXL gate gain (run 107) = {pt:+.3f} [{lo:+.3f}, {hi:+.3f}] → {'PASSED' if lo > 0 else 'FAILED'}** "
              f"(lower bound > 0). SD 1.5 gate gain {pt15:+.3f}; SDXL − SD 1.5 gain {pt - pt15:+.3f} "
              f"[{np.nanpercentile(dd, 2.5):+.3f}, {np.nanpercentile(dd, 97.5):+.3f}] (descriptive)\n"]
    txt = "\n".join(L) + "\n"; print(txt); OUT.mkdir(parents=True, exist_ok=True); (OUT / f"result{a.tag}.md").write_text(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    for c in ("dev", "score", "select", "prof", "fit", "eval", "report"):
        p = sp.add_parser(c); p.add_argument("--stage", type=int, default=1); p.add_argument("--mods", default="")
        p.add_argument("--src", choices=["voc", "context", "coco", "gvoc", "gcoco"], default="voc")
        p.add_argument("--shard", type=int, default=0); p.add_argument("--num-shards", type=int, default=1)
        p.add_argument("--limit", type=int, default=0); p.add_argument("--workers", type=int, default=16)
        p.add_argument("--boot", type=int, default=2000); p.add_argument("--tag", default="")
        p.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    {"dev": dev, "score": score, "select": select, "prof": prof, "fit": fit, "eval": eval_, "report": report}[a.cmd](a)
