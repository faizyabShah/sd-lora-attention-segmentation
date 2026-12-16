#!/usr/bin/env python3
"""Run 95 (runs/95_sd35/PLAN.md): NEGATE on Stable Diffusion 3.5 Medium (MMDiT-X, 24 joint blocks, 24 heads x 64).

No U-Net: every block sees the same token grid ((res/16)^2 image tokens; 77 CLIP + 77 T5 text tokens, joint attention).
Port of the paper 2 pipeline:
  seed  = word map from a group of blocks: jx (joint softmax, image -> word tokens), tx (softmax over text keys only),
          or cs (attention-output similarity, image outputs . word-token outputs; ConceptAttention-style), from the CLIP
          and / or T5 copies of the word; each block's map min-max, mean over the group.
  walk  = per-head image -> image attention (image keys only) of a block group at temperature tau; R2 re-seeding x2.
  gate  = MK4 on the image queries of a gate-block group (profiles from COCO profile photos, run 90's jobs: the word's
          own top 5% tokens / top 1% tokens of absent words, each from a pass with that word's prompt), consensus = mean.
  read-out = guided filter, threshold.
Search on dev94 (fresh for this backbone): stage 1 resolution x noise level x seed (walk fixed), stage 2 walk,
stage 3 gate blocks x feature x F, stage 4 gain x power, threshold. Eval once: ungated and gated.

embed (GPU)  --  not needed: prompts are encoded on the fly and cached per job.
dev   (GPU) --stage k               maps of every arm on dev94                               -> <W>/s<k>/maps
score / select (CPU)                                                                       -> stage<k>.md
prof  (GPU) --shard                 profile tokens at the chosen setting                    -> <W>/prof/
fit   (GPU) --blocks i,j            MK4 profiles per gate block                             -> <W>/fit/b<i>.pt
eval  (GPU) --src                   ungated and gated                                       -> <W>/eval/cap_*
report (CPU)                                                                               -> result.md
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
import jc_sd94 as S94                                                     # noqa: E402

CACHE = Path("/home/shafa/sg_comp")
W = Path(os.environ.get("SD35_WORK", str(CACHE / "jc_sd35")))
OUT = ROOT / os.environ.get("SD35_OUT", "runs/95_sd35")
MODEL_ID = "stabilityai/stable-diffusion-3.5-medium"
RUN = os.environ.get("SD35_RUN", "95")                      # run number in report titles
W94 = CACHE / "jc_sd94"
NB, NH, HD = 24, 24, 64
RESS = (512, 1024)
SIGMAS = (0.1, 0.25, 0.4, 0.6)
TYPES = ("jx", "tx", "cs")
TOKS = ("clip", "t5", "both")
SEEDB = {"b0-7": range(0, 8), "b8-15": range(8, 16), "b16-23": range(16, 24), "b0-23": range(0, 24), "b8-23": range(8, 24)}
GRAPHB = {"g0-11": range(0, 12), "g6-17": range(6, 18), "g12-23": range(12, 24), "gall2": range(0, 24, 2)}
TAUS, ALPHAS = (0.4, 0.6, 0.8, 1.0), (0.8, 0.9, 0.95)
GCAND = (1, 4, 7, 10, 13, 16, 19, 22)                    # gate candidate blocks (profiles stored only for these)
GATEB = {"e": (1, 4, 7), "m": (10, 13, 16), "l": (19, 22), "em": (1, 4, 7, 10, 13, 16), "ml": (10, 13, 16, 19, 22), "all": GCAND}
GAINS, GAMMAS = (2.0, 4.0, 8.0), (0.5, 1.0, 2.0)
NEGCAP = int(os.environ.get("SD35_NEGCAP", 8))                                              # absent words per profile photo (seeded sample)
FITS = ("p5q1N", "p5q1F")
FEATS = ("raw", "head")
THRS = S92.THRS
I55 = THRS.index(0.55)
MARGIN, GUARD = 0.005, 0.010
COLS = S94.COLS
SEED = 95
MAXLEN = 77
PREFIX = "A photograph of a"
STAGE_TXT = {1: "resolution, noise level, seed (no gate; walk g12-23, tau 0.6, alpha 0.9)", 2: "walk graph, temperature, decay (no gate)",
             3: "gate blocks, feature, F", 4: "gain, power; threshold"}
DEF = dict(res=1024, sigma=0.25, typ="jx", tok="both", sb="b8-23", gb="g12-23", tau=0.6, alpha=0.9, src="none",
           feat="head", fit="p5q1F", gain=4.0, gamma=1.0)


def name(x):
    f = lambda v: f"{float(v):g}"
    n = f"r{x['res']}|s{f(x['sigma'])}|{x['typ']}-{x['tok']}|{x['sb']}|{x['gb']}|tau{f(x['tau'])}|a{f(x['alpha'])}"
    if x["src"] == "none":
        return n + "|none"
    return n + f"|G{x['src']}|{x['feat']}|{x['fit']}|k{f(x['gain'])}|g{f(x['gamma'])}"


def choice(k):
    c = json.loads((W / f"choice{k}.json").read_text()); return c


# ---------------------------------------------------------------- model
def model_path():
    p = os.environ.get("SD35_MODEL")
    if p:
        return p
    from huggingface_hub import snapshot_download
    return snapshot_download(MODEL_ID, local_files_only=True)


class Rec:
    """records, per joint block: image queries / keys, text keys, attention outputs (image, text), before the output
    projections. mode 'full' (batch 1) keeps everything; mode 'prof' computes the word map of each batch row in place
    and keeps only that row's top-k query tokens at the profile blocks."""

    def __init__(self):
        self.mode = "full"; self.d = {}; self.prof = None

    def clear(self):
        self.d = {}


def make_proc(i, rec):
    import torch
    import torch.nn.functional as F

    class Proc:
        def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, *args, **kwargs):
            assert encoder_hidden_states is not None
            B, N = hidden_states.shape[0], hidden_states.shape[1]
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
            o = F.scaled_dot_product_attention(Q, K, V, dropout_p=0.0, is_causal=False)
            o = o.transpose(1, 2).reshape(B, -1, attn.heads * hd).to(Q.dtype)
            oi, ot = o[:, :N], o[:, N:]
            if rec.mode == "full":
                rec.d[i] = dict(q=q[0].detach().clone(), k=k[0].detach().clone(), kt=ck[0].detach().clone(),
                                oi=oi[0].detach().clone(), ot=ot[0].detach().clone())
            elif i in rec.prof["blocks"]:
                P = rec.prof
                for b in range(B):
                    m = word_map_from(P["typ"], P["idx"][b], q[b], k[b], ck[b], oi[b], ot[b])
                    kk = P["kpos"] if b == 0 else P["kneg"]
                    top = m.topk(kk).indices
                    P["out"][(b, i)] = F.normalize(q[b].permute(1, 0, 2).reshape(N, -1)[top].float(), dim=-1).half().cpu()
            ot2 = attn.to_add_out(ot) if not attn.context_pre_only else ot
            oi2 = attn.to_out[1](attn.to_out[0](oi))
            return oi2, ot2
    return Proc()


def load():
    import torch
    from diffusers import StableDiffusion3Pipeline
    torch.set_grad_enabled(False)                                # inference only (cached prompt embeddings must not hold graphs)
    # text encoders are not kept on the GPU (16 GB V100s): prompts come from the on-disk embedding cache (emb), and on a miss
    # the encoders are loaded once (GPU if >= 30 GB, else CPU fp32)
    pipe = StableDiffusion3Pipeline.from_pretrained(model_path(), text_encoder=None, text_encoder_2=None, text_encoder_3=None,
                                                    torch_dtype=torch.float16)
    pipe.transformer.to("cuda"); pipe.vae.to("cuda", torch.float32); pipe._enc_dev = None
    pipe.set_progress_bar_config(disable=True)
    rec = Rec(); T = pipe.transformer
    assert len(T.transformer_blocks) == NB and T.config.num_attention_heads == NH and T.config.attention_head_dim == HD
    for i, blk in enumerate(T.transformer_blocks):
        blk.attn.set_processor(make_proc(i, rec))
    pipe._emb = {}
    return pipe, rec


def token_idx(tok, prompt, prefix):
    full = tok(prompt, add_special_tokens=True)["input_ids"]; pre = tok(prefix, add_special_tokens=True)["input_ids"]
    L = len(pre) - 1                                              # drop the prefix's end token
    assert full[:L] == pre[:L], (prompt, full, pre)
    idx = list(range(L, len(full) - 1)); assert idx and idx[-1] < MAXLEN, (prompt, idx)
    return idx


EMB = CACHE / "jc_sd35_emb"                                  # shared by smoke and full runs (deterministic)


def _encoders(pipe):
    import torch
    from transformers import CLIPTextModelWithProjection, T5EncoderModel
    if pipe._enc_dev is None:
        big = torch.cuda.get_device_properties(0).total_memory >= 30e9
        dev, dt = ("cuda", torch.float16) if big else ("cpu", torch.float32)
        mp = model_path()
        pipe.text_encoder = CLIPTextModelWithProjection.from_pretrained(mp, subfolder="text_encoder", torch_dtype=dt).to(dev)
        pipe.text_encoder_2 = CLIPTextModelWithProjection.from_pretrained(mp, subfolder="text_encoder_2", torch_dtype=dt).to(dev)
        pipe.text_encoder_3 = T5EncoderModel.from_pretrained(mp, subfolder="text_encoder_3", torch_dtype=dt).to(dev)
        pipe._enc_dev = dev
        print(f"[sd35] text encoders loaded on {dev}", flush=True)
    return pipe._enc_dev


def embed(pipe, word):
    """prompt embeddings [1, 154, 4096], pooled [1, 2048], and the word's token positions (CLIP part 0..76, T5 part 77..153)."""
    import hashlib
    import torch
    if word not in pipe._emb:
        f = EMB / (hashlib.md5(word.encode()).hexdigest() + ".pt")
        if f.exists():
            z = torch.load(f, weights_only=False); assert z["word"] == word
        else:
            prompt = f"{PREFIX} {word}"; dev = _encoders(pipe)
            pe, _, pooled, _ = pipe.encode_prompt(prompt=prompt, prompt_2=None, prompt_3=None, device=dev, num_images_per_prompt=1,
                                                  do_classifier_free_guidance=False, max_sequence_length=MAXLEN)
            assert pe.shape[1] == 2 * MAXLEN, pe.shape
            ic = token_idx(pipe.tokenizer, prompt, PREFIX); i5 = [MAXLEN + j for j in token_idx(pipe.tokenizer_3, prompt, PREFIX)]
            z = {"word": word, "pe": pe.half().cpu(), "pooled": pooled.half().cpu(), "idx": {"clip": ic, "t5": i5, "both": ic + i5}}
            EMB.mkdir(parents=True, exist_ok=True); tmp = f.with_name(f.stem + f".{os.getpid()}.tmp"); torch.save(z, tmp); os.replace(tmp, f)
        pipe._emb[word] = (z["pe"].cuda(), z["pooled"].cuda(), z["idx"])
    return pipe._emb[word]


def emb(a):
    """fill the embedding cache with every word dev94, the evaluation sets and the profile photos can ask for."""
    import jc_ov42 as O, jc_ours44 as O44
    import jc_realvoc as R
    from jc_real44 import VOC20
    Wm = R.word_map(); words = set()
    words |= {O44.keyword({"coco60d": "coco"}.get(x["col"], x["col"]), x["name"], Wm)[1] for x in json.loads((W94 / "dev94" / "items.json").read_text())}
    for src in ("voc", "coco", "context"):
        words |= {O44.keyword(src, x["cls"], Wm)[1] for x in S92.eval_items(argparse.Namespace(src=src, shard=0, num_shards=1, limit=0))}
    words |= {O44.keyword("voc", c, Wm)[1] for c in VOC20}
    pw = lambda w: w if w in O44.SYN44 else O.pword(w, Wm)
    for x in json.loads((S92.W90 / "jobs.json").read_text()):
        words |= {pw(x["own"])} | {pw(v) for v in x["neg42"] + x["neg44"]}
    import torch
    from diffusers import StableDiffusion3Pipeline
    torch.set_grad_enabled(False)
    pipe = StableDiffusion3Pipeline.from_pretrained(model_path(), text_encoder=None, text_encoder_2=None, text_encoder_3=None,
                                                    torch_dtype=torch.float16)
    pipe._enc_dev = None; pipe._emb = {}
    for i, w in enumerate(sorted(words)):
        embed(pipe, w); pipe._emb.clear()
    print(f"[sd35:emb] {len(words)} words cached in {EMB}", flush=True)


def latent(pipe, img_u8, res):
    import torch
    import torch.nn.functional as F
    x = torch.from_numpy(np.ascontiguousarray(img_u8)).permute(2, 0, 1)[None].float().cuda() / 127.5 - 1
    x = F.interpolate(x, size=(res, res), mode="bicubic", align_corners=False).clamp(-1, 1)
    z = pipe.vae.encode(x).latent_dist.mean
    return (z - pipe.vae.config.shift_factor) * pipe.vae.config.scaling_factor


def forward(pipe, z0, sigma, words, noise_seed=0):
    """one transformer pass of the noised latent with each word's prompt (batched)."""
    import torch
    eps = torch.randn(z0.shape, generator=torch.Generator(device="cpu").manual_seed(noise_seed)).cuda()
    zt = ((1 - sigma) * z0 + sigma * eps).half()
    E = [embed(pipe, w) for w in words]; B = len(words)
    pe = torch.cat([e[0] for e in E]); pooled = torch.cat([e[1] for e in E])
    with torch.no_grad():
        pipe.transformer(hidden_states=zt.repeat(B, 1, 1, 1), timestep=torch.full((B,), sigma * 1000.0, device="cuda"),
                         encoder_hidden_states=pe, pooled_projections=pooled, return_dict=False)
    return [e[2] for e in E]


# ---------------------------------------------------------------- maps
def word_maps(typ, Is, q, k, kt, oi, ot, chunk=1024):
    """q, k [H, N, d]; kt [H, T, d]; oi [N, D]; ot [T, D]; Is {name: word-token positions} -> {name: [N]} (float32)."""
    import torch
    if typ == "cs":
        return {n: (oi.float() @ ot[I].float().T).mean(-1) for n, I in Is.items()}
    q, k, kt = q.float(), k.float(), kt.float(); s = 1.0 / math.sqrt(q.shape[-1])
    if typ == "tx":
        P = torch.softmax(torch.einsum("hnd,htd->hnt", q, kt) * s, -1)
        return {n: P[..., I].sum(-1).mean(0) for n, I in Is.items()}
    out = {n: [] for n in Is}
    for a in range(0, q.shape[1], chunk):
        qc = q[:, a:a + chunk]; li = torch.einsum("hnd,hmd->hnm", qc, k) * s; lt = torch.einsum("hnd,htd->hnt", qc, kt) * s
        lse = torch.logsumexp(torch.cat([li, lt], -1), -1); del li
        for n, I in Is.items():
            out[n].append(torch.exp(lt[..., I] - lse[..., None]).sum(-1).mean(0))
    return {n: torch.cat(v) for n, v in out.items()}


def word_map_from(typ, I, q, k, kt, oi, ot):
    return word_maps(typ, {0: I}, q, k, kt, oi, ot)[0]


def mm(x):
    return S92.mm(x)


def graph(rec, blocks, tau):
    return S92.graph([(rec.d[b]["q"], rec.d[b]["k"]) for b in blocks], tau)


def gate_features(rec, b, feat):
    import torch.nn.functional as F
    q = rec.d[b]["q"].float(); H, N, d = q.shape
    u = F.normalize(q.permute(1, 0, 2).reshape(N, H * d), dim=-1)
    return u if feat == "raw" else S93.heads_split(u, H)


def up64(x, side):
    import torch.nn.functional as F
    if side == 64:
        return x
    return F.interpolate(x.reshape(-1, 1, side, side), size=(64, 64), mode="bilinear", align_corners=False).reshape(x.shape[0], -1)


def compute(pipe, rec, img, key, word, arms, fits=None, noise_seed=0):
    """-> {name: (seed [4096], R2 [4096])} (on the 64 x 64 grid)."""
    import torch
    out = {}
    for res in sorted({x["res"] for x in arms}):
        z0 = latent(pipe, img, res); side = res // 16; Ar = [x for x in arms if x["res"] == res]
        for sg in sorted({x["sigma"] for x in Ar}):
            As = [x for x in Ar if x["sigma"] == sg]
            rec.mode = "full"; rec.clear(); idx = forward(pipe, z0, sg, [word], noise_seed)[0]
            need = defaultdict(set)
            for x in As:
                for b in SEEDB[x["sb"]]:
                    need[(x["typ"], b)].add(x["tok"])
            bm = {}
            for (typ, b), toks in need.items():
                d = rec.d[b]
                for tk, m in word_maps(typ, {tk: idx[tk] for tk in toks}, d["q"], d["k"], d["kt"], d["oi"], d["ot"]).items():
                    bm[(typ, tk, b)] = mm(m)
            gc = {}
            S = []
            for x in As:
                s = torch.stack([bm[(x["typ"], x["tok"], b)] for b in SEEDB[x["sb"]]]).mean(0)
                if x["src"] != "none":
                    gk = (x["src"], x["feat"], x["fit"], float(x["gain"]))
                    if gk not in gc:
                        P = fits[(x["feat"], x["fit"])]; gs = []
                        for b in GATEB[x["src"]]:
                            mo, neg = P["mo"].get((key, b)), P["neg"].get((key, b))
                            if mo is not None and neg is not None:
                                gs.append(S93.g_multi(gate_features(rec, b, x["feat"]), mo, neg[4], float(x["gain"])))
                        gc[gk] = (sum(gs) / len(gs)).clamp(0, 1) if gs else None
                    if gc[gk] is not None:
                        s = s * gc[gk] ** float(x["gamma"])
                S.append(mm(s))
            S = torch.stack(S)
            for gb in sorted({x["gb"] for x in As}):
                for tau in sorted({float(x["tau"]) for x in As if x["gb"] == gb}):
                    G = graph(rec, GRAPHB[gb], tau)
                    for al in sorted({float(x["alpha"]) for x in As if x["gb"] == gb and float(x["tau"]) == tau}):
                        ii = [j for j, x in enumerate(As) if x["gb"] == gb and float(x["tau"]) == tau and float(x["alpha"]) == al]
                        R = S92.r2(G, S[ii], al)
                        Sx, Rx = up64(S[ii], side), up64(R, side)
                        for j, i in enumerate(ii):
                            out[name(As[i])] = (Sx[j], Rx[j])
                    del G
            rec.clear()
    torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------- arms
def arms_for(stage):
    """-> [(arm, eligible)]"""
    if stage == 1:
        A = [(dict(DEF, res=r, sigma=s, typ=t, tok=k, sb=b), True) for r in RESS for s in SIGMAS for t in TYPES for k in TOKS for b in SEEDB]
    elif stage == 2:
        c = choice(1)["arm"]; A = [(c, True)] + [(dict(c, gb=g, tau=ta, alpha=al), True) for g in GRAPHB for ta in TAUS for al in ALPHAS]
    elif stage == 3:
        c = choice(2)["arm"]; A = [(c, False)] + [(dict(c, src=s, feat=f, fit=fi), True) for s in GATEB for f in FEATS for fi in FITS]
    else:
        c = choice(3)["arm"]; A = [(dict(c, src="none"), False), (c, True)] + [(dict(c, gain=k, gamma=g), True) for k in GAINS for g in GAMMAS]
    U = {}
    for x, e in A:
        U.setdefault(name(x), (x, e))
    return list(U.values())


# ---------------------------------------------------------------- dev
def dev_items(a):
    X = json.loads((W94 / "dev94" / "items.json").read_text())
    return X[a.shard::a.num_shards][: a.limit or None]


def load_fits(arms):
    import torch
    import jc_mneg as M
    need = {(x["feat"], x["fit"]) for x in arms if x["src"] != "none"}
    if not need:
        return None
    P = {k: {"mo": {}, "neg": {}} for k in need}
    for f in sorted((W / "fit").glob("b*.pt")):
        if ".tmp" in f.name:
            continue
        z = torch.load(f, weights_only=False)
        for k in need:
            P[k]["mo"].update(z["fits"][k]["mo"]); P[k]["neg"].update(z["fits"][k]["neg"])
    return {k: M.to_dev(v) for k, v in P.items()}


def dev(a):
    from PIL import Image
    import jc_ours44 as O44
    import jc_realvoc as R
    AE = arms_for(a.stage); arms = [x for x, _ in AE]; pipe, rec = load(); Wm = R.word_map(); fits = load_fits(arms)
    out = W / f"s{a.stage}" / "maps"; out.mkdir(parents=True, exist_ok=True)
    print(f"[sd35:dev{a.stage}] {len(arms)} arms", flush=True)
    for x in dev_items(a):
        o = out / f"{x['id']}.npz"
        if o.exists():
            continue
        t0 = time.perf_counter(); key, word = O44.keyword({"coco60d": "coco"}.get(x["col"], x["col"]), x["name"], Wm)
        img = np.asarray(Image.open(ROOT / x["path"]).convert("RGB"))
        res = compute(pipe, rec, img, key, word, arms, fits)
        d = {k: v[1].reshape(64, 64).float().cpu().numpy().astype(np.float16) for k, v in res.items()}
        assert all(np.isfinite(v).all() for v in d.values()) and len(d) == len(arms), "non-finite or missing maps"
        tmp = o.with_name(o.stem + ".tmp.npz"); np.savez(tmp, **d); os.replace(tmp, o)
        print(f"[sd35:dev{a.stage}] {x['id']} {x['name']} ({word}) {time.perf_counter() - t0:.1f}s", flush=True)


def score(a):
    from multiprocessing import get_context
    X = {x["id"]: x for x in json.loads((W94 / "dev94" / "items.json").read_text())}; sd = W / f"s{a.stage}"
    od = sd / "scores"; od.mkdir(parents=True, exist_ok=True)
    jobs = [(str(f), str(ROOT / X[f.stem]["path"]), str(W94 / "dev94" / "masks" / f.name), str(od / f.name))
            for f in sorted((sd / "maps").glob("*.npz")) if ".tmp" not in f.name]
    with get_context("fork").Pool(a.workers) as p:
        for i, _ in enumerate(p.imap_unordered(S92._score_one, jobs, chunksize=4)):
            if i % 500 == 0:
                print(f"scored {i + 1} / {len(jobs)}", flush=True)


def select(a):
    X = json.loads((W94 / "dev94" / "items.json").read_text()); sd = W / f"s{a.stage}"; per = {}
    for f in sorted((sd / "scores").glob("*.npz")):
        if ".tmp" not in f.name:
            z = np.load(f); per[f.stem] = {str(k): c for k, c in zip(z["keys"], z["c"])}
    it = [x for x in X if x["id"] in per]; keys = sorted(set.intersection(*[set(per[x["id"]]) for x in it]))
    C = {k: np.stack([per[x["id"]][k] for x in it]) for k in keys}; E = S94.Cols(it, a.boot)
    AE = arms_for(a.stage); arm_of = {name(x): x for x, _ in AE}; elig = {name(x) for x, e in AE if e}
    assert set(arm_of) == set(C), sorted(set(arm_of) ^ set(C))[:5]
    sc = {k: E.score(v[:, I55]) for k, v in C.items()}; cl = {k: E.cols(v[:, I55]) for k, v in C.items()}
    if a.stage == 1:
        ki = max(elig, key=lambda k: sc[k]); win = ki; lb = {k: float("nan") for k in C}; ok = set(elig)
    else:
        ki = name(choice(a.stage - 1)["arm"]) if a.stage != 3 else name(choice(2)["arm"])
        bi = E.boot(C[ki][:, I55]); lb = {k: float(np.percentile(E.boot(C[k][:, I55]) - bi, 2.5)) for k in C}
        ok = {k for k in elig if all(cl[k][c] >= cl[ki][c] - GUARD for c in cl[ki])}
        if a.stage == 3:                                       # the gate stage: the best gated arm (NEGATE needs a gate)
            win = max(elig, key=lambda k: sc[k])
        else:
            ad = {k for k in ok if k != ki and sc[k] >= sc[ki] + MARGIN and lb[k] > 0}
            win = max(ad, key=lambda k: sc[k]) if ad else ki
    res = {"arm": arm_of[win], "name": win, "score": sc[win], "incumbent": ki, "inc_score": sc[ki], "items": len(it)}
    L = [f"# Run {RUN} stage {a.stage} (SD 3.5 Medium): {STAGE_TXT[a.stage]}\n",
         f"dev94, {len(it)} of {len(X)} items; guided filter; class-macro mIoU at 0.55, mean of the columns "
         f"({', '.join(f'{c} {len(E.ix[c])}' for c in E.S)}).\n",
         f"Reference `{ki}` {sc[ki]:.4f}; chosen `{win}` {sc[win]:.4f}.\n"]
    if a.stage == 4:
        ts = {th: E.score(C[win][:, i]) for i, th in enumerate(THRS)}; bt = max(ts, key=lambda th: (ts[th], th == 0.55))
        thr = bt if ts[bt] >= ts[0.55] + MARGIN else 0.55; res["thr"] = thr; res["thr_scores"] = ts
        tn = {th: E.score(C[name(dict(arm_of[win], src="none"))][:, i]) for i, th in enumerate(THRS)}
        btn = max(tn, key=lambda th: (tn[th], th == 0.55)); res["thr_none"] = btn if tn[btn] >= tn[0.55] + MARGIN else 0.55
        L.append("Threshold, gated: " + ", ".join(f"{th:g} {v:.4f}" for th, v in ts.items()) + f" → **{thr:g}**\n")
        L.append("Threshold, ungated: " + ", ".join(f"{th:g} {v:.4f}" for th, v in tn.items()) + f" → **{res['thr_none']:g}**\n")
    L += ["| Arm | Score | − ref. [LB] | " + " | ".join(E.S) + " | eligible | guard |", "|---|---:|---:|" + "---:|" * len(E.S) + "---|---|"]
    order = sorted(sc, key=lambda k: -sc[k])
    for k in order[:60] + [k for k in order[60:] if k == ki]:
        L.append(f"| `{k}` | {sc[k]:.4f} | {sc[k] - sc[ki]:+.4f} [{lb[k]:+.4f}] | " + " | ".join(f"{cl[k][c]:.4f}" for c in E.S) +
                 f" | {'yes' if k in elig else 'no'} | {'ok' if k in ok else '—' if k not in elig else 'fails'} |")
    if a.stage == 1:                                              # marginal views (descriptive)
        for fld, vals in (("res", RESS), ("sigma", SIGMAS), ("typ", TYPES), ("tok", TOKS), ("sb", tuple(SEEDB))):
            L.append(f"\nBest arm per {fld}: " + "; ".join(
                f"{v}: {max(sc[k] for k in sc if arm_of[k][fld] == v):.4f}" for v in vals))
    txt = "\n".join(L) + "\n"; print(txt)
    (W / f"choice{a.stage}.json").write_text(json.dumps(res, indent=1)); OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"stage{a.stage}.md").write_text(txt)


# ---------------------------------------------------------------- profiles and fits
def prof(a):
    """profile photos (run 90's jobs): per photo one batched pass, row 0 = own word, rows 1.. = each absent word; top 5% /
    top 1% image tokens of the row's word map (stage 2 seed type and tokens) at every gate candidate block."""
    import torch
    from PIL import Image
    import jc_ov42 as O, jc_ours44 as O44
    import jc_realvoc as R
    c = choice(2)["arm"]; pipe, rec = load(); Wm = R.word_map(); N = (c["res"] // 16) ** 2
    J = S92.prof_jobs(argparse.Namespace(smoke=a.smoke, shard=a.shard, num_shards=a.num_shards, limit=a.limit))
    out = W / "prof"; out.mkdir(parents=True, exist_ok=True)
    pw = lambda w: w if w in O44.SYN44 else O.pword(w, Wm)
    for x in J:
        o = out / f"{x['img']}.npz"
        if o.exists():
            continue
        t0 = time.perf_counter(); pos = [v for v in (x["pos42"], x["pos44"]) if v]; neg = sorted(set(x["neg42"] + x["neg44"])); neg = sorted(random.Random(SEED + int(x["img"])).sample(neg, min(NEGCAP, len(neg))))
        words = [pw(x["own"])] + [pw(v) for v in neg]
        z0 = latent(pipe, np.asarray(Image.open(O.COCO / x["path"]).convert("RGB")), c["res"])
        d = {}
        for a0 in range(0, len(words), 6):                       # batches of <= 6 prompts
            ws = words[a0:a0 + 6]
            idx = [embed(pipe, w)[2][c["tok"]] for w in ws]
            rec.mode = "prof"; rec.prof = dict(blocks=set(GCAND), typ=c["typ"], idx=idx, kpos=max(1, round(0.05 * N)),
                                               kneg=max(1, round(0.01 * N)), out={})
            if a0 > 0:                                           # row 0 of later batches is an absent word too
                rec.prof["kpos"] = rec.prof["kneg"]
            forward(pipe, z0, c["sigma"], ws)
            for (b, i), t in rec.prof["out"].items():
                j = a0 + b
                if j == 0:
                    d[f"p._own.{i:02d}"] = t.numpy()
                else:
                    d[f"n.{neg[j - 1]}.{i:02d}"] = t.numpy()
        rec.mode = "full"; rec.prof = None
        tmp = o.with_name(o.stem + ".tmp.npz"); np.savez(tmp, **d); os.replace(tmp, o)
        print(f"[sd35:prof] {x['img']} own {x['own']} neg {len(neg)} {time.perf_counter() - t0:.1f}s", flush=True)


def fit(a):
    """MK4 (K = 4) per gate block and key, raw and head features, with and without the F filter (run 90 / 93 recipe)."""
    import torch
    import torch.nn.functional as F
    import jc_mneg as M
    J = S92.prof_jobs(argparse.Namespace(smoke=a.smoke, shard=0, num_shards=1, limit=a.limit))
    if a.smoke:
        J = [x for x in J if (W / "prof" / f"{x['img']}.npz").exists()]
    fs = [W / "prof" / f"{x['img']}.npz" for x in J]
    miss = [f for f in fs if not f.exists()]; assert not miss, f"{len(miss)} profile files missing"
    od = W / "fit"; od.mkdir(parents=True, exist_ok=True); torch.manual_seed(SEED)
    for b in [int(v) for v in a.blocks.split(",")]:
        o = od / f"b{b:02d}.pt"
        if o.exists():
            continue
        t0 = time.perf_counter(); pos = defaultdict(list); neg = defaultdict(list)
        for x, f in zip(J, fs):
            z = np.load(f)
            for k in z.files:
                if k.endswith(f".{b:02d}"):
                    kind, v, _ = k.split(".")
                    if kind == "p":
                        for pv in (x["pos42"], x["pos44"]):
                            if pv:
                                pos[pv].append(z[k])
                    else:
                        neg[v].append(z[k])
        res = {(f, c): {"mo": {}, "neg": {}} for f in FEATS for c in FITS}
        for v in sorted(pos):
            u = torch.from_numpy(np.concatenate(pos[v]).astype(np.float32)).cuda()
            un = torch.from_numpy(np.concatenate(neg[v]).astype(np.float32)).cuda() if v in neg else None
            for feat in FEATS:
                Pf = u if feat == "raw" else S93.heads_split(u, NH)
                Xn = None if un is None else (un if feat == "raw" else S93.heads_split(un, NH))
                mo = Pf.mean(0); mon = F.normalize(mo, dim=0)
                for c in FITS:
                    res[(feat, c)]["mo"][(v, b)] = mo.cpu()
                    if Xn is None:
                        continue
                    X = F.normalize(Xn, dim=1)
                    if c.endswith("F"):
                        tau = float((F.normalize(Pf, dim=1) @ mon).median()); kk = (X @ mon) < tau
                        X = X[kk] if int(kk.sum()) > 0 else X
                    C4, _, _ = M.cluster(X, 4); res[(feat, c)]["neg"][(v, b)] = {4: C4.cpu()}
        tmp = o.with_name(o.stem + ".tmp.pt"); torch.save({"fits": res, "block": b}, tmp); os.replace(tmp, o)
        print(f"[sd35:fit] block {b}: {len(pos)} words, {len(neg)} with negatives, {time.perf_counter() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------- evaluation
def eval_arms():
    c = choice(4)["arm"]
    return {"none": dict(c, src="none"), "gate": c}


def eval_(a):
    import jc_realvoc as R
    arms = eval_arms(); U = list(arms.values()); pipe, rec = load(); Wm = R.word_map(); fits = load_fits(U)
    dom = "real" if a.src in ("voc", "context", "coco") else "gen"; s = a.src if dom == "real" else a.src[1:]
    out = W / "eval" / f"cap_{dom}_{s}"; out.mkdir(parents=True, exist_ok=True)
    print(f"[sd35:eval:{a.src}] " + "; ".join(f"{k} {name(v)}" for k, v in arms.items()), flush=True)
    for x in S92.eval_items(a):
        o = out / f"{x['id']}.npz"
        if o.exists():
            continue
        t0 = time.perf_counter(); img, key, word, cls = S92.eval_image(a.src, x, Wm)
        res = compute(pipe, rec, img, key, word, U, fits)
        nm = list(arms); arr = np.stack([res[name(arms[n])][0].float().cpu().numpy() for n in nm] +
                                        [res[name(arms[n])][1].float().cpu().numpy() for n in nm]).reshape(-1, 64, 64)
        assert np.isfinite(arr).all()
        extra = {"cls": cls}
        if dom == "real":
            extra["area"] = float(x["area"])
        else:
            z = np.load(x["gen"]); extra.update(truth=z["truth"], image=z["image"], half=z["half"], wi=z["wi"])
        tmp = o.with_name(o.stem + ".tmp.npz")
        np.savez(tmp, maps=arr.astype(np.float16), names=np.array([f"{n}|seed" for n in nm] + [f"{n}|R2" for n in nm]), **extra)
        os.replace(tmp, o)
        print(f"[sd35:eval:{a.src}] {x['id']} {cls} {time.perf_counter() - t0:.1f}s", flush=True)


# ---------------------------------------------------------------- report
def report(a):
    """SD 3.5 ungated / gated vs SD 1.5 NEGATE (run 94 adopted settings and paper settings, run 94 capture) and NERVE,
    on the same items."""
    import jc_eval43 as E
    import jc_score44 as S44
    from jc_ladder70 import Set
    from jc_real44 import WORK as W44, VOC20
    D30, H30 = S93.split30(); THRG = [round(float(v), 3) for v in S44.THR]; c4 = choice(4)
    thr = {"none": c4.get("thr_none", 0.55), "gate": c4.get("thr", 0.55)}
    sets = [("real", "voc", "PASCAL VOC"), ("real", "context", "PASCAL Context"), ("real", "coco", "COCO-Object"),
            ("gen", "voc", "VOC-Sim"), ("gen", "coco", "COCO-Cap")]
    D = {}
    for dom, s, nm in sets:
        d35 = W / "eval" / f"scores_{dom}_{s}"; d15 = W94 / "sd15" / "eval" / f"scores_{dom}_{s}"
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
            V["sd35:none"].append(z["none|R2|g"][THRG.index(thr["none"])]); V["sd35:gate"].append(z["gate|R2|g"][THRG.index(thr["gate"])])
            V["sd15:new"].append(z15["new-g|R2|g"][THRG.index(0.55)]); V["sd15:paper"].append(z15["old-g|R2|g"][THRG.index(0.55)])
            V["sd15:none"].append(z15["new-n|R2|g"][THRG.index(0.55)]); V["nerve"].append(np.load(nb)["nerve|own"])
        if not cls:
            continue
        cls, grp = np.array(cls), np.array(grp); V = {k: np.stack(v) for k, v in V.items()}
        subs = [(nm, np.ones(len(cls), bool))]
        if nm == "COCO-Object":
            subs += [("COCO, 30 held-out classes", np.isin(cls, H30))]
        for lab, sel in subs:
            D[lab] = (Set(cls[sel], grp[sel], a.boot, seed=SEED), {k: v[sel] for k, v in V.items()}, int(sel.sum()), len(fs))
    rows = [("SD 3.5 Medium, no gate", "sd35:none"), ("SD 3.5 Medium, NEGATE", "sd35:gate"), ("SD 1.5, no gate (adopted settings)", "sd15:none"),
            ("SD 1.5, NEGATE (adopted, protocol 144)", "sd15:new"), ("SD 1.5, NEGATE (paper settings)", "sd15:paper"), ("NERVE (as released)", "nerve")]
    L = ["# Run 95: NEGATE on SD 3.5 Medium (`PLAN.md`)\n",
         f"Chosen settings: `{c4['name']}`; threshold no gate {thr['none']:g}, gated {thr['gate']:g}. SD 1.5 rows from run 94's capture "
         "(threshold 0.55); NERVE from runs 43 / 44. Same items in every row; class-macro mIoU; paired photo / image bootstrap "
         f"({a.boot}).\n", "| | " + " | ".join(f"{k} ({v[2]})" for k, v in D.items()) + " |", "|---|" + "---:|" * len(D)]
    for lab, k in rows:
        L.append(f"| {lab} | " + " | ".join(f"{S.miou(V[k]):.3f}" for S, V, _, _ in D.values()) + " |")
    L += ["\n## Differences [95%]\n", "| | " + " | ".join(D) + " |", "|---|" + "---|" * len(D)]
    comps = (("SD 3.5 gate gain (NEGATE − no gate)", "sd35:gate", "sd35:none"), ("SD 3.5 NEGATE − SD 1.5 NEGATE (adopted)", "sd35:gate", "sd15:new"),
             ("SD 3.5 no gate − SD 1.5 no gate", "sd35:none", "sd15:none"), ("SD 3.5 NEGATE − NERVE", "sd35:gate", "nerve"),
             ("SD 3.5 no gate − NERVE", "sd35:none", "nerve"))
    for lab, x, y in comps:
        c = []
        for S, V, _, _ in D.values():
            d = S.boot(V[x]) - S.boot(V[y]); c.append(f"{S.miou(V[x]) - S.miou(V[y]):+.3f} [{np.nanpercentile(d, 2.5):+.3f}, {np.nanpercentile(d, 97.5):+.3f}]")
        L.append(f"| {lab} | " + " | ".join(c) + " |")
    real = [k for k in ("PASCAL VOC", "PASCAL Context", "COCO-Object") if k in D]
    if len(real) == 3:
        for lab, x, y in (("Primary: SD 3.5 NEGATE − SD 1.5 NEGATE (adopted)", "sd35:gate", "sd15:new"),
                          ("Secondary: SD 3.5 gate gain", "sd35:gate", "sd35:none")):
            pt = np.mean([D[k][0].miou(D[k][1][x]) - D[k][0].miou(D[k][1][y]) for k in real])
            bd = np.mean([D[k][0].boot(D[k][1][x]) - D[k][0].boot(D[k][1][y]) for k in real], 0)
            lo, hi = np.nanpercentile(bd, 2.5), np.nanpercentile(bd, 97.5)
            L.append(f"\n**{lab}, mean over the three real sets = {pt:+.3f} [{lo:+.3f}, {hi:+.3f}] → {'PASSED' if lo > 0 else 'FAILED'}** (lower bound must be > 0)\n")
    txt = "\n".join(L) + "\n"; print(txt); OUT.mkdir(parents=True, exist_ok=True); (OUT / f"result{a.tag}.md").write_text(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    for c in ("emb", "dev", "score", "select", "prof", "fit", "eval", "report"):
        p = sp.add_parser(c); p.add_argument("--stage", type=int, default=1); p.add_argument("--blocks", default=",".join(map(str, GCAND)))
        p.add_argument("--src", choices=["voc", "context", "coco", "gvoc", "gcoco"], default="voc")
        p.add_argument("--shard", type=int, default=0); p.add_argument("--num-shards", type=int, default=1)
        p.add_argument("--limit", type=int, default=0); p.add_argument("--workers", type=int, default=16)
        p.add_argument("--boot", type=int, default=2000); p.add_argument("--tag", default="")
        p.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    {"emb": emb, "dev": dev, "score": score, "select": select, "prof": prof, "fit": fit, "eval": eval_, "report": report}[a.cmd](a)
