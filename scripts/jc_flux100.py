#!/usr/bin/env python3
"""Run 100 part B (runs/100_classes_given/PLAN.md): our pipeline on FLUX.1-dev, no gate, in the scaling paper's setting.

Pipeline (as SD 1.5's, ported): one pass per class word with the prompt "A photograph of a {word}" on the photo
(1024 x 1024 -> 64 x 64 image tokens, the same grid as SD 1.5's walk); seed = the word's text-to-image attention,
averaged over heads and a block group; walk graph = image-to-image attention (or attention-output cosine) of a block
group; R2 re-seeding walk (alpha 0.8, re-seed 0.55, SD 1.5's adopted values); guided filter; threshold 0.55.

emb    (GPU) prompt embeddings of every word needed (text encoders only)              -> <W>/emb.pt
dev    (GPU) --stage 1|2 --shard --num-shards   R2 maps of every arm on dev (dev94[::2]) -> <W>/s<k>/maps/<id>.npz
score  (CPU) --stage   counts at the threshold grid (run 92 scorer)                   -> <W>/s<k>/scores/
select (CPU) --stage   rule of PLAN.md                         -> <W>/choice<k>.json, runs/100_classes_given/flux_stage<k>.md
cap    (GPU) --src voc|context|coco --shard --num-shards   chosen arm on every item of the eval photos -> <W>/cap_<s>/
sem    (CPU) --src  per photo semantic counts (run 100 part A combination)           -> <W>/sem_<s>/
report (CPU)                                                                          -> runs/100_classes_given/result_flux.md
"""
from __future__ import annotations

import argparse, json, math, os, random, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import jc_r100 as A                                                       # noqa: E402

CACHE = Path("/home/shafa/sg_comp")
W = Path(os.environ.get("FX100_WORK", str(CACHE / "jc_flux100")))
OUT = ROOT / os.environ.get("FX100_OUT", "runs/100_classes_given")
W94 = CACHE / "jc_sd94"
REPO = "black-forest-labs/FLUX.1-dev"
PX, GRID, NH, TXT = 1024, 64, 24, 512
GUIDANCE = 3.5
ALPHA, RESEED = 0.8, 0.55
SIGMAS = (0.15, 0.3, 0.5)
TYPS = ("tn", "jt")                       # text-only softmax / joint softmax (text + image keys)
BG = {"d0-9": [f"d{i}" for i in range(10)], "d10-18": [f"d{i}" for i in range(10, 19)],
      "s0-18": [f"s{i}" for i in range(19)], "s19-37": [f"s{i}" for i in range(19, 38)],
      "d0-18": [f"d{i}" for i in range(19)], "all": [f"d{i}" for i in range(19)] + [f"s{i}" for i in range(38)]}
SEEDB = ("d0-9", "d10-18", "s0-18", "s19-37", "d0-18", "all")
GRAPHB = ("d0-9", "d10-18", "s0-18", "s19-37")
GTAUS = (0.4, 0.8)
INC_G = dict(gs="jq", gb="d0-18", tau=0.8)          # stage 1 graph (fixed)
MARGIN, GUARD = 0.005, 0.010
EVAL_N = {"voc": 0, "context": 1000, "coco": 1000}  # photos (0 = all)
SEED = 100


def name(x):
    return f"s{x['sigma']:g}|{x['typ']}|{x['sb']}|{x['gs']}.{x['gb']}|tau{x['tau']:g}"


def arms_for(stage):
    if stage == 1:
        return [dict(sigma=s, typ=t, sb=b, **INC_G) for s in SIGMAS for t in TYPS for b in SEEDB]
    c = choice(1)["arm"]; base = {k: c[k] for k in ("sigma", "typ", "sb")}
    return [dict(base, **INC_G)] + [dict(base, gs=g, gb=b, tau=tau) for g in ("jq", "of") for b in GRAPHB for tau in GTAUS]


def choice(k):
    return json.loads((W / f"choice{k}.json").read_text())


# ---------------------------------------------------------------- model
class Rec:
    def __init__(self):
        self.on = False; self.widx = None; self.keep = set(); self.seed = {}; self.d = {}

    def clear(self):
        self.seed = {}; self.d = {}


def make_proc(rec, bname):
    import torch
    import torch.nn.functional as F
    from diffusers.models.transformers.transformer_flux import _get_qkv_projections, apply_rotary_emb, dispatch_attention_fn

    def proc(attn, hidden_states, encoder_hidden_states=None, attention_mask=None, image_rotary_emb=None):
        q, k, v, eq, ek, ev = _get_qkv_projections(attn, hidden_states, encoder_hidden_states)
        q, k, v = (t.unflatten(-1, (attn.heads, -1)) for t in (q, k, v))
        q, k = attn.norm_q(q), attn.norm_k(k)
        if attn.added_kv_proj_dim is not None:
            eq, ek, ev = (t.unflatten(-1, (attn.heads, -1)) for t in (eq, ek, ev))
            eq, ek = attn.norm_added_q(eq), attn.norm_added_k(ek)
            q, k, v = torch.cat([eq, q], 1), torch.cat([ek, k], 1), torch.cat([ev, v], 1)
        if image_rotary_emb is not None:
            q = apply_rotary_emb(q, image_rotary_emb, sequence_dim=1); k = apply_rotary_emb(k, image_rotary_emb, sequence_dim=1)
        out = dispatch_attention_fn(q, k, v, attn_mask=attention_mask)
        if rec.on:
            with torch.no_grad():
                D = q.shape[-1]; qi = q[0, TXT:].transpose(0, 1).float()            # [H, N, D]
                kt = k[0, :TXT].transpose(0, 1).float(); ki = k[0, TXT:].transpose(0, 1).float()
                st = torch.bmm(qi, kt.transpose(1, 2)) / math.sqrt(D)                 # [H, N, 512]
                w = rec.widx
                tn = torch.softmax(st, -1)[..., w].sum(-1).mean(0)                    # [N]
                lse = torch.logsumexp(torch.cat([st, torch.bmm(qi, ki.transpose(1, 2)) / math.sqrt(D)], -1), -1)
                jt = torch.exp(st[..., w] - lse[..., None]).sum(-1).mean(0)
                rec.seed[bname] = {"tn": tn, "jt": jt}
                if bname in rec.keep:
                    rec.d[bname] = {"q": qi.to(torch.bfloat16), "k": ki.to(torch.bfloat16),
                                    "o": out[0, TXT:].transpose(0, 1).to(torch.bfloat16)}       # [H, N, D]
                del st
        out = out.flatten(2, 3).to(q.dtype)
        if encoder_hidden_states is not None:
            e, h = out.split_with_sizes([encoder_hidden_states.shape[1], out.shape[1] - encoder_hidden_states.shape[1]], dim=1)
            return attn.to_out[1](attn.to_out[0](h)), attn.to_add_out(e)
        return out
    return proc


def load(text_only=False):
    import torch
    from diffusers import FluxPipeline
    kw = dict(transformer=None, vae=None) if text_only else dict(text_encoder=None, text_encoder_2=None, tokenizer=None)
    pipe = FluxPipeline.from_pretrained(REPO, torch_dtype=torch.bfloat16, **kw).to("cuda")
    if text_only:
        return pipe, None
    from transformers import T5TokenizerFast
    pipe.tok2 = T5TokenizerFast.from_pretrained(REPO, subfolder="tokenizer_2")
    rec = Rec(); tr = pipe.transformer
    assert len(tr.transformer_blocks) == 19 and len(tr.single_transformer_blocks) == 38
    for i, b in enumerate(tr.transformer_blocks):
        b.attn.set_processor(make_proc(rec, f"d{i}"))
    for i, b in enumerate(tr.single_transformer_blocks):
        b.attn.set_processor(make_proc(rec, f"s{i}"))
    return pipe, rec


def word_index(tok, word):
    ids = tok(f"A photograph of a {word}", padding="max_length", max_length=TXT, truncation=True)["input_ids"]
    w = tok(word, add_special_tokens=False)["input_ids"]
    for i in range(len(ids) - len(w) + 1):
        if ids[i:i + len(w)] == w:
            return list(range(i, i + len(w)))
    w2 = tok(f"a {word}", add_special_tokens=False)["input_ids"][1:]
    for i in range(len(ids) - len(w2) + 1):
        if ids[i:i + len(w2)] == w2:
            return list(range(i, i + len(w2)))
    raise AssertionError((word, ids[:20], w))


_EMB = None


def emb(word):
    global _EMB
    if _EMB is None:
        import torch
        _EMB = torch.load(W / "emb.pt", weights_only=False)
    return _EMB[word]


def forward(pipe, rec, img, word, sigma, keep):
    """one pass; records seeds of every block and q/k/o of the `keep` blocks."""
    import torch
    import torch.nn.functional as F
    pe, pp = (t.cuda() for t in emb(word)); rec.clear(); rec.keep = set(keep)
    rec.widx = torch.tensor(word_index(pipe.tok2, word), device="cuda")
    x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)[None].float().cuda() / 127.5 - 1
    x = F.interpolate(x, size=(PX, PX), mode="bicubic", align_corners=False).clamp(-1, 1).to(torch.bfloat16)
    vae = pipe.vae
    with torch.no_grad():
        z = (vae.encode(x).latent_dist.mean - vae.config.shift_factor) * vae.config.scaling_factor
        B, C, H, Wd = z.shape
        z = pipe._pack_latents(z, B, C, H, Wd)
        ids = pipe._prepare_latent_image_ids(B, H // 2, Wd // 2, "cuda", torch.bfloat16)
        g = torch.Generator("cuda").manual_seed(SEED); e = torch.randn(z.shape, generator=g, device="cuda", dtype=z.dtype)
        zt = (1 - sigma) * z + sigma * e
        tids = torch.zeros(TXT, 3, device="cuda", dtype=torch.bfloat16)
        rec.on = True
        pipe.transformer(hidden_states=zt, timestep=torch.full((1,), sigma, device="cuda", dtype=torch.bfloat16),
                         guidance=torch.full((1,), GUIDANCE, device="cuda", dtype=torch.float32), pooled_projections=pp,
                         encoder_hidden_states=pe, txt_ids=tids, img_ids=ids, return_dict=False)
        rec.on = False
    assert z.shape[1] == GRID * GRID, z.shape


def build_graph(rec, gs, gb, tau):
    import torch
    import torch.nn.functional as F
    G = 0
    for b in BG[gb]:
        d = rec.d[b]
        if gs == "jq":
            q, k = d["q"].float(), d["k"].float()
            G = G + torch.softmax(torch.bmm(q, k.transpose(1, 2)) / (tau * math.sqrt(q.shape[-1])), -1)
        else:
            u = F.normalize(d["o"].float(), dim=-1)
            G = G + torch.softmax(torch.bmm(u, u.transpose(1, 2)) / (0.1 * tau), -1)
    return G / len(BG[gb])


def r2(G, S):
    import jc_sd92 as S92
    r = S92.mm(S92.walk(G, S, ALPHA))
    for _ in range(2):
        r = S92.mm(S92.walk(G, np_max(S, (r >= RESEED).float()), ALPHA))
    return r


def np_max(a, b):
    import torch
    return torch.maximum(a, b)


def compute(pipe, rec, img, word, arms):
    """-> {name: (seed [4096], R2 [4096])}"""
    import torch
    import jc_sd92 as S92
    out = {}
    for sigma in sorted({x["sigma"] for x in arms}):
        As = [x for x in arms if x["sigma"] == sigma]
        for gb in sorted({x["gb"] for x in As}):
            Ag = [x for x in As if x["gb"] == gb]
            forward(pipe, rec, img, word, sigma, BG[gb])
            seeds = {}
            for x in Ag:
                kk = (x["typ"], x["sb"])
                if kk not in seeds:
                    seeds[kk] = S92.mm(torch.stack([S92.mm(rec.seed[b][x["typ"]]) for b in BG[x["sb"]]]).mean(0))
            for gs, tau in sorted({(x["gs"], x["tau"]) for x in Ag}):
                At = [x for x in Ag if (x["gs"], x["tau"]) == (gs, tau)]
                G = build_graph(rec, gs, gb, tau)
                Sd = torch.stack([seeds[(x["typ"], x["sb"])] for x in At])
                R = r2(G, Sd); del G
                for i, x in enumerate(At):
                    out[name(x)] = (Sd[i], R[i])
            rec.clear()
    torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------- items and words
def dev_items():
    return json.loads((W94 / "dev94" / "items.json").read_text())[::2]


def eval_photos(s):
    by = A.photos(s); keys = sorted(by)
    n = EVAL_N[s]
    if n:
        random.Random(SEED + len(s)).shuffle(keys); keys = sorted(keys[:n])
    return {k: by[k] for k in keys}


def key_word(col, nm, Wm):
    import jc_ours44 as O44
    return O44.keyword({"coco60d": "coco"}.get(col, col), nm, Wm)


def all_words():
    import jc_realvoc as R
    Wm = R.word_map(); ws = {key_word(x["col"], x["name"], Wm)[1] for x in dev_items()}
    for s in A.SETS:
        for its in eval_photos(s).values():
            for x in its:
                ws.add(key_word(s, x["cls"], Wm)[1])
    return sorted(ws)


def emb_(a):
    import torch
    pipe, _ = load(text_only=True); out = {}
    for w in all_words():
        with torch.no_grad():
            pe, pp, _ = pipe.encode_prompt(f"A photograph of a {w}", prompt_2=None, device="cuda", max_sequence_length=TXT)
        out[w] = (pe.cpu(), pp.cpu())
    torch.save(out, W / "emb.pt"); print(f"[flux100:emb] {len(out)} words", flush=True)


# ---------------------------------------------------------------- dev
def dev(a):
    from PIL import Image
    import jc_realvoc as R
    arms = arms_for(a.stage); Wm = R.word_map(); pipe, rec = load()
    od = W / f"s{a.stage}" / "maps"; od.mkdir(parents=True, exist_ok=True)
    X = dev_items()[a.shard::a.num_shards][: a.limit or None]
    print(f"[flux100:dev{a.stage}] {len(arms)} arms, {len(X)} items", flush=True)
    for x in X:
        o = od / f"{x['id']}.npz"
        if o.exists():
            continue
        t0 = time.perf_counter(); key, word = key_word(x["col"], x["name"], Wm)
        img = np.asarray(Image.open(ROOT / x["path"]).convert("RGB"))
        res = compute(pipe, rec, img, word, arms)
        d = {k: v[1].reshape(GRID, GRID).float().cpu().numpy().astype(np.float16) for k, v in res.items()}
        assert all(np.isfinite(v).all() for v in d.values()) and len(d) == len(arms)
        tmp = o.with_name(o.stem + ".tmp.npz"); np.savez(tmp, **d); os.replace(tmp, o)
        print(f"[flux100:dev{a.stage}] {x['id']} {x['name']} ({word}) {time.perf_counter() - t0:.1f}s", flush=True)


def score(a):
    from multiprocessing import get_context
    import jc_sd92 as S92
    X = {x["id"]: x for x in dev_items()}; sd = W / f"s{a.stage}"; od = sd / "scores"; od.mkdir(parents=True, exist_ok=True)
    jobs = [(str(f), str(ROOT / X[f.stem]["path"]), str(W94 / "dev94" / "masks" / f.name), str(od / f.name))
            for f in sorted((sd / "maps").glob("*.npz")) if ".tmp" not in f.name]
    with get_context("fork").Pool(a.workers) as p:
        for i, _ in enumerate(p.imap_unordered(S92._score_one, jobs, chunksize=4)):
            if i % 200 == 0:
                print(f"scored {i + 1} / {len(jobs)}", flush=True)


def select(a):
    import jc_sd94 as S94
    X = dev_items(); per = {}
    for f in sorted((W / f"s{a.stage}" / "scores").glob("*.npz")):
        if ".tmp" not in f.name:
            z = np.load(f); per[f.stem] = {str(k): c for k, c in zip(z["keys"], z["c"])}
    it = [x for x in X if x["id"] in per]; keys = sorted(set.intersection(*[set(per[x["id"]]) for x in it]))
    C = {k: np.stack([per[x["id"]][k] for x in it]) for k in keys}; E = S94.Cols(it, a.boot); I55 = S94.I55
    arms = arms_for(a.stage); arm_of = {name(x): x for x in arms}; assert set(arm_of) == set(C)
    sc = {k: E.score(v[:, I55]) for k, v in C.items()}; cl = {k: E.cols(v[:, I55]) for k, v in C.items()}
    best = max(sc, key=lambda k: sc[k])
    if a.stage == 1:
        win, rule = best, "stage 1 picks the best arm (no incumbent: first port)"
    else:
        ki = name(arms[0]); bi = E.boot(C[ki][:, I55])
        lb = {k: float(np.percentile(E.boot(C[k][:, I55]) - bi, 2.5)) for k in C}
        ok = {k for k in C if k != ki and sc[k] >= sc[ki] + MARGIN and lb[k] > 0 and all(cl[k][c] >= cl[ki][c] - GUARD for c in cl[ki])}
        win = max(ok, key=lambda k: sc[k]) if ok else ki
        rule = f"incumbent `{ki}` {sc[ki]:.4f}; replaced only if ≥ +{MARGIN}, bootstrap LB > 0, no column down > {GUARD}"
    res = {"arm": arm_of[win], "name": win, "score": sc[win], "items": len(it)}
    (W / f"choice{a.stage}.json").write_text(json.dumps(res, indent=1))
    L = [f"# Run 100 Flux stage {a.stage}: {'noise level x seed type x seed blocks' if a.stage == 1 else 'walk graph source x blocks x temperature'}\n",
         f"dev = dev94[::2], {len(it)} items; guided filter; class-macro mIoU at 0.55, mean of the columns. {rule}. "
         f"**Chosen `{win}` {sc[win]:.4f}.**\n", "| Arm | Score | " + " | ".join(E.S) + " |", "|---|---:|" + "---:|" * len(E.S)]
    for k in sorted(sc, key=lambda k: -sc[k]):
        L.append(f"| `{k}` | {sc[k]:.4f} | " + " | ".join(f"{cl[k][c]:.4f}" for c in E.S) + " |")
    txt = "\n".join(L) + "\n"; print(txt); OUT.mkdir(parents=True, exist_ok=True); (OUT / f"flux_stage{a.stage}.md").write_text(txt)


# ---------------------------------------------------------------- eval (classes-given setting)
def cap(a):
    from PIL import Image
    import jc_ours44 as O44
    import jc_realvoc as R
    import jc_sd92 as S92
    arm = choice(2)["arm"]; Wm = R.word_map(); pipe, rec = load()
    od = W / f"cap_{a.src}"; od.mkdir(parents=True, exist_ok=True)
    X = [x for its in eval_photos(a.src).values() for x in its][a.shard::a.num_shards][: a.limit or None]
    print(f"[flux100:cap:{a.src}] {name(arm)}; {len(X)} items", flush=True)
    for x in X:
        o = od / f"{x['id']}.npz"
        if o.exists():
            continue
        t0 = time.perf_counter()
        img, key, word, cls = S92.eval_image(a.src, x, Wm)
        r = compute(pipe, rec, img, word, [arm])[name(arm)]
        arr = np.stack([r[0].float().cpu().numpy(), r[1].float().cpu().numpy()]).reshape(2, GRID, GRID)
        assert np.isfinite(arr).all()
        tmp = o.with_name(o.stem + ".tmp.npz")
        np.savez(tmp, maps=arr.astype(np.float16), names=np.array(["flux|seed", "flux|R2"]), cls=cls)
        os.replace(tmp, o)
        print(f"[flux100:cap:{a.src}] {x['id']} {cls} ({word}) {time.perf_counter() - t0:.1f}s", flush=True)


def sem(a):
    from multiprocessing import get_context
    by = eval_photos(a.src); od = W / f"sem_{a.src}"; od.mkdir(parents=True, exist_ok=True)
    by = {k: [dict(x, f=str(W / f"cap_{a.src}" / f"{x['id']}.npz")) for x in v] for k, v in by.items()}
    if a.limit:
        by = {k: v for k, v in by.items() if all(Path(x["f"]).exists() for x in v)}
    jobs = [(a.src, img, its, str(od / f"{img}.npz")) for img, its in sorted(by.items())][: a.limit or None]
    A.ARMS = ("flux|R2",)
    with get_context("fork").Pool(a.workers) as p:
        for i, _ in enumerate(p.imap_unordered(A._score_photo, jobs, chunksize=4)):
            if i % 500 == 0:
                print(f"[flux100:sem:{a.src}] {i + 1} / {len(jobs)}", flush=True)


def report(a):
    rng = np.random.default_rng(SEED); names = {"voc": "PASCAL VOC", "context": "PASCAL Context", "coco": "COCO-Object"}
    I55 = A.I55; R = {}
    for s in A.SETS:
        fs = sorted(f for f in (W / f"sem_{s}").glob("*.npz") if ".tmp" not in f.name) if (W / f"sem_{s}").exists() else []
        fs = [f for f in fs if (A.W / "sd15" / f"sem_{s}" / f.name).exists()]
        if not fs:
            continue
        Zf = np.stack([np.load(f)["c"][0] for f in fs])                                    # [P, thr, K+1, 2]
        Zs = np.stack([np.load(A.W / "sd15" / f"sem_{s}" / f.name)["c"] for f in fs])      # [P, 2 arms, thr, K+1, 2]
        Z = np.concatenate([Zs, Zf[:, None]], 1)                                            # arms: sd15-n, sd15-g, flux
        idx = [rng.integers(0, len(Z), len(Z)) for _ in range(a.boot)]
        R[s] = dict(n=len(fs), m=A.miou(Z.sum(0)), B=np.stack([A.miou(Z[i].sum(0)) for i in idx]),
                    fg=A.miou(Z.sum(0), True))
    rows = ("SD 1.5, no gate", "SD 1.5, NEGATE", "Flux, no gate")
    L = ["# Run 100, part B: Flux vs SD 1.5 in the scaling paper's setting (`PLAN.md`)\n",
         f"Flux arm `{choice(2)['name']}`. Same photos for every row (VOC all, Context and COCO-Object 1,000 random photos "
         "each); every present class given; per-pixel argmax, background below the threshold; semantic mIoU incl. background, "
         f"void excluded; photo bootstrap ({a.boot}).\n",
         "| | " + " | ".join(f"{names[s]} ({R[s]['n']})" for s in R) + " |", "|---|" + "---:|" * len(R)]
    for ai, lab in enumerate(rows):
        L.append(f"| {lab}, 0.55 | " + " | ".join(f"{100 * R[s]['m'][ai, I55]:.1f}" for s in R) + " |")
        L.append(f"| {lab}, best threshold (uses labels) | " + " | ".join(
            f"{100 * R[s]['m'][ai].max():.1f} ({A.THRS[int(R[s]['m'][ai].argmax())]:g})" for s in R) + " |")
    for k, v in A.GOCA.items():
        L.append(f"| GoCA {k} (their paper and protocol) | " + " | ".join(f"{x:.1f}" for x, s in zip(v, A.SETS) if s in R) + " |")

    def diff(x, y, lab):
        d = {s: 100 * (R[s]["m"][x, I55] - R[s]["m"][y, I55]) for s in R}
        bd = np.stack([100 * (R[s]["B"][:, x, I55] - R[s]["B"][:, y, I55]) for s in R]).mean(0)
        lo, hi = np.percentile(bd, [2.5, 97.5])
        return (f"| {lab} | " + " | ".join(f"{d[s]:+.1f}" for s in R) + f" | {np.mean(list(d.values())):+.1f} [{lo:+.1f}, {hi:+.1f}] |", lo)
    L += ["\n## Differences at 0.55 (mIoU points)\n", "| | " + " | ".join(names[s] for s in R) + " | Mean [95%] |", "|---|" + "---:|" * (len(R) + 1)]
    p, lo_p = diff(2, 0, "Flux − SD 1.5, both no gate (primary)"); s2, lo_s = diff(2, 1, "Flux no gate − SD 1.5 NEGATE (secondary)")
    L += [p, s2, diff(1, 0, "SD 1.5 NEGATE − no gate")[0]]
    L += [f"\n**Primary: {'PASSED' if lo_p > 0 else 'FAILED'}** (lower bound must be > 0). "
          f"**Secondary: {'PASSED' if lo_s > 0 else 'FAILED'}.**\n"]
    txt = "\n".join(L) + "\n"; print(txt); OUT.mkdir(parents=True, exist_ok=True); (OUT / "result_flux.md").write_text(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("emb", "dev", "score", "select", "cap", "sem", "report"))
    ap.add_argument("--stage", type=int, default=1); ap.add_argument("--src", choices=A.SETS)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args(); W.mkdir(parents=True, exist_ok=True)
    {"emb": emb_, "dev": dev, "score": score, "select": select, "cap": cap, "sem": sem, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
