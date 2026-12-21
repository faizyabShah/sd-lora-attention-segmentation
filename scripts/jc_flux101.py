#!/usr/bin/env python3
"""Run 101 (runs/101_flux_gate/PLAN.md): NEGATE's gate on FLUX.1-dev, in the classes-given (GoCA) setting of run 100.

Ungated pipeline = run 100 part B's chosen arm (choice2 of /home/shafa/sg_comp/jc_flux100), unchanged.
Gate = paper 2's MK4 (K = 4 nearest negative centroid, jc_sd93.g_multi) on the image queries of a group of gate blocks
(after qk-norm, before the rotary embedding; unit concat over the 24 heads, raw or head-normalised), averaged over the
group, multiplying the min-maxed seed (seed-level, as SDXL run 79 / SD 3.5 run 95), then min-max and the same R2 walk.
Profiles: run 90's 2260 COCO train2017 profile photos; one pass per word on the photo (own word + up to 8 absent words,
seeded sample, as run 95); the top 5% (own) / 1% (absent) image tokens of that word's per-block text-only map.

emb    (GPU) embeddings of every profile word not in run 100's emb.pt          -> <W>/emb.pt
prof   (GPU) --shard --num-shards                                               -> <W>/prof/<img>.npz
fit    (GPU) --blocks d3,...   MK4 per block x feature x {N, F}                 -> <W>/fit/<b>.pt
dev    (GPU) --stage 3|4 --shard --num-shards   R2 maps of every arm on dev94[::2] -> <W>/s<k>/maps/
score  (CPU) --stage ; select (CPU) --stage                                     -> <W>/choice<k>.json, <OUT>/stage<k>.md
cap    (GPU) --src --shard --num-shards   ungated + chosen gated arm, one pass per item -> <W>/cap_<s>/
sem    (CPU) --src   semantic counts (run 100) + per-item counts (usual scoring) -> <W>/sem_<s>/, <W>/usual_<s>/
report (CPU)                                                                    -> <OUT>/result.md
"""
from __future__ import annotations

import argparse, json, os, random, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import jc_r100 as A                                                       # noqa: E402
import jc_flux100 as B                                                    # noqa: E402

CACHE = Path("/home/shafa/sg_comp")
W = Path(os.environ.get("FX101_WORK", str(CACHE / "jc_flux101")))
OUT = ROOT / os.environ.get("FX101_OUT", "runs/101_flux_gate")
W100 = CACHE / "jc_flux100"                     # run 100 part B (chosen ungated arm, its capture, its embeddings)
GC = ("d3", "d8", "d13", "d18", "s9", "s28")    # gate candidate blocks (profiles stored only for these)
GATEB = {"dA": ("d3", "d8"), "dB": ("d13", "d18"), "s": ("s9", "s28"), "d": ("d3", "d8", "d13", "d18"), "all": GC}
FEATS = ("raw", "head")
FITS = ("N", "F")
GAINS = (2, 4, 8)
GAMMAS = (0.5, 1, 2)
KPOS, KNEG, NEGCAP = 0.05, 0.01, 8
MARGIN, GUARD = 0.005, 0.010
SEED = 101


def base_arm():
    return json.loads((W100 / "choice2.json").read_text())["arm"]


def name(x):
    g = "none" if x["src"] == "none" else f"{x['src']}.{x['feat']}.{x['fit']}.k{x['gain']:g}.g{x['gamma']:g}"
    return B.name(x) + "|" + g


def choice(k):
    return json.loads((W / f"choice{k}.json").read_text())


def arms_for(stage):
    """-> [(arm, eligible)]; stage 3 = gate source x feature x filter (gain 4, gamma 1); stage 4 = gain x gamma."""
    b = dict(base_arm(), src="none", feat="-", fit="-", gain=0, gamma=0)
    if stage == 3:
        A_ = [(b, False)] + [(dict(b, src=s, feat=f, fit=fi, gain=4, gamma=1), True) for s in GATEB for f in FEATS for fi in FITS]
    else:
        c = choice(3)["arm"]
        A_ = [(b, False), (c, True)] + [(dict(c, gain=k, gamma=g), True) for k in GAINS for g in GAMMAS]
    U = {}
    for x, e in A_:
        U.setdefault(name(x), (x, e))
    return list(U.values())


# ---------------------------------------------------------------- model (run 100's processor + gate queries)
class Rec(B.Rec):
    def __init__(self):
        super().__init__(); self.gq = set(); self.g = {}

    def clear(self):
        super().clear(); self.g = {}


def make_proc(rec, bname):
    import math
    import torch
    import torch.nn.functional as F
    from diffusers.models.transformers.transformer_flux import _get_qkv_projections, apply_rotary_emb, dispatch_attention_fn
    TXT = B.TXT

    def proc(attn, hidden_states, encoder_hidden_states=None, attention_mask=None, image_rotary_emb=None):
        q, k, v, eq, ek, ev = _get_qkv_projections(attn, hidden_states, encoder_hidden_states)
        q, k, v = (t.unflatten(-1, (attn.heads, -1)) for t in (q, k, v))
        q, k = attn.norm_q(q), attn.norm_k(k)
        if attn.added_kv_proj_dim is not None:
            eq, ek, ev = (t.unflatten(-1, (attn.heads, -1)) for t in (eq, ek, ev))
            eq, ek = attn.norm_added_q(eq), attn.norm_added_k(ek)
            q, k, v = torch.cat([eq, q], 1), torch.cat([ek, k], 1), torch.cat([ev, v], 1)
        if rec.on and bname in rec.gq:                                         # gate features: before RoPE
            with torch.no_grad():
                qp = q[0, TXT:].float(); N = qp.shape[0]
                rec.g[bname] = F.normalize(qp.reshape(N, -1), dim=-1)          # [N, H * D] unit concat
        if image_rotary_emb is not None:
            q = apply_rotary_emb(q, image_rotary_emb, sequence_dim=1); k = apply_rotary_emb(k, image_rotary_emb, sequence_dim=1)
        out = dispatch_attention_fn(q, k, v, attn_mask=attention_mask)
        if rec.on:
            with torch.no_grad():
                D = q.shape[-1]; qi = q[0, TXT:].transpose(0, 1).float()
                kt = k[0, :TXT].transpose(0, 1).float(); ki = k[0, TXT:].transpose(0, 1).float()
                st = torch.bmm(qi, kt.transpose(1, 2)) / math.sqrt(D)
                w = rec.widx
                tn = torch.softmax(st, -1)[..., w].sum(-1).mean(0)
                lse = torch.logsumexp(torch.cat([st, torch.bmm(qi, ki.transpose(1, 2)) / math.sqrt(D)], -1), -1)
                jt = torch.exp(st[..., w] - lse[..., None]).sum(-1).mean(0)
                rec.seed[bname] = {"tn": tn, "jt": jt}
                if bname in rec.keep:
                    rec.d[bname] = {"q": qi.to(torch.bfloat16), "k": ki.to(torch.bfloat16),
                                    "o": out[0, TXT:].transpose(0, 1).to(torch.bfloat16)}
                del st
        out = out.flatten(2, 3).to(q.dtype)
        if encoder_hidden_states is not None:
            e, h = out.split_with_sizes([encoder_hidden_states.shape[1], out.shape[1] - encoder_hidden_states.shape[1]], dim=1)
            return attn.to_out[1](attn.to_out[0](h)), attn.to_add_out(e)
        return out
    return proc


def load():
    import torch
    from diffusers import FluxPipeline
    from transformers import T5TokenizerFast
    pipe = FluxPipeline.from_pretrained(B.REPO, torch_dtype=torch.bfloat16, text_encoder=None, text_encoder_2=None,
                                        tokenizer=None).to("cuda")
    pipe.tok2 = T5TokenizerFast.from_pretrained(B.REPO, subfolder="tokenizer_2")
    rec = Rec(); tr = pipe.transformer
    for i, b in enumerate(tr.transformer_blocks):
        b.attn.set_processor(make_proc(rec, f"d{i}"))
    for i, b in enumerate(tr.single_transformer_blocks):
        b.attn.set_processor(make_proc(rec, f"s{i}"))
    B._EMB = torch.load(W / "emb.pt", weights_only=False)                     # superset of run 100's embeddings
    return pipe, rec


def forward(pipe, rec, img, word, sigma, keep, gq):
    rec.gq = set(gq)
    B.forward(pipe, rec, img, word, sigma, keep)


# ---------------------------------------------------------------- embeddings and profiles
def prof_words():
    import jc_ov42 as O, jc_ours44 as O44
    import jc_realvoc as R
    import jc_sd92 as S92
    Wm = R.word_map(); pw = lambda w: w if w in O44.SYN44 else O.pword(w, Wm)
    J = S92.prof_jobs(argparse.Namespace(smoke=False, shard=0, num_shards=1, limit=0))
    return pw, J


def neg_sample(x):
    neg = sorted(set(x["neg42"] + x["neg44"]))
    return sorted(random.Random(SEED + int(x["img"])).sample(neg, min(NEGCAP, len(neg))))


def emb_(a):
    import torch
    from diffusers import FluxPipeline
    old = torch.load(W100 / "emb.pt", weights_only=False); pw, J = prof_words()
    need = sorted({pw(x["own"]) for x in J} | {pw(v) for x in J for v in neg_sample(x)})
    todo = [w for w in need if w not in old]
    pipe = FluxPipeline.from_pretrained(B.REPO, torch_dtype=torch.bfloat16, transformer=None, vae=None).to("cuda")
    for w in todo:
        with torch.no_grad():
            pe, pp, _ = pipe.encode_prompt(f"A photograph of a {w}", prompt_2=None, device="cuda", max_sequence_length=B.TXT)
        old[w] = (pe.cpu(), pp.cpu())
    torch.save(old, W / "emb.pt"); print(f"[flux101:emb] {len(need)} profile words, {len(todo)} new, {len(old)} total", flush=True)


def prof(a):
    """one pass per word (own word first, then each sampled absent word): top KPOS (own) / KNEG (absent) image tokens of
    the word's text-only map at each gate candidate block -> their gate features (unit concat, float16)."""
    from PIL import Image
    import jc_ov42 as O
    import jc_sd92 as S92
    c = base_arm(); pipe, rec = load(); pw, _ = prof_words(); N = B.GRID * B.GRID
    J = S92.prof_jobs(argparse.Namespace(smoke=False, shard=a.shard, num_shards=a.num_shards, limit=0))
    if a.smoke:                                                         # smoke: photos with the first two dev items' words
        import jc_realvoc as R
        Wm = R.word_map(); ks = {B.key_word(x["col"], x["name"], Wm)[0] for x in B.dev_items()[:2]}
        J = [x for x in J if x["pos42"] in ks or x["pos44"] in ks][:3] + [x for x in J if ks & set(x["neg42"] + x["neg44"])][:3]
    J = J[: a.limit or None]
    out = W / "prof"; out.mkdir(parents=True, exist_ok=True)
    for x in J:
        o = out / f"{x['img']}.npz"
        if o.exists():
            continue
        t0 = time.perf_counter(); neg = neg_sample(x); img = np.asarray(Image.open(O.COCO / x["path"]).convert("RGB")); d = {}
        for j, v in enumerate([None] + neg):
            w = pw(x["own"]) if v is None else pw(v); kk = max(1, round((KPOS if v is None else KNEG) * N))
            forward(pipe, rec, img, w, c["sigma"], (), GC)
            for b in GC:
                idx = rec.seed[b][c["typ"]].topk(kk).indices
                d[f"{'p._own' if v is None else 'n.' + v}.{b}"] = rec.g[b][idx].cpu().numpy().astype(np.float16)
            rec.clear()
        tmp = o.with_name(o.stem + ".tmp.npz"); np.savez(tmp, **d); os.replace(tmp, o)
        print(f"[flux101:prof] {x['img']} own {x['own']} neg {len(neg)} {time.perf_counter() - t0:.1f}s", flush=True)


def fit(a):
    """MK4 (K = 4) per gate block and key; raw / head features; N (all negatives) / F (drop object-like negatives)."""
    import torch
    import torch.nn.functional as F
    import jc_mneg as M
    import jc_sd93 as S93
    _, J = prof_words()
    fs = [W / "prof" / f"{x['img']}.npz" for x in J]
    if a.smoke:                                                         # smoke: the profile photos that exist
        J, fs = zip(*[(x, f) for x, f in zip(J, fs) if f.exists()])
    miss = [f for f in fs if not f.exists()]; assert not miss, f"{len(miss)} profile files missing"
    od = W / "fit"; od.mkdir(parents=True, exist_ok=True); torch.manual_seed(SEED)
    for b in a.blocks.split(","):
        o = od / f"{b}.pt"
        if o.exists():
            continue
        t0 = time.perf_counter(); pos = defaultdict(list); neg = defaultdict(list)
        for x, f in zip(J, fs):
            z = np.load(f)
            for k in z.files:
                kind, v, bb = k.rsplit(".", 2) if k.startswith("n.") else ("p", "_own", k.rsplit(".", 1)[1])
                if bb != b:
                    continue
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
                Pf = u if feat == "raw" else S93.heads_split(u, B.NH)
                Xn = None if un is None else (un if feat == "raw" else S93.heads_split(un, B.NH))
                mo = Pf.mean(0); mon = F.normalize(mo, dim=0)
                for c in FITS:
                    res[(feat, c)]["mo"][(v, b)] = mo.cpu()
                    if Xn is None:
                        continue
                    X = F.normalize(Xn, dim=1)
                    if c == "F":
                        tau = float((F.normalize(Pf, dim=1) @ mon).median()); kk = (X @ mon) < tau
                        X = X[kk] if int(kk.sum()) > 0 else X
                    C4, _, _ = M.cluster(X, 4); res[(feat, c)]["neg"][(v, b)] = C4.cpu()
        tmp = o.with_name(o.stem + ".tmp.pt"); torch.save({"fits": res, "block": b}, tmp); os.replace(tmp, o)
        print(f"[flux101:fit] {b}: {len(pos)} words, {len(neg)} with negatives, {time.perf_counter() - t0:.0f}s", flush=True)


_FITS = None


def fits():
    global _FITS
    if _FITS is None:
        import torch
        P = {(f, c): {"mo": {}, "neg": {}} for f in FEATS for c in FITS}
        for b in GC:
            z = torch.load(W / "fit" / f"{b}.pt", weights_only=False)["fits"]
            for k in P:
                P[k]["mo"].update({kk: v.cuda() for kk, v in z[k]["mo"].items()})
                P[k]["neg"].update({kk: v.cuda() for kk, v in z[k]["neg"].items()})
        _FITS = P
    return _FITS


# ---------------------------------------------------------------- maps
def compute(pipe, rec, img, key, word, arms):
    """-> {name: (seed, R2)} on the 64 x 64 grid; one pass for every arm (all share sigma, seed and walk)."""
    import torch
    import jc_sd92 as S92
    import jc_sd93 as S93
    c = arms[0]; assert all(B.name(x) == B.name(c) for x in arms)
    gq = sorted({b for x in arms if x["src"] != "none" for b in GATEB[x["src"]]})
    forward(pipe, rec, img, word, c["sigma"], B.BG[c["gb"]], gq)
    s0 = S92.mm(torch.stack([S92.mm(rec.seed[b][c["typ"]]) for b in B.BG[c["sb"]]]).mean(0))
    gc, S, miss = {}, [], 0
    for x in arms:
        s = s0
        if x["src"] != "none":
            gk = (x["src"], x["feat"], x["fit"], float(x["gain"]))
            if gk not in gc:
                P = fits()[(x["feat"], x["fit"])]; gs = []
                for b in GATEB[x["src"]]:
                    mo, ng = P["mo"].get((key, b)), P["neg"].get((key, b))
                    if mo is not None and ng is not None:
                        u = rec.g[b] if x["feat"] == "raw" else S93.heads_split(rec.g[b], B.NH)
                        gs.append(S93.g_multi(u, mo, ng, float(x["gain"])))
                gc[gk] = (sum(gs) / len(gs)).clamp(0, 1) if gs else None
            if gc[gk] is not None:
                s = s0 * gc[gk] ** float(x["gamma"])
            else:
                miss += 1
        S.append(S92.mm(s))
    S = torch.stack(S); G = B.build_graph(rec, c["gs"], c["gb"], c["tau"]); R = B.r2(G, S); del G
    rec.clear(); torch.cuda.empty_cache()
    return {name(x): (S[i], R[i]) for i, x in enumerate(arms)}, miss


# ---------------------------------------------------------------- dev
def dev(a):
    from PIL import Image
    import jc_realvoc as R
    AE = arms_for(a.stage); arms = [x for x, _ in AE]; Wm = R.word_map(); pipe, rec = load()
    od = W / f"s{a.stage}" / "maps"; od.mkdir(parents=True, exist_ok=True)
    X = B.dev_items()[a.shard::a.num_shards][: a.limit or None]
    print(f"[flux101:dev{a.stage}] {len(arms)} arms, {len(X)} items", flush=True)
    for x in X:
        o = od / f"{x['id']}.npz"
        if o.exists():
            continue
        t0 = time.perf_counter(); key, word = B.key_word(x["col"], x["name"], Wm)
        res, miss = compute(pipe, rec, np.asarray(Image.open(ROOT / x["path"]).convert("RGB")), key, word, arms)
        d = {k: v[1].reshape(B.GRID, B.GRID).float().cpu().numpy().astype(np.float16) for k, v in res.items()}
        assert all(np.isfinite(v).all() for v in d.values()) and len(d) == len(arms)
        tmp = o.with_name(o.stem + ".tmp.npz"); np.savez(tmp, **d); os.replace(tmp, o)
        print(f"[flux101:dev{a.stage}] {x['id']} {x['name']} ({word}) {'NO FIT ' if miss else ''}{time.perf_counter() - t0:.1f}s", flush=True)


def score(a):
    from multiprocessing import get_context
    import jc_sd92 as S92
    X = {x["id"]: x for x in B.dev_items()}; sd = W / f"s{a.stage}"; od = sd / "scores"; od.mkdir(parents=True, exist_ok=True)
    jobs = [(str(f), str(ROOT / X[f.stem]["path"]), str(B.W94 / "dev94" / "masks" / f.name), str(od / f.name))
            for f in sorted((sd / "maps").glob("*.npz")) if ".tmp" not in f.name]
    with get_context("fork").Pool(a.workers) as p:
        for i, _ in enumerate(p.imap_unordered(S92._score_one, jobs, chunksize=4)):
            if i % 200 == 0:
                print(f"scored {i + 1} / {len(jobs)}", flush=True)


def select(a):
    import jc_sd94 as S94
    X = B.dev_items(); per = {}
    for f in sorted((W / f"s{a.stage}" / "scores").glob("*.npz")):
        if ".tmp" not in f.name:
            z = np.load(f); per[f.stem] = {str(k): c for k, c in zip(z["keys"], z["c"])}
    it = [x for x in X if x["id"] in per]
    C = {k: np.stack([per[x["id"]][k] for x in it]) for k in sorted(set.intersection(*[set(per[x["id"]]) for x in it]))}
    E = S94.Cols(it, a.boot); I55 = S94.I55
    AE = arms_for(a.stage); arm_of = {name(x): x for x, _ in AE}; elig = {name(x) for x, e in AE if e}; assert set(arm_of) == set(C)
    sc = {k: E.score(v[:, I55]) for k, v in C.items()}; cl = {k: E.cols(v[:, I55]) for k, v in C.items()}
    none = name(AE[0][0]); bn = E.boot(C[none][:, I55])
    lbn = {k: float(np.percentile(E.boot(C[k][:, I55]) - bn, 2.5)) for k in C}
    if a.stage == 3:
        win = max(elig, key=lambda k: sc[k]); ki = none; lb = lbn
        rule = "stage 3 takes the best gated arm (NEGATE needs a gate); its gain over the ungated arm is reported, not required"
    else:
        ki = name(choice(3)["arm"]); bi = E.boot(C[ki][:, I55])
        lb = {k: float(np.percentile(E.boot(C[k][:, I55]) - bi, 2.5)) for k in C}
        ok = {k for k in elig if k != ki and sc[k] >= sc[ki] + MARGIN and lb[k] > 0 and all(cl[k][c] >= cl[ki][c] - GUARD for c in cl[ki])}
        win = max(ok, key=lambda k: sc[k]) if ok else ki
        rule = f"incumbent `{ki}` {sc[ki]:.4f}; replaced only if ≥ +{MARGIN}, bootstrap LB > 0, no column down > {GUARD}"
    res = {"arm": arm_of[win], "name": win, "score": sc[win], "none": sc[none], "items": len(it)}
    (W / f"choice{a.stage}.json").write_text(json.dumps(res, indent=1))
    L = [f"# Run 101 stage {a.stage} (Flux gate): {'gate blocks x feature x filter (gain 4, gamma 1)' if a.stage == 3 else 'gain x gamma'}\n",
         f"dev = dev94[::2], {len(it)} items; guided filter; class-macro mIoU at 0.55, mean of the columns. {rule}. "
         f"**Chosen `{win}` {sc[win]:.4f}** (ungated `{none}` {sc[none]:.4f}; chosen − ungated {sc[win] - sc[none]:+.4f}, "
         f"LB {lbn[win]:+.4f}).\n", "| Arm | Score | − ref. [LB] | " + " | ".join(E.S) + " |", "|---|---:|---:|" + "---:|" * len(E.S)]
    for k in sorted(sc, key=lambda k: -sc[k]):
        L.append(f"| `{k}` | {sc[k]:.4f} | {sc[k] - sc[ki]:+.4f} [{lb[k]:+.4f}] | " + " | ".join(f"{cl[k][c]:.4f}" for c in E.S) + " |")
    txt = "\n".join(L) + "\n"; print(txt); OUT.mkdir(parents=True, exist_ok=True); (OUT / f"stage{a.stage}.md").write_text(txt)


# ---------------------------------------------------------------- evaluation
EN = ("flux-n", "flux-g")


def eval_arms():
    c = choice(4)["arm"]
    return [dict(c, src="none", feat="-", fit="-", gain=0, gamma=0), c]


def cap(a):
    import jc_realvoc as R
    import jc_sd92 as S92
    arms = eval_arms(); Wm = R.word_map(); pipe, rec = load()
    od = W / f"cap_{a.src}"; od.mkdir(parents=True, exist_ok=True)
    X = [x for its in B.eval_photos(a.src).values() for x in its][a.shard::a.num_shards][: a.limit or None]
    print(f"[flux101:cap:{a.src}] {[name(x) for x in arms]}; {len(X)} items", flush=True)
    for i, x in enumerate(X):
        o = od / f"{x['id']}.npz"
        if o.exists():
            continue
        t0 = time.perf_counter(); img, key, word, cls = S92.eval_image(a.src, x, Wm)
        res, miss = compute(pipe, rec, img, key, word, arms)
        arr = np.stack([res[name(v)][0].float().cpu().numpy() for v in arms] + [res[name(v)][1].float().cpu().numpy() for v in arms])
        arr = arr.reshape(4, B.GRID, B.GRID); assert np.isfinite(arr).all()
        if a.shard == 0 and i < 3:                                       # check: ungated vs run 100's capture
            f0 = W100 / f"cap_{a.src}" / f"{x['id']}.npz"
            if f0.exists():
                print(f"  check vs run 100 capture {x['id']}: max diff {float(np.abs(arr[2] - np.load(f0)['maps'][1].astype(np.float32)).max()):.1e}", flush=True)
        tmp = o.with_name(o.stem + ".tmp.npz")
        np.savez(tmp, maps=arr.astype(np.float16), names=np.array([f"{n}|seed" for n in EN] + [f"{n}|R2" for n in EN]),
                 cls=cls, nofit=miss > 0)
        os.replace(tmp, o)
        print(f"[flux101:cap:{a.src}] {x['id']} {cls} ({word}) {'NO FIT ' if miss else ''}{time.perf_counter() - t0:.1f}s", flush=True)


def _usual(job):
    """per-item counts at 0.55 for the usual scoring (primary items: class area >= 1%), from the label map; arms: SD 1.5
    ungated / gated (run 94 capture), Flux ungated / gated (this run) -> [4, K+1, 3] (tp, fp, fn) summed per class."""
    s, img, its, o = job; o = Path(o)
    if o.exists():
        return
    import torch
    torch.set_num_threads(1)
    from PIL import Image
    import jc_d166 as D66
    import jc_score44 as S44
    import jc_ours44 as O44
    st = S44.st; K = len(A.all_items_cache()["classes"][s]); L = A.label_map(s, img, its)
    path = O44.COCO / its[0]["path"] if s == "coco" else ROOT / its[0]["path"]
    rgb = np.asarray(Image.open(path).convert("RGB"), np.uint8); v = L >= 0
    C = np.zeros((4, K + 1, 3), np.int64)
    for x in its:
        if not x["primary"]:
            continue
        t = (L == x["k"]) & v
        for ai, (f, arm) in enumerate(((x["f"], "new-n|R2"), (x["f"], "new-g|R2"), (x["fx"], "flux-n|R2"), (x["fx"], "flux-g|R2"))):
            z = np.load(f); rn = [str(n) for n in z["names"]]
            g = D66.guided(st.up(st.mm(z["maps"][rn.index(arm)].astype(np.float32)), L.shape), rgb) >= 0.55
            C[ai, x["k"]] += ((g & t).sum(), (g & ~t & v).sum(), (~g & t).sum())
    tmp = o.with_name(o.stem + ".tmp.npz"); np.savez(tmp, c=C); os.replace(tmp, o)


def _both(job):
    s, img, its, o_sem, o_us = job
    A._score_photo((s, img, [dict(x, f=x["fx"]) for x in its], o_sem)); _usual((s, img, its, o_us))


def sem(a):
    from multiprocessing import get_context
    by = B.eval_photos(a.src); os_, ou = W / f"sem_{a.src}", W / f"usual_{a.src}"; os_.mkdir(parents=True, exist_ok=True); ou.mkdir(parents=True, exist_ok=True)
    by = {k: [dict(x, fx=str(W / f"cap_{a.src}" / f"{x['id']}.npz")) for x in v] for k, v in by.items()}
    if a.limit:
        by = {k: v for k, v in by.items() if all(Path(x["fx"]).exists() for x in v)}
    else:
        miss = [x["fx"] for v in by.values() for x in v if not Path(x["fx"]).exists()]; assert not miss, f"{len(miss)} maps missing"
    jobs = [(a.src, img, its, str(os_ / f"{img}.npz"), str(ou / f"{img}.npz")) for img, its in sorted(by.items())][: a.limit or None]
    A.ARMS = tuple(f"{n}|R2" for n in EN)
    with get_context("fork").Pool(a.workers) as p:
        for i, _ in enumerate(p.imap_unordered(_both, jobs, chunksize=4)):
            if i % 500 == 0:
                print(f"[flux101:sem:{a.src}] {i + 1} / {len(jobs)}", flush=True)


def report(a):
    rng = np.random.default_rng(SEED); names = {"voc": "PASCAL VOC", "context": "PASCAL Context", "coco": "COCO-Object"}
    I55 = A.I55; R = {}; U = {}; nofit = {}
    for s in A.SETS:
        d = W / f"sem_{s}"
        fs = sorted(f for f in d.glob("*.npz") if ".tmp" not in f.name) if d.exists() else []
        fs = [f for f in fs if (A.W / "sd15" / f"sem_{s}" / f.name).exists() and (W / f"usual_{s}" / f.name).exists()]
        if not fs:
            continue
        Zs = np.stack([np.load(A.W / "sd15" / f"sem_{s}" / f.name)["c"] for f in fs])      # [P, 2, thr, K+1, 2]
        Zf = np.stack([np.load(f)["c"] for f in fs])                                         # [P, 2, thr, K+1, 2]
        Z = np.concatenate([Zs, Zf], 1); idx = [rng.integers(0, len(Z), len(Z)) for _ in range(a.boot)]
        R[s] = dict(n=len(fs), m=A.miou(Z.sum(0)), B=np.stack([A.miou(Z[i].sum(0)) for i in idx]))
        Q = np.stack([np.load(W / f"usual_{s}" / f.name)["c"] for f in fs]).astype(float)   # [P, 4, K+1, 3]

        def um(q):
            tp, fp, fn = q[..., 0], q[..., 1], q[..., 2]; den = tp + fp + fn
            return np.nanmean(np.where(tp + fn > 0, tp / np.maximum(den, 1), np.nan), -1)
        U[s] = dict(m=um(Q.sum(0)), B=np.stack([um(Q[i].sum(0)) for i in idx]))
        caps = [W / f"cap_{s}" / f"{x['id']}.npz" for x in [y for v in B.eval_photos(s).values() for y in v]]
        nofit[s] = sum(bool(np.load(f)["nofit"]) for f in caps if f.exists())
    rows = ("SD 1.5, no gate", "SD 1.5, NEGATE", "Flux, no gate", "Flux, NEGATE")
    L = ["# Run 101: NEGATE's gate on Flux, classes-given setting (`PLAN.md`)\n",
         f"Flux arms `{name(eval_arms()[0])}` / `{name(eval_arms()[1])}` (one pass per item, same capture). Same photos for every "
         "row as run 100 part B (VOC all, Context and COCO-Object 1,000 random photos each); every present class given; per-pixel "
         f"argmax, background below the threshold; semantic mIoU incl. background, void excluded; photo bootstrap ({a.boot}). "
         "Items without a fitted profile (gate not applied): " + ", ".join(f"{s} {nofit[s]}" for s in R) + ".\n",
         "| | " + " | ".join(f"{names[s]} ({R[s]['n']})" for s in R) + " |", "|---|" + "---:|" * len(R)]
    for ai, lab in enumerate(rows):
        L.append(f"| {lab}, 0.55 | " + " | ".join(f"{100 * R[s]['m'][ai, I55]:.1f}" for s in R) + " |")
        L.append(f"| {lab}, best threshold (uses labels) | " + " | ".join(
            f"{100 * R[s]['m'][ai].max():.1f} ({A.THRS[int(R[s]['m'][ai].argmax())]:g})" for s in R) + " |")
    for k, v in A.GOCA.items():
        L.append(f"| GoCA {k} (their paper and protocol) | " + " | ".join(f"{x:.1f}" for x, s in zip(v, A.SETS) if s in R) + " |")

    def diff(D, x, y, lab, thr=True):
        val = (lambda s, i: D[s]["m"][i, I55]) if thr else (lambda s, i: D[s]["m"][i])
        bv = (lambda s, i: D[s]["B"][:, i, I55]) if thr else (lambda s, i: D[s]["B"][:, i])
        d = {s: 100 * (val(s, x) - val(s, y)) for s in D}; bd = np.stack([100 * (bv(s, x) - bv(s, y)) for s in D]).mean(0)
        lo, hi = np.percentile(bd, [2.5, 97.5])
        return f"| {lab} | " + " | ".join(f"{d[s]:+.1f}" for s in D) + f" | {np.mean(list(d.values())):+.1f} [{lo:+.1f}, {hi:+.1f}] |", lo
    hdr = ["| | " + " | ".join(names[s] for s in R) + " | Mean [95%] |", "|---|" + "---:|" * (len(R) + 1)]
    p, lo_p = diff(R, 3, 1, "Flux NEGATE − SD 1.5 NEGATE (primary)"); s2, lo_s = diff(R, 3, 2, "Flux NEGATE − Flux no gate (secondary)")
    L += ["\n## Differences at 0.55 (mIoU points)\n"] + hdr + [p, s2, diff(R, 2, 0, "Flux − SD 1.5, both no gate")[0],
                                                                  diff(R, 1, 0, "SD 1.5 NEGATE − no gate")[0]]
    L += [f"\n**Primary: {'PASSED' if lo_p > 0 else 'FAILED'}** (lower bound must be > 0). "
          f"**Secondary: {'PASSED' if lo_s > 0 else 'FAILED'}.**\n"]
    L += ["\n## Descriptive: our usual scoring on the same photos\n",
          "Each item whose class covers ≥ 1% of the photo scored alone as a binary mask at 0.55 (truth from the label map); "
          "class-macro mIoU (pixels summed per class). Approximate: paper 2's tables use the run 42 / 44 masks.\n",
          "| | " + " | ".join(names[s] for s in U) + " |", "|---|" + "---:|" * len(U)]
    for ai, lab in enumerate(rows):
        L.append(f"| {lab} | " + " | ".join(f"{100 * U[s]['m'][ai]:.1f}" for s in U) + " |")
    L += [""] + hdr + [diff(U, 3, 1, "Flux NEGATE − SD 1.5 NEGATE", False)[0], diff(U, 3, 2, "Flux NEGATE − Flux no gate", False)[0],
                       diff(U, 2, 0, "Flux − SD 1.5, both no gate", False)[0]]
    txt = "\n".join(L) + "\n"; print(txt); OUT.mkdir(parents=True, exist_ok=True); (OUT / "result.md").write_text(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("emb", "prof", "fit", "dev", "score", "select", "cap", "sem", "report"))
    ap.add_argument("--stage", type=int, default=3); ap.add_argument("--src", choices=A.SETS)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--boot", type=int, default=1000); ap.add_argument("--blocks", default=",".join(GC))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(); W.mkdir(parents=True, exist_ok=True)
    {"emb": emb_, "prof": prof, "fit": fit, "dev": dev, "score": score, "select": select, "cap": cap, "sem": sem,
     "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
