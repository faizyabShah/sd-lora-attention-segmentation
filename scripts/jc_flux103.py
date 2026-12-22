#!/usr/bin/env python3
"""Run 103 (runs/103_flux_gate_fix/PLAN.md): NEGATE's gate on FLUX.1-dev with run 102's fixes.

Everything is run 101's (scripts/jc_flux101.py) except: gate blocks d14 d16 d18 s0; feature q (pre-RoPE image query) or
o (image part of the attention output); positives from the word's per-block seed (`seed`, run 101) or from its final
ungated R2 map (`walk`). Run 101's chosen gate is a non-eligible reference arm (run 101's fits) in the same pass.
Run 101's dev / score / select / cap / sem / report are reused with this module's arms, compute, fits and work dir.

emb (copy run 101's) | prof | fit | dev --stage 3|4 | score | select | cap --src | sem --src | report | compare
"""
from __future__ import annotations

import argparse, json, os, shutil, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import jc_r100 as A                                                       # noqa: E402
import jc_flux100 as B                                                    # noqa: E402
import jc_flux101 as F1                                                   # noqa: E402

CACHE = Path("/home/shafa/sg_comp")
W = Path(os.environ.get("FX103_WORK", str(CACHE / "jc_flux103")))
OUT = ROOT / os.environ.get("FX103_OUT", "runs/103_flux_gate_fix")
W101 = CACHE / "jc_flux101"
GC = ("d14", "d16", "d18", "s0")
GATEB = {"d": ("d14", "d16", "d18"), "all": GC, "d18": ("d18",), "s0": ("s0",)}
GC101 = F1.GC
FEATS = ("q", "o")
POS = ("seed", "walk")
FITS = ("N", "F")
R101 = json.loads((W101 / "choice4.json").read_text())["arm"] if (W101 / "choice4.json").exists() else None


def name(x):
    if x["src"] == "none":
        g = "none"
    elif x["src"] == "r101":
        g = f"r101.{x['feat']}.{x['fit']}.k{x['gain']:g}.g{x['gamma']:g}"
    else:
        g = f"{x['src']}.{x['feat']}.{x['pos']}.{x['fit']}.k{x['gain']:g}.g{x['gamma']:g}"
    return B.name(x) + "|" + g


def arms_for(stage):
    b = dict(F1.base_arm(), src="none", feat="-", pos="-", fit="-", gain=0, gamma=0)
    ref = dict(R101, src="r101", pos="-")
    if stage == 3:
        A_ = [(b, False), (ref, False)] + [(dict(b, src=s, feat=f, pos=p, fit=fi, gain=4, gamma=1), True)
                                           for s in GATEB for f in FEATS for p in POS for fi in FITS]
    else:
        c = F1.choice(3)["arm"]
        A_ = [(b, False), (ref, False), (c, True)] + [(dict(c, gain=k, gamma=g), True) for k in F1.GAINS for g in F1.GAMMAS]
    U = {}
    for x, e in A_:
        U.setdefault(name(x), (x, e))
    return list(U.values())


# ---------------------------------------------------------------- model: run 101's processor + o features
class Rec(F1.Rec):
    def __init__(self):
        super().__init__(); self.go = {}

    def clear(self):
        super().clear(); self.go = {}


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
        gate = rec.on and bname in rec.gq
        if gate:                                                               # q: before RoPE
            with torch.no_grad():
                qp = q[0, TXT:].float(); N = qp.shape[0]
                rec.g[bname] = F.normalize(qp.reshape(N, -1), dim=-1)
        if image_rotary_emb is not None:
            q = apply_rotary_emb(q, image_rotary_emb, sequence_dim=1); k = apply_rotary_emb(k, image_rotary_emb, sequence_dim=1)
        out = dispatch_attention_fn(q, k, v, attn_mask=attention_mask)
        if gate:                                                               # o: attention output, image tokens
            with torch.no_grad():
                op = out[0, TXT:].float(); rec.go[bname] = F.normalize(op.reshape(op.shape[0], -1), dim=-1)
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


def feat(rec, b, f):
    return rec.g[b] if f in ("q", "raw") else rec.go[b]


def emb_(a):
    W.mkdir(parents=True, exist_ok=True); shutil.copy(W101 / "emb.pt", W / "emb.pt"); print("[flux103:emb] copied run 101's emb.pt")


# ---------------------------------------------------------------- profiles and fits
def walk_map(rec, c):
    import torch
    import jc_sd92 as S92
    s0 = S92.mm(torch.stack([S92.mm(rec.seed[b][c["typ"]]) for b in B.BG[c["sb"]]]).mean(0))
    G = B.build_graph(rec, c["gs"], c["gb"], c["tau"]); R = B.r2(G, s0[None])[0]; del G
    return R


def prof(a):
    """own word: one pass with the walk graph -> top 5% of per-block seed (`seed`) and of the R2 map (`walk`); each absent
    word: top 1% of its per-block seed. Stores q and o features at GC (unit concat, float16)."""
    from PIL import Image
    import jc_ov42 as O
    import jc_sd92 as S92
    c = F1.base_arm(); pipe, rec = F1.load(); pw, _ = F1.prof_words(); N = B.GRID * B.GRID
    J = S92.prof_jobs(argparse.Namespace(smoke=False, shard=a.shard, num_shards=a.num_shards, limit=0))
    if a.smoke:
        import jc_realvoc as R
        Wm = R.word_map(); ks = {B.key_word(x["col"], x["name"], Wm)[0] for x in B.dev_items()[:2]}
        J = [x for x in J if x["pos42"] in ks or x["pos44"] in ks][:3] + [x for x in J if ks & set(x["neg42"] + x["neg44"])][:3]
    J = J[: a.limit or None]
    out = W / "prof"; out.mkdir(parents=True, exist_ok=True)
    for x in J:
        o = out / f"{x['img']}.npz"
        if o.exists():
            continue
        t0 = time.perf_counter(); neg = F1.neg_sample(x); img = np.asarray(Image.open(O.COCO / x["path"]).convert("RGB")); d = {}
        for v in [None] + neg:
            w = pw(x["own"]) if v is None else pw(v); kk = max(1, round((F1.KPOS if v is None else F1.KNEG) * N))
            F1.forward(pipe, rec, img, w, c["sigma"], B.BG[c["gb"]] if v is None else (), GC)
            wi = walk_map(rec, c).topk(kk).indices if v is None else None
            for b in GC:
                si = rec.seed[b][c["typ"]].topk(kk).indices
                for f in FEATS:
                    u = feat(rec, b, f)
                    if v is None:
                        d[f"p.seed.{f}.{b}"] = u[si].cpu().numpy().astype(np.float16)
                        d[f"p.walk.{f}.{b}"] = u[wi].cpu().numpy().astype(np.float16)
                    else:
                        d[f"n.{v}.{f}.{b}"] = u[si].cpu().numpy().astype(np.float16)
            rec.clear()
        tmp = o.with_name(o.stem + ".tmp.npz"); np.savez(tmp, **d); os.replace(tmp, o)
        print(f"[flux103:prof] {x['img']} own {x['own']} neg {len(neg)} {time.perf_counter() - t0:.1f}s", flush=True)


def fit(a):
    """MK4 per block x feature x positives x {N, F}; keys (feat, pos, fit) -> mo[(word, block)], neg[(word, block)]."""
    import torch
    import torch.nn.functional as F
    import jc_mneg as M
    _, J = F1.prof_words()
    fs = [W / "prof" / f"{x['img']}.npz" for x in J]
    if a.smoke:
        J, fs = zip(*[(x, f) for x, f in zip(J, fs) if f.exists()])
    miss = [f for f in fs if not f.exists()]; assert not miss, f"{len(miss)} profile files missing"
    od = W / "fit"; od.mkdir(parents=True, exist_ok=True); torch.manual_seed(F1.SEED)
    for b in a.blocks.split(","):
        o = od / f"{b}.pt"
        if o.exists():
            continue
        t0 = time.perf_counter(); pos = defaultdict(list); neg = defaultdict(list)
        for x, f in zip(J, fs):
            z = np.load(f)
            for k in z.files:
                head, ft, bb = k.rsplit(".", 2)
                if bb != b:
                    continue
                kind, v = head.split(".", 1)
                if kind == "p":
                    for pv in (x["pos42"], x["pos44"]):
                        if pv:
                            pos[(pv, v, ft)].append(z[k])
                else:
                    neg[(v, ft)].append(z[k])
        res = {(f, p, c): {"mo": {}, "neg": {}} for f in FEATS for p in POS for c in FITS}
        for (v, p, ft) in sorted(pos):
            u = torch.from_numpy(np.concatenate(pos[(v, p, ft)]).astype(np.float32)).cuda()
            mo = u.mean(0); mon = F.normalize(mo, dim=0)
            un = neg.get((v, ft))
            for c in FITS:
                res[(ft, p, c)]["mo"][(v, b)] = mo.cpu()
                if un is None:
                    continue
                X = F.normalize(torch.from_numpy(np.concatenate(un).astype(np.float32)).cuda(), dim=1)
                if c == "F":
                    tau = float((F.normalize(u, dim=1) @ mon).median()); kk = (X @ mon) < tau
                    X = X[kk] if int(kk.sum()) > 0 else X
                C4, _, _ = M.cluster(X, 4); res[(ft, p, c)]["neg"][(v, b)] = C4.cpu()
        tmp = o.with_name(o.stem + ".tmp.pt"); torch.save({"fits": res, "block": b}, tmp); os.replace(tmp, o)
        nw = len({k[0] for k in pos}); print(f"[flux103:fit] {b}: {nw} words, {time.perf_counter() - t0:.0f}s", flush=True)


_FITS = None


def fits():
    """{(feat, pos, fit): {mo, neg}} for run 103 blocks, plus ('raw', 'r101', 'N'|'F'|...) from run 101's fits."""
    global _FITS
    if _FITS is None:
        import torch
        P = defaultdict(lambda: {"mo": {}, "neg": {}})
        for b in GC:
            z = torch.load(W / "fit" / f"{b}.pt", weights_only=False)["fits"]
            for k, d in z.items():
                P[k]["mo"].update({kk: v.cuda() for kk, v in d["mo"].items()}); P[k]["neg"].update({kk: v.cuda() for kk, v in d["neg"].items()})
        for b in GC101:
            z = torch.load(W101 / "fit" / f"{b}.pt", weights_only=False)["fits"]
            for (ft, c), d in z.items():
                k = (ft, "r101", c)
                P[k]["mo"].update({kk: v.cuda() for kk, v in d["mo"].items()}); P[k]["neg"].update({kk: v.cuda() for kk, v in d["neg"].items()})
        _FITS = dict(P)
    return _FITS


# ---------------------------------------------------------------- maps
def compute(pipe, rec, img, key, word, arms):
    """-> ({name: (seed, R2)}, number of gated arms without a profile); one pass for every arm."""
    import torch
    import jc_sd92 as S92
    import jc_sd93 as S93
    c = arms[0]; assert all(B.name(x) == B.name(c) for x in arms)
    blocks = lambda x: GC101 if x["src"] == "r101" else GATEB[x["src"]]
    gq = sorted({b for x in arms if x["src"] != "none" for b in blocks(x)})
    F1.forward(pipe, rec, img, word, c["sigma"], B.BG[c["gb"]], gq)
    s0 = S92.mm(torch.stack([S92.mm(rec.seed[b][c["typ"]]) for b in B.BG[c["sb"]]]).mean(0))
    gc, S, miss = {}, [], 0
    for x in arms:
        s = s0
        if x["src"] != "none":
            pk = "r101" if x["src"] == "r101" else x["pos"]
            gk = (x["src"], x["feat"], pk, x["fit"], float(x["gain"]))
            if gk not in gc:
                P = fits()[(x["feat"], pk, x["fit"])]; gs = []
                for b in blocks(x):
                    mo, ng = P["mo"].get((key, b)), P["neg"].get((key, b))
                    if mo is not None and ng is not None:
                        u = feat(rec, b, x["feat"])
                        if x["feat"] == "head":
                            u = S93.heads_split(u, B.NH)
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


def eval_arms():
    c = F1.choice(4)["arm"]
    return [dict(c, src="none", feat="-", pos="-", fit="-", gain=0, gamma=0), c]


def _retitle(p):
    if p.exists():
        p.write_text(p.read_text().replace("Run 101", "Run 103").replace("run 101 stage", "run 103 stage"))


def compare(a):
    """descriptive: run 103 Flux NEGATE - run 101 Flux NEGATE (separate captures), classes-given setting at 0.55."""
    rng = np.random.default_rng(F1.SEED); L = ["\n## Descriptive: run 103 Flux NEGATE − run 101 Flux NEGATE (separate captures)\n",
                                               "| Set | photos | run 101 | run 103 | difference |", "|---|---:|---:|---:|---:|"]
    D, Bs = [], []
    for s in A.SETS:
        fs = sorted(f for f in (W / f"sem_{s}").glob("*.npz") if ".tmp" not in f.name and (W101 / f"sem_{s}" / f.name).exists())
        if not fs:
            continue
        Z = np.stack([np.concatenate([np.load(W101 / f"sem_{s}" / f.name)["c"][1:2], np.load(f)["c"][1:2]]) for f in fs])
        m = A.miou(Z.sum(0))[:, A.I55]; idx = [rng.integers(0, len(Z), len(Z)) for _ in range(a.boot)]
        b = np.stack([A.miou(Z[i].sum(0))[:, A.I55] for i in idx]); D.append(m[1] - m[0]); Bs.append(b[:, 1] - b[:, 0])
        L.append(f"| {s} | {len(fs)} | {100 * m[0]:.1f} | {100 * m[1]:.1f} | {100 * (m[1] - m[0]):+.1f} |")
    if D:
        lo, hi = np.percentile(100 * np.stack(Bs).mean(0), [2.5, 97.5])
        L.append(f"| mean | | | | {100 * np.mean(D):+.1f} [{lo:+.1f}, {hi:+.1f}] |")
    p = OUT / "result.md"; txt = "\n".join(L) + "\n"; print(txt)
    if p.exists():
        p.write_text(p.read_text() + txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("emb", "prof", "fit", "dev", "score", "select", "cap", "sem", "report", "compare"))
    ap.add_argument("--stage", type=int, default=3); ap.add_argument("--src", choices=A.SETS)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--boot", type=int, default=1000); ap.add_argument("--blocks", default=",".join(GC))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(); W.mkdir(parents=True, exist_ok=True)
    # run 101's pipeline with this run's pieces
    F1.W, F1.OUT, F1.Rec, F1.make_proc = W, OUT, Rec, make_proc
    F1.name, F1.arms_for, F1.compute, F1.fits, F1.eval_arms = name, arms_for, compute, fits, eval_arms
    cmd = {"emb": emb_, "prof": prof, "fit": fit, "dev": F1.dev, "score": F1.score, "select": F1.select, "cap": F1.cap,
           "sem": F1.sem, "report": F1.report, "compare": compare}[a.cmd]
    cmd(a)
    if a.cmd == "select":
        _retitle(OUT / f"stage{a.stage}.md")
    if a.cmd == "report":
        _retitle(OUT / "result.md")


if __name__ == "__main__":
    main()
