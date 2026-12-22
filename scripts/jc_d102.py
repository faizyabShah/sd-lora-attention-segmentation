#!/usr/bin/env python3
"""Run 102 (runs/102_flux_gate_diag/PLAN.md): why does NEGATE's gate fail on Flux? Exploratory diagnostic, SD 1.5 vs Flux,
on dev94[::2] (730 items; dev only, label-using measurements, nothing here is a method choice).

probe15 (GPU)  SD 1.5 paper settings (run 94 new-n / new-g)   -> <W>/p15/<id>.npz  (+ <W>/f15/<id>.npz gate features 8/16)
probefx (GPU)  Flux run 101 arms (none / all.raw.N.k8.g0.5)   -> <W>/pfx/<id>.npz
   per item: (1) final masks at 0.55 (guided filter): tp, fp on other annotated objects, fp on background, fn, for
   ungated, gated and three oracle seeds (seed x object: perfect gate; seed with other objects removed; seed with background
   removed), all through the same R2 walk; (2) seed mass on object / other objects / background, ungated and gated;
   (3) AUC of the gate map (64 x 64): object vs other objects, object vs background, and among high-seed tokens
   (ungated seed >= 0.4) object vs not object = the gate's actual job; per gate block / module and variant too.
scanfx1/2 (GPU) Flux, every block (19 double + 38 single) x feature (q / k before RoPE, attention output o):
   leave-one-out class prototypes from object tokens (P_obj) and from false-activation tokens (high seed, not object; P_fa)
   of the other dev items of the class -> AUC among high-seed tokens of cos(u, P_obj) and cos(u, P_obj) - cos(u, P_fa);
   AUC over all tokens of cos(u, P_obj). (label-using upper bound of what a gate on that layer could separate)
scan15 (GPU)   the same on SD 1.5's 8 x 8 and 16 x 16 modules (from the probe15 feature dump).
report (CPU)                                                   -> runs/102_flux_gate_diag/result.md
"""
from __future__ import annotations

import argparse, json, math, os, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import jc_flux100 as B                                                    # noqa: E402

W = Path(os.environ.get("D102_WORK", "/home/shafa/sg_comp/jc_d102"))
OUT = ROOT / os.environ.get("D102_OUT", "runs/102_flux_gate_diag")
HI = 0.4
FX_BLOCKS = [f"d{i}" for i in range(19)] + [f"s{i}" for i in range(38)]
FEATS = ("q", "k", "o")
MAPS = ("none", "gate", "or_obj", "or_oth", "or_bg")


def items(a):
    X = B.dev_items()
    return X[a.shard::a.num_shards][: a.limit or None]


def masks64(x, side=64):
    import torch
    import torch.nn.functional as F
    m = np.load(B.W94 / "dev94" / "masks" / f"{x['id']}.npz")
    t = {k: torch.from_numpy(m[k].astype(np.float32))[None, None] for k in ("truth", "other", "ignore")}
    p = {k: F.adaptive_avg_pool2d(v, side)[0, 0].reshape(-1).cuda() for k, v in t.items()}
    p["bg"] = (1 - p["truth"] - p["other"] - p["ignore"]).clamp(0, 1)
    return p, m


def auc(pos, neg):
    import torch
    if pos.numel() == 0 or neg.numel() == 0:
        return float("nan")
    s = torch.cat([pos, neg]).double(); v, o = s.sort()
    _, inv, cnt = torch.unique_consecutive(v, return_inverse=True, return_counts=True)
    end = cnt.cumsum(0).double(); mid = end - (cnt.double() - 1) / 2        # midranks: ties count half
    r = torch.empty_like(s); r[o] = mid[inv]
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def gate_aucs(g, p, s_n):
    """g, p, s_n on the same grid -> [obj vs other, obj vs background, high-seed obj vs not]"""
    obj, oth, bg = p["truth"] > 0.5, p["other"] > 0.5, p["bg"] > 0.5; hi = s_n >= HI
    return [auc(g[obj], g[oth]), auc(g[obj], g[bg]), auc(g[obj & hi], g[hi & ~obj & (oth | bg)])]


def shares(s, p):
    t = float(s.sum()) + 1e-12
    return [float((s * p["truth"]).sum()) / t, float((s * p["other"]).sum()) / t, float((s * p["bg"]).sum()) / t]


def final_counts(R, m, rgb):
    """R [n, 4096] -> [n, 4] tp, fp other, fp background, fn at 0.55 after the guided filter (full resolution)."""
    import jc_d166 as D66
    import jc_score44 as S44
    st = S44.st; t = m["truth"].astype(bool); v = ~m["ignore"].astype(bool); o = m["other"].astype(bool) & ~t
    out = []
    for r in R.float().cpu().numpy():
        g = D66.guided(st.up(st.mm(r.reshape(64, 64)), t.shape), rgb) >= 0.55
        out.append([(g & t & v).sum(), (g & o & v).sum(), (g & ~t & ~o & v).sum(), (~g & t & v).sum()])
    return np.array(out, np.int64)


def oracle_seeds(s, p):
    import jc_sd92 as S92
    import torch
    return torch.stack([S92.mm(s * p["truth"]), S92.mm(s * (1 - p["other"])), S92.mm(s * (1 - p["bg"]))])


# ---------------------------------------------------------------- SD 1.5
def probe15(a):
    import torch
    import torch.nn.functional as F
    from PIL import Image
    import jc_lab76 as L76
    import jc_realvoc as R
    import jc_sd92 as S92, jc_sd93 as S93, jc_sd94 as S94
    ar = S94.eval_arms("sd15"); xn, xg = ar["new-n"], ar["new-g"]; fits = S94.Fits("sd15", [xn, xg])
    pipe, rec = S93.backbone("sd15"); Wm = R.word_map(); side_of = S92.side_of
    od, fd = W / "p15", W / "f15"; od.mkdir(parents=True, exist_ok=True); fd.mkdir(parents=True, exist_ok=True)
    for x in items(a):
        o = od / f"{x['id']}.npz"
        if o.exists():
            continue
        t0 = time.perf_counter(); key, word = B.key_word(x["col"], x["name"], Wm)
        img = np.asarray(Image.open(ROOT / x["path"]).convert("RGB")); prompt = f"A photograph of a {word}"
        Ut, Ht, CA = {}, {}, None; PQ = None
        with torch.no_grad():
            for t in sorted({xn["t"]} | set(xg["tg"])):
                rec.pair = set(S93.L_UP3) if t == xn["t"] else set()
                L76.one_pass("sd15", pipe, rec, img, prompt, word, t, S92.PX)
                order = list(rec.ca_order); low = [m for m in order if side_of(m) < 64]
                Ut[t] = {m: F.normalize(rec.q[m].permute(1, 0, 2).reshape(rec.q[m].shape[1], -1), dim=-1) for m in low}
                Ht[t] = {m: rec.q[m].shape[0] for m in low}
                if t == xn["t"]:
                    CA = {m: rec.ca[m].float().clone() for m in order}; PQ = [rec.pair_qk[m] for m in S93.L_UP3]
                rec.clear()
            side = {m: side_of(m) for m in order}; ms = [m for m in order if side[m] in S92.res_set(xn["fam"])]
            per = {}
            for m in low:
                gs = [S94.gate_one(fits, xg, t, key, m, Ut[t][m], Ht[t][m]) for t in xg["tg"]]
                if all(g is not None for g in gs):
                    per[m] = sum(gs) / len(gs)
            sel = [m for m in S94.sel_modules(xg["src"], low) if m in per]
            up = lambda v, s: F.interpolate(v.reshape(1, 1, s, s), size=(64, 64), mode="bilinear", align_corners=False)[0, 0].reshape(-1)
            s_n = S92.mm(sum(up(CA[m], side[m]) for m in ms) / len(ms))
            if sel:
                G = L76.consensus(per, sel, {m: side[m] for m in ms}, 64)
                s_g = S92.mm(sum(up(CA[m] * G[m].clamp(0, 1) ** float(xg["gamma"]), side[m]) for m in ms) / len(ms))
                g64 = sum(up(per[m].float(), side[m]) for m in sel) / len(sel)
            else:
                s_g, g64 = s_n, torch.ones_like(s_n)
            p, mk = masks64(x)
            S = torch.cat([torch.stack([s_n, s_g]), oracle_seeds(s_n, p)])
            Gr = S92.graph(PQ, float(xn["tau"])); Rr = S92.r2(Gr, S, float(xn["alpha"])); del Gr
            rgb = np.asarray(Image.open(ROOT / x["path"]).convert("RGB"), np.uint8)
            fc = final_counts(Rr, mk, rgb)
            mods = [m for m in low if side[m] in (8, 16)]
            ga = {m: gate_aucs(per[m].float(), masks64(x, side[m])[0], S92.mm(F.adaptive_avg_pool2d(s_n.reshape(1, 1, 64, 64), side[m]).reshape(-1)))
                  for m in mods if m in per}
            np.savez(fd / f"{x['id']}.npz", **{m: Ut[xg["tg"][0]][m].cpu().numpy().astype(np.float16) for m in mods},
                     seed=s_n.reshape(64, 64).cpu().numpy().astype(np.float16), H=np.array([Ht[xg["tg"][0]][m] for m in mods]))
            np.savez(o, fc=fc, maps=np.array(MAPS), shares=np.array([shares(s_n, p), shares(s_g, p)]),
                     gauc=np.array(gate_aucs(g64, p, s_n)), mods=np.array(list(ga)), mauc=np.array(list(ga.values())).reshape(-1, 3),
                     nofit=not sel)
        rec.clear(); torch.cuda.empty_cache()
        print(f"[d102:p15] {x['id']} {word} {time.perf_counter() - t0:.1f}s", flush=True)


# ---------------------------------------------------------------- Flux
class Rec(B.Rec):
    def __init__(self):
        super().__init__(); self.gq = set(); self.g = {}; self.scan = None

    def clear(self):
        super().clear(); self.g = {}


def make_proc(rec, bname):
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
        uq = uk = None
        if (rec.on and bname in rec.gq) or rec.scan is not None:
            with torch.no_grad():
                N = q.shape[1] - TXT
                uq = F.normalize(q[0, TXT:].float().reshape(N, -1), dim=-1); uk = F.normalize(k[0, TXT:].float().reshape(N, -1), dim=-1)
                if rec.on and bname in rec.gq:
                    rec.g[bname] = uq
        if image_rotary_emb is not None:
            q = apply_rotary_emb(q, image_rotary_emb, sequence_dim=1); k = apply_rotary_emb(k, image_rotary_emb, sequence_dim=1)
        out = dispatch_attention_fn(q, k, v, attn_mask=attention_mask)
        if rec.scan is not None:
            with torch.no_grad():
                uo = F.normalize(out[0, TXT:].float().reshape(uq.shape[0], -1), dim=-1)
                rec.scan(bname, {"q": uq, "k": uk, "o": uo})
        if rec.on:
            with torch.no_grad():
                D = q.shape[-1]; qi = q[0, TXT:].transpose(0, 1).float()
                kt = k[0, :TXT].transpose(0, 1).float(); ki = k[0, TXT:].transpose(0, 1).float()
                st = torch.bmm(qi, kt.transpose(1, 2)) / math.sqrt(D); w = rec.widx
                tn = torch.softmax(st, -1)[..., w].sum(-1).mean(0)
                rec.seed[bname] = {"tn": tn, "jt": tn}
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


def load_fx():
    import torch
    from diffusers import FluxPipeline
    from transformers import T5TokenizerFast
    pipe = FluxPipeline.from_pretrained(B.REPO, torch_dtype=torch.bfloat16, text_encoder=None, text_encoder_2=None, tokenizer=None).to("cuda")
    pipe.tok2 = T5TokenizerFast.from_pretrained(B.REPO, subfolder="tokenizer_2")
    rec = Rec(); tr = pipe.transformer
    for i, b in enumerate(tr.transformer_blocks):
        b.attn.set_processor(make_proc(rec, f"d{i}"))
    for i, b in enumerate(tr.single_transformer_blocks):
        b.attn.set_processor(make_proc(rec, f"s{i}"))
    B._EMB = torch.load(B.W / "emb.pt", weights_only=False)
    return pipe, rec


def probefx(a):
    import torch
    from PIL import Image
    import jc_realvoc as R
    import jc_sd92 as S92, jc_sd93 as S93
    import jc_flux101 as F1
    c = json.loads((F1.W / "choice4.json").read_text())["arm"]; Wm = R.word_map(); pipe, rec = load_fx(); P = F1.fits()
    od = W / "pfx"; od.mkdir(parents=True, exist_ok=True)
    var = [(b, f, fi) for b in F1.GC for f in F1.FEATS for fi in F1.FITS]
    for x in items(a):
        o = od / f"{x['id']}.npz"
        if o.exists():
            continue
        t0 = time.perf_counter(); key, word = B.key_word(x["col"], x["name"], Wm)
        img = np.asarray(Image.open(ROOT / x["path"]).convert("RGB"))
        rec.gq = set(F1.GC); B.forward(pipe, rec, img, word, c["sigma"], B.BG[c["gb"]])
        s_n = S92.mm(torch.stack([S92.mm(rec.seed[b][c["typ"]]) for b in B.BG[c["sb"]]]).mean(0))
        p, mk = masks64(x)
        vg = {}
        for (b, f, fi) in var:
            mo, ng = P[(f, fi)]["mo"].get((key, b)), P[(f, fi)]["neg"].get((key, b))
            if mo is not None and ng is not None:
                u = rec.g[b] if f == "raw" else S93.heads_split(rec.g[b], B.NH)
                vg[(b, f, fi)] = S93.g_multi(u, mo, ng, float(c["gain"])).clamp(0, 1)
        gs = [vg[(b, c["feat"], c["fit"])] for b in F1.GATEB[c["src"]] if (b, c["feat"], c["fit"]) in vg]
        g64 = sum(gs) / len(gs) if gs else torch.ones_like(s_n)
        s_g = S92.mm(s_n * g64 ** float(c["gamma"]))
        S = torch.cat([torch.stack([s_n, s_g]), oracle_seeds(s_n, p)])
        G = B.build_graph(rec, c["gs"], c["gb"], c["tau"]); Rr = B.r2(G, S); del G
        rgb = np.asarray(Image.open(ROOT / x["path"]).convert("RGB"), np.uint8)
        np.savez(o, fc=final_counts(Rr, mk, rgb), maps=np.array(MAPS), shares=np.array([shares(s_n, p), shares(s_g, p)]),
                 gauc=np.array(gate_aucs(g64, p, s_n)), vars=np.array(["|".join(v) for v in vg]),
                 vauc=np.array([gate_aucs(g, p, s_n) for g in vg.values()]).reshape(-1, 3),
                 seed=s_n.reshape(64, 64).cpu().numpy().astype(np.float16), nofit=not gs)
        rec.clear(); torch.cuda.empty_cache()
        print(f"[d102:pfx] {x['id']} {word} {time.perf_counter() - t0:.1f}s", flush=True)


def _labels(x, seed, side=64):
    import torch
    import torch.nn.functional as F
    p, _ = masks64(x, side)
    s = torch.from_numpy(seed.astype(np.float32)).cuda()
    if side != 64:
        s = F.adaptive_avg_pool2d(s[None, None], side)[0, 0]
    s = s.reshape(-1); s = (s - s.min()) / (s.max() - s.min()).clamp_min(1e-12)
    obj = p["truth"] > 0.5; valid = p["ignore"] < 0.5; hi = s >= HI
    return obj & valid, hi & ~obj & valid, hi & valid, valid


def scanfx(a):
    """stage 1: per-class sums of object / false-activation unit features (every block x feature); stage 2: LOO AUCs."""
    import torch
    from PIL import Image
    import jc_realvoc as R
    import jc_flux101 as F1
    c = json.loads((F1.W / "choice4.json").read_text())["arm"]; Wm = R.word_map(); pipe, rec = load_fx()
    X = items(a); nb, nf, D = len(FX_BLOCKS), len(FEATS), B.NH * 128; bi = {b: i for i, b in enumerate(FX_BLOCKS)}
    if a.stage == 1:
        acc = defaultdict(lambda: torch.zeros(nb, nf, 2, D, device="cuda")); cnt = defaultdict(lambda: np.zeros(2))
    else:
        Z = [torch.load(f, weights_only=False) for f in sorted((W / "scan1").glob("*.pt"))]
        acc = defaultdict(lambda: torch.zeros(nb, nf, 2, D, device="cuda"))
        for z in Z:
            for k, v in z["acc"].items():
                acc[k] += v.cuda()
        od = W / "scan2"; od.mkdir(parents=True, exist_ok=True)
    for x in X:
        key, word = B.key_word(x["col"], x["name"], Wm)
        if a.stage == 2 and (od / f"{x['id']}.npz").exists():
            continue
        t0 = time.perf_counter(); seed = np.load(W / "pfx" / f"{x['id']}.npz")["seed"]
        obj, fa, hi, valid = _labels(x, seed)
        res = np.full((nb, nf, 3), np.nan, np.float32); own = torch.zeros(nb, nf, 2, D, device="cuda")

        def hook(bname, feats):
            for j, f in enumerate(FEATS):
                u = feats[f]; own[bi[bname], j, 0] = u[obj].sum(0); own[bi[bname], j, 1] = u[fa].sum(0)
                if a.stage == 2:
                    ao, af = acc[key][bi[bname], j, 0] - own[bi[bname], j, 0], acc[key][bi[bname], j, 1] - own[bi[bname], j, 1]
                    if ao.norm() < 1e-6 or af.norm() < 1e-6:                   # no other item of this class: no LOO prototype
                        continue
                    po = torch.nn.functional.normalize(ao, dim=0); pf = torch.nn.functional.normalize(af, dim=0)
                    so = u @ po; sd = so - u @ pf; nh = hi & ~obj
                    res[bi[bname], j] = [auc(so[obj & hi], so[nh]), auc(sd[obj & hi], sd[nh]), auc(so[obj], so[valid & ~obj])]
        rec.scan = hook; rec.on = False
        img = np.asarray(Image.open(ROOT / x["path"]).convert("RGB"))
        B.forward(pipe, rec, img, word, c["sigma"], ())
        rec.scan = None
        if a.stage == 1:
            acc[key] += own; cnt[key] += [int(obj.sum()), int(fa.sum())]
        else:
            np.savez(od / f"{x['id']}.npz", auc=res, key=key, nobj=int((obj & hi).sum()), nfa=int(fa.sum()))
        rec.clear()
        print(f"[d102:scan{a.stage}] {x['id']} {word} {time.perf_counter() - t0:.1f}s", flush=True)
    if a.stage == 1:
        (W / "scan1").mkdir(parents=True, exist_ok=True)
        torch.save({"acc": {k: v.cpu() for k, v in acc.items()}, "cnt": dict(cnt)}, W / "scan1" / f"shard{a.shard}.pt")


def scan15(a):
    import torch
    import torch.nn.functional as F
    import jc_realvoc as R
    Wm = R.word_map(); X = [x for x in B.dev_items() if (W / "f15" / f"{x['id']}.npz").exists()]
    fs = {x["id"]: W / "f15" / f"{x['id']}.npz" for x in X}
    keys = {x["id"]: B.key_word(x["col"], x["name"], Wm)[0] for x in X}
    mods = [m for m in np.load(next(iter(fs.values()))).files if m not in ("seed", "H")]
    acc = defaultdict(dict); per = {}
    for x in X:
        z = np.load(fs[x["id"]]); d = {}
        for m in mods:
            u = torch.from_numpy(z[m].astype(np.float32)).cuda(); side = math.isqrt(u.shape[0])
            obj, fa, hi, valid = _labels(x, z["seed"], side)
            d[m] = (u, obj, fa, hi, valid, torch.stack([u[obj].sum(0), u[fa].sum(0)]))
            acc[keys[x["id"]]][m] = acc[keys[x["id"]]].get(m, 0) + d[m][5]
        per[x["id"]] = d
    out = {}
    for x in X:
        r = []
        for m in mods:
            u, obj, fa, hi, valid, own = per[x["id"]][m]; A_ = acc[keys[x["id"]]][m] - own
            if A_[0].norm() < 1e-6 or A_[1].norm() < 1e-6:
                r.append([float("nan")] * 3); continue
            po, pf = F.normalize(A_[0], dim=0), F.normalize(A_[1], dim=0); so = u @ po; sd = so - u @ pf; nh = hi & ~obj
            r.append([auc(so[obj & hi], so[nh]), auc(sd[obj & hi], sd[nh]), auc(so[obj], so[valid & ~obj])])
        out[x["id"]] = r
    np.savez(W / "scan15.npz", mods=np.array(mods), ids=np.array(list(out)), auc=np.array(list(out.values())))
    print(f"[d102:scan15] {len(out)} items, {len(mods)} modules", flush=True)


# ---------------------------------------------------------------- report
def report(a):
    import jc_sd94 as S94
    X = B.dev_items(); L = ["# Run 102: why the gate fails on Flux (diagnostic, dev94[::2]; `PLAN.md`)\n"]
    P = {}
    for bb, d in (("SD 1.5", "p15"), ("Flux", "pfx")):
        Z = {x["id"]: np.load(W / d / f"{x['id']}.npz") for x in X if (W / d / f"{x['id']}.npz").exists()}
        P[bb] = Z
    ids = [x["id"] for x in X if all(x["id"] in P[b] for b in P)]; it = [x for x in X if x["id"] in ids]
    E = S94.Cols(it, a.boot)
    L.append(f"{len(ids)} items scored by both backbones. Score = the dev metric (class-macro mIoU at 0.55, guided filter, mean of columns).\n")
    L += ["## 1. Final masks: gate, and what a perfect gate could do\n",
          "Oracle seeds use the truth (label-using): `or_obj` keeps the seed only on the object (perfect gate); `or_oth` removes the "
          "seed on other annotated objects; `or_bg` removes it on background. All go through the same walk. FP/FN pixel counts are shown as multiples of the ungated true-positive pixels.\n",
          "| Backbone | " + " | ".join(MAPS) + " | FP on other objects (none / gate) | FP on background (none / gate) | FN (none / gate) |",
          "|---|" + "---:|" * (len(MAPS) + 3)]
    for bb, Z in P.items():
        fc = np.stack([Z[i]["fc"] for i in ids]).astype(float)                    # [n, maps, 4]
        sc = [E.score(np.stack([fc[:, j, 0], fc[:, j, 1] + fc[:, j, 2], fc[:, j, 3]], 1)) for j in range(len(MAPS))]
        tot = fc.sum(0)
        L.append(f"| {bb} | " + " | ".join(f"{100 * v:.1f}" for v in sc) +
                 " | " + " | ".join(f"{tot[0, k] / tot[0, 0]:.2f} / {tot[1, k] / tot[0, 0]:.2f}" for k in (1, 2, 3)) + " |")
    L += ["\n## 2. Where the seed's mass is (mean share over items)\n", "| Backbone | seed | object | other objects | background |", "|---|---|---:|---:|---:|"]
    for bb, Z in P.items():
        sh = np.stack([Z[i]["shares"] for i in ids])
        for j, lab in enumerate(("ungated", "gated")):
            L.append(f"| {bb} | {lab} | " + " | ".join(f"{v:.3f}" for v in np.nanmean(sh[:, j], 0)) + " |")
    L += ["\n## 3. Is the gate map right? AUC (0.5 = chance)\n",
          f"High-seed = ungated seed ≥ {HI}: there the gate must keep the object and remove the rest (its actual job).\n",
          "| Backbone / gate | object vs other objects | object vs background | high-seed: object vs not |", "|---|---:|---:|---:|"]
    for bb, Z in P.items():
        g = np.stack([Z[i]["gauc"] for i in ids if not Z[i]["nofit"]])
        L.append(f"| {bb}, the gate used | " + " | ".join(f"{v:.3f}" for v in np.nanmean(g, 0)) + " |")
    V = defaultdict(list)
    for i in ids:
        z = P["Flux"][i]
        for v, r in zip(z["vars"], z["vauc"]):
            V[f"Flux {v}"].append(r)
        z = P["SD 1.5"][i]
        for v, r in zip(z["mods"], z["mauc"]):
            V[f"SD 1.5 {v}"].append(r)
    for k in sorted(V):
        L.append(f"| {k} | " + " | ".join(f"{v:.3f}" for v in np.nanmean(np.array(V[k]), 0)) + " |")
    if (W / "scan15.npz").exists() and (W / "scan2").exists():
        L += ["\n## 4. Could any layer separate them? Leave-one-out class prototypes (label-using upper bound)\n",
              "hi: AUC among high-seed tokens of cos(token, object prototype); hi-fa: the same with cos(token, false-activation prototype) "
              "subtracted (object profile vs false-activation negatives, as the gate); all: AUC over all tokens of cos(token, object prototype).\n",
              "| Backbone | layer | feature | hi | hi-fa | all |", "|---|---|---|---:|---:|---:|"]
        z = np.load(W / "scan15.npz"); a15 = np.nanmean(z["auc"], 0)
        for m, r in zip(z["mods"], a15):
            L.append(f"| SD 1.5 | {m} | q | " + " | ".join(f"{v:.3f}" for v in r) + " |")
        S2 = np.stack([np.load(f)["auc"] for f in sorted((W / "scan2").glob("*.npz"))]); m2 = np.nanmean(S2, 0)
        rows = [(FX_BLOCKS[b], FEATS[j], m2[b, j]) for b in range(len(FX_BLOCKS)) for j in range(len(FEATS))]
        for b, f, r in rows:
            L.append(f"| Flux | {b} | {f} | " + " | ".join(f"{v:.3f}" for v in r) + " |")
        best = sorted(rows, key=lambda r: -r[2][1])[:8]
        L.append("\nBest Flux layers by hi-fa: " + "; ".join(f"{b}/{f} {r[1]:.3f}" for b, f, r in best))
    txt = "\n".join(L) + "\n"; print(txt); OUT.mkdir(parents=True, exist_ok=True); (OUT / "result.md").write_text(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("probe15", "probefx", "scanfx", "scan15", "report"))
    ap.add_argument("--stage", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--boot", type=int, default=200)
    a = ap.parse_args(); W.mkdir(parents=True, exist_ok=True)
    {"probe15": probe15, "probefx": probefx, "scanfx": scanfx, "scan15": scan15, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
