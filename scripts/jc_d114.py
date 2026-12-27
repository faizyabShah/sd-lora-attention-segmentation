#!/usr/bin/env python3
"""Run 114 (runs/114_paper2_tables/PLAN.md): paper 2's component, gate-design, reference-photo and OVAM-token rows,
regenerated with the adopted method (run 94, SD 1.5: head-normalised MK4 gate, p5q1F, gate source 8 x 8 + up_blocks.1,
seed t100 r8-16-64, walk tau 0.8 alpha 0.8, R2, guided filter, 0.55), one capture per item.

ctxdump (GPU)  context negatives: for every reference photo of run 92 (own word), queries of the low-res modules whose attention
               to the own word is below the photo's median, a seeded random 10 % of N  -> <W>/ctx/<img>.npz
prof100 (GPU)  positives for 100 reference photos per COCO class (run 42's caption-matched photos, rank < 100): the top 10 %
               attended queries of the class word at the low-res modules (run 92's recipe) -> <W>/p100/<id>.npz
fit     (GPU)  head-feature fits for the gate modules (mid_block + up_blocks.1): centroids K in {1, 2, 4, 8, 16} on the same
               F-filtered false activations; context negatives (K 4, no F); profiles from 5 / 100 photos
                                                                               -> <W>/fit/m<i>.pt
eval    (GPU)  --src voc|coco|context|gvoc|gcoco: one t100 pass per item; arms below (Context: n and ours only); props seed / V0 / D1 / R2 -> <W>/cap_<dom>_<set>/
score:  run 66's scorer, D166_WORK=<W> D166_GUIDED=V0,R2 D166_CRF=V0,R2 D166_CRF_SEEDS=ours
report  (CPU)                                                                  -> OUT/result.md
Arms (seed modules r8-16-64, gamma 1, gain 4; gate = consensus over the gate modules unless said):
  n      no gate                                  ours   the method (= run 94's SD 1.5 NEGATE)
  each   each seed module gated by its own gate, no consensus (64 x 64 modules have no gate and stay ungated)
  all    consensus over all 11 low-res modules     noF   negatives without the F filter      nohead  raw concat features
  none   object profile only (cosine, min-max)     ctx   context negatives                   K1 K2 K8 K16  centroids
  R5 R100  profiles from 5 / 100 reference photos (negatives unchanged)
  tok-n tok  OVAM's released token instead of the word (generated sets), without / with the same gate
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
import jc_sd94 as S4                                                      # noqa: E402

CACHE = Path("/home/shafa/sg_comp")
W = Path(os.environ.get("D114_WORK", str(CACHE / "jc_d114"))); OUT = ROOT / os.environ.get("D114_OUT", "runs/114_paper2_tables")
W94 = CACHE / "jc_sd94"; W92 = CACHE / "jc_sd92"; BB = "sd15"; T = 100; SEED = 114; FIT = "p5q1F"
TOKENS = ROOT / "configs/ovam/tokens_VOC.npy"
GATE_MI = (4, 5, 6, 7)                                                    # mid_block, up_blocks.1 x 3 (the 8+up16 source)
KS = (1, 2, 4, 8, 16)
REAL_ARMS = ("n", "ours", "each", "all", "noF", "nohead", "none", "ctx", "K1", "K2", "K8", "K16", "R5", "R100")
TOK_ARMS = ("tok-n", "tok")
FULL_PROPS = ("n", "ours", "tok-n", "tok")                               # arms that also get seed / V0 / D1


def jload(p):
    return json.loads(Path(p).read_text())


def method():
    a = dict(jload(W94 / BB / "choice2.json")["arm"]); a["tg"] = tuple(a["tg"])
    assert (a["t"], a["fam"], a["src"], a["kind"], a["gamma"], a["tau"], a["alpha"], a["gain"]) == (100, "r8-16-64", "8+up16", "mk4", 1.0, 0.8, 0.8, 4.0), a
    return a


# ---------------------------------------------------------------- dumps
def _setup():
    import jc_ov42 as O, jc_ours44 as O44, jc_trio as T_
    import jc_realvoc as R
    pipe, rec, graphs = S92.backbone(BB); rec.pair = set(); Wm = R.word_map()
    low = [m for m in rec.ca_order if S92.side_of(m) < 64]; assert len(low) == 11
    words = sorted(set(O.CLS80) | set(O44.NEW)); K = T_.class_keys({"pipe": pipe, "ca_modules": low}, words)
    return pipe, rec, Wm, low, K


def ctxdump(a):
    import torch
    import torch.nn.functional as F
    from PIL import Image
    import jc_lab76 as L76
    import jc_ov42 as O, jc_ours44 as O44
    pipe, rec, Wm, low, K = _setup(); pd = W92 / BB / f"t{T}" / "prof"
    J = sorted(jload(S92.W90 / "jobs.json"), key=lambda x: int(x["img"]))[a.shard::a.num_shards][: a.limit or None]
    out = W / "ctx"; out.mkdir(parents=True, exist_ok=True); nchk = 0
    with torch.no_grad():
        for x in J:
            o = out / f"{x['img']}.npz"
            if o.exists():
                continue
            w = x["own"]; pw = w if w in O44.SYN44 else O.pword(w, Wm); own = [v for v in (x["pos42"], x["pos44"]) if v]
            L76.one_pass(BB, pipe, rec, np.asarray(Image.open(O.COCO / x["path"]).convert("RGB")), f"A photograph of a {pw}", pw, T, S92.PX)
            d = {"modules": np.array(low)}; g = torch.Generator(device="cpu").manual_seed(SEED * 100003 + int(x["img"]))
            for mi, m in enumerate(low):
                q = F.normalize(rec.q[m].permute(1, 0, 2).reshape(rec.q[m].shape[1], -1), dim=-1); N = q.shape[0]
                for v in own:
                    at = O.word_attn(rec, K, v, m); below = torch.nonzero(at < at.median()).flatten().cpu()
                    k = max(1, round(0.10 * N)); pick = below[torch.randperm(len(below), generator=g)[:k]]
                    d[f"c.{v}.{mi:02d}"] = q[pick.to(q.device)].cpu().numpy().astype(np.float16)
                    if nchk < 3 and (pd / f"{x['img']}.npz").exists():     # same pass as run 92's profile: top tokens must agree
                        zp = np.load(pd / f"{x['img']}.npz"); kp = f"p.{v}.{mi:02d}"
                        if kp in zp.files:
                            # order of near-tied tokens can differ across GPUs: compare as sets (best cosine per stored row)
                            top = q[at.topk(zp[kp].shape[0]).indices].float().cpu().numpy(); ref = zp[kp].astype(np.float32)
                            cs_ = (ref @ top.T).max(1); fr = float((cs_ > 0.99).mean()); assert fr > 0.8, fr
                            if mi == len(low) - 1:
                                print(f"  check vs run 92 profile queries: {fr:.2f} of stored rows matched (cos > 0.99)", flush=True); nchk += 1
            tmp = o.with_name(o.stem + ".tmp.npz"); np.savez(tmp, **d); os.replace(tmp, o); rec.clear()
            print(f"[d114:ctx] {x['img']} {own}", flush=True)


def prof100(a):
    import torch
    import torch.nn.functional as F
    from PIL import Image
    import jc_lab76 as L76
    import jc_ov42 as O
    pipe, rec, Wm, low, K = _setup()
    it = sorted([x for x in jload(O.WORK / "items_prof.json")["items"] if x["rank"] < 100], key=lambda x: (x["cls"], x["rank"]))
    it = it[a.shard::a.num_shards][: a.limit or None]; out = W / "p100"; out.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for x in it:
            o = out / f"{x['id']}.npz"
            if o.exists():
                continue
            pw = O.pword(x["cls"], Wm)
            L76.one_pass(BB, pipe, rec, np.asarray(Image.open(O.COCO / x["path"]).convert("RGB")), f"A photograph of a {pw}", pw, T, S92.PX)
            d = {"modules": np.array(low), "cls": x["cls"], "rank": x["rank"]}
            for mi, m in enumerate(low):
                q = F.normalize(rec.q[m].permute(1, 0, 2).reshape(rec.q[m].shape[1], -1), dim=-1); N = q.shape[0]
                idx = O.word_attn(rec, K, x["cls"], m).topk(max(1, round(S92.TOP_POS * N))).indices
                d[f"p.{mi:02d}"] = q[idx].cpu().numpy().astype(np.float16)
            tmp = o.with_name(o.stem + ".tmp.npz"); np.savez(tmp, **d); os.replace(tmp, o); rec.clear()
            print(f"[d114:p100] {x['id']} {x['cls']} rank {x['rank']}", flush=True)


# ---------------------------------------------------------------- fits
def fit(a):
    """gate modules only; head features (run 93 'head': per-head unit split of the unit concat query)."""
    import torch
    import torch.nn.functional as F
    import jc_mneg as M
    import jc_ov42 as O
    dev = "cuda" if torch.cuda.is_available() else "cpu"; pd = W92 / BB / f"t{T}" / "prof"
    J = sorted(jload(S92.W90 / "jobs.json"), key=lambda x: int(x["img"]))
    fs = [pd / f"{x['img']}.npz" for x in J]; cs = [W / "ctx" / f"{x['img']}.npz" for x in J]
    if a.smoke:
        keep = [i for i in range(len(J)) if fs[i].exists() and cs[i].exists()][:150]; J = [J[i] for i in keep]; fs = [fs[i] for i in keep]; cs = [cs[i] for i in keep]
    assert all(f.exists() for f in fs + cs), "profile or context dumps missing"
    P100 = defaultdict(list)                                              # cls -> [(rank, file)]
    for x in jload(O.WORK / "items_prof.json")["items"]:
        if x["rank"] < 100 and (W / "p100" / f"{x['id']}.npz").exists():
            P100[x["cls"]].append((x["rank"], W / "p100" / f"{x['id']}.npz"))
    rank42 = {x["id"]: x["rank"] for x in jload(O.WORK / "items_prof.json")["items"]}
    mods = [str(v) for v in np.load(fs[0])["modules"]]; od = W / "fit"; od.mkdir(parents=True, exist_ok=True)
    F93 = S93.Fits(BB, {(T, "head", FIT)}); P93 = F93[(T, "head", FIT)]
    for mi in (GATE_MI if not a.mods else [int(v) for v in a.mods.split(",")]):
        m = mods[mi]; o = od / f"m{mi:02d}.pt"
        if o.exists():
            continue
        torch.manual_seed(SEED); np.random.seed(SEED)
        N = S92.side_of(m) ** 2; kp, kq = max(1, round(0.05 * N)), max(1, round(0.01 * N)); H = 8; t0 = time.perf_counter()
        pos = defaultdict(list); neg = defaultdict(list); ctx = defaultdict(list); prank = defaultdict(list)
        for j, (f, c) in enumerate(zip(fs, cs)):
            z = np.load(f)
            for k in z.files:
                if k.endswith(f".{mi:02d}"):
                    kind, v, _ = k.split(".")
                    if kind == "p":
                        pos[v].append(z[k][:kp]); r_ = rank42.get(J[j]["id42"]) if v == J[j]["pos42"] else None; prank[v].append(r_)
                    else:
                        neg[v].append(z[k][:kq])
            zc = np.load(c)
            for k in zc.files:
                if k.endswith(f".{mi:02d}"):
                    ctx[k.split(".")[1]].append(zc[k])
        hf = lambda L: S93.heads_split(torch.from_numpy(np.concatenate(L).astype(np.float32)).to(dev), H)
        res = {"K": {K: {} for K in KS}, "ctx": {}, "mo": {}, "mo5": {}, "mo100": {}, "n100": {}, "module": m, "chk": {}}
        for v in sorted(pos):
            Pf = hf(pos[v]); mo = Pf.mean(0); mon = F.normalize(mo, dim=0); res["mo"][(v, m)] = mo.cpu()
            dm = float((mo.cpu() - P93["mo"][(v, m)].float().cpu()).abs().max()) if (v, m) in P93["mo"] else float("nan"); res["chk"][v] = dm
            rk = prank[v]
            if all(r_ is not None for r_ in rk):                              # COCO class: 5 = the five best-ranked photos
                order = np.argsort(rk); res["mo5"][(v, m)] = hf([pos[v][i] for i in order[:5]]).mean(0).cpu()
            if v in P100:
                L100 = [np.load(f_)[f"p.{mi:02d}"][:kp] for _, f_ in sorted(P100[v])[:100]]
                res["mo100"][(v, m)] = hf(L100).mean(0).cpu(); res["n100"][v] = len(L100)
            if v in neg:
                X = F.normalize(hf(neg[v]), dim=1); tau = float((F.normalize(Pf, dim=1) @ mon).median()); kk = (X @ mon) < tau
                X = X[kk] if int(kk.sum()) > 0 else X
                for K in KS:
                    res["K"][K][(v, m)] = M.cluster(X, K)[0].cpu()
            if v in ctx:
                res["ctx"][(v, m)] = M.cluster(F.normalize(hf(ctx[v]), dim=1), 4)[0].cpu()
        k4 = [float((res["K"][4][k] - P93["neg"][k][4].float().cpu()).abs().max()) for k in res["K"][4] if k in P93["neg"] and res["K"][4][k].shape == P93["neg"][k][4].shape]
        tmp = o.with_name(o.stem + ".tmp.pt"); torch.save(res, tmp); os.replace(tmp, o)
        print(f"[d114:fit] module {mi} ({m}) {len(pos)} words; profiles vs run 93 max {np.nanmax(list(res['chk'].values())):.1e}; "
              f"K4 centroids vs run 93 max {max(k4) if k4 else float('nan'):.1e} ({len(k4)} words); 5-photo {len(res['mo5'])}, "
              f"100-photo {len(res['mo100'])} (min {min(res['n100'].values()) if res['n100'] else 0}); ctx {len(res['ctx'])}; "
              f"{time.perf_counter() - t0:.0f}s", flush=True)


class Fits114:
    def __init__(self):
        import torch
        import jc_mneg as M
        f93 = S93.Fits(BB, {(T, "head", FIT), (T, "head", "p5q1N"), (T, "raw", FIT)})
        self.head = f93[(T, "head", FIT)]; self.noF = f93[(T, "head", "p5q1N")]; self.raw = f93[(T, "raw", FIT)]
        self.x = {}
        for p in sorted((W / "fit").glob("m*.pt")):
            if ".tmp" in p.name:
                continue
            z = torch.load(p, weights_only=False)
            for k in ("ctx", "mo5", "mo100"):
                self.x.setdefault(k, {}).update({kk: v.to(M.DEV) for kk, v in z[k].items()})
            for K in KS:
                self.x.setdefault(f"K{K}", {}).update({kk: v.to(M.DEV) for kk, v in z["K"][K].items()})
        assert self.x, "no run 114 fits"


def gates(fits, arm, key, low, U, H):
    """per-module gate of an arm design for every low-res module that has the needed fit -> {m: [N]}"""
    import torch.nn.functional as F
    out = {}
    for m in low:
        h = S93.heads_split(U[m], H[m]); g = None; mo = fits.head["mo"].get((key, m)); C4 = fits.head["neg"].get((key, m))
        if arm in ("ours", "each", "all", "tok"):
            g = None if mo is None or C4 is None else S93.g_multi(h, mo, C4[4], 4.0)
        elif arm == "noF":
            P = fits.noF; mo_, C = P["mo"].get((key, m)), P["neg"].get((key, m)); g = None if mo_ is None or C is None else S93.g_multi(h, mo_, C[4], 4.0)
        elif arm == "nohead":
            P = fits.raw; mo_, C = P["mo"].get((key, m)), P["neg"].get((key, m)); g = None if mo_ is None or C is None else S93.g_multi(U[m], mo_, C[4], 4.0)
        elif arm == "none":
            if mo is not None:
                c = F.normalize(h, dim=1) @ F.normalize(mo, dim=0); g = (c - c.min()) / (c.max() - c.min()).clamp(min=1e-12)
        elif arm == "ctx":
            C = fits.x["ctx"].get((key, m)); g = None if mo is None or C is None else S93.g_multi(h, mo, C, 4.0)
        elif arm in ("K1", "K2", "K8", "K16"):
            C = fits.x[arm].get((key, m)); g = None if mo is None or C is None else S93.g_multi(h, mo, C, 4.0)
        elif arm in ("R5", "R100"):
            mo_ = fits.x["mo" + arm[1:]].get((key, m)); g = None if mo_ is None or C4 is None else S93.g_multi(h, mo_, C4[4], 4.0)
        if g is not None:
            out[m] = g
    return out


def compute(pipe, rec, fits, img, key, word, arms, token=None):
    """-> {arm: {prop: [4096]}}"""
    import torch
    import torch.nn.functional as F
    import jc_lab76 as L76
    c = method(); prompt = f"A photograph of a {word}"; side_of = S92.side_of
    with torch.no_grad():
        rec.pair = set(S93.L_UP3); L76.one_pass(BB, pipe, rec, img, prompt, word, T, S92.PX)
        order = list(rec.ca_order); side = {m: side_of(m) for m in order}; low = [m for m in order if side[m] < 64]
        U = {m: F.normalize(rec.q[m].permute(1, 0, 2).reshape(rec.q[m].shape[1], -1), dim=-1) for m in low}
        H = {m: rec.q[m].shape[0] for m in low}; CA = {m: rec.ca[m].float().clone() for m in order}
        PQ = [rec.pair_qk[m] for m in S93.L_UP3]; CT = None
        if token is not None:                                              # OVAM token column (run 86's form): softmax over [<SoT>, token]
            CT = {}
            for m in order:
                mod = pipe.unet.get_submodule(m); st = token.to(mod.to_k.weight.dtype)
                if getattr(mod, "norm_cross", None):
                    st = mod.norm_encoder_hidden_states(st)
                kt = mod.to_k(st).reshape(1, 2, mod.heads, -1).permute(0, 2, 1, 3)[0].float()
                CT[m] = (rec.q[m].float() @ kt.transpose(-1, -2) * rec.scale[m]).softmax(-1)[..., 1].mean(0)
        rec.clear()
        ms = [m for m in order if side[m] in S92.res_set(c["fam"])]; sel = S4.sel_modules(c["src"], low); seeds = {}; gc = {}; nog = []
        for arm in arms:
            base = "ours" if arm in ("each", "all", "tok") else arm
            if base not in gc and arm not in ("n", "tok-n"):
                gc[base] = gates(fits, base, key, low, U, H)
            src = CT if arm.startswith("tok") else CA; G = None
            if arm in ("n", "tok-n"):
                Gm = {}
            elif arm == "each":
                Gm = {m: gc["ours"][m] for m in ms if m in gc["ours"]}
            else:
                g = gc[base]; s_ = [m for m in (low if arm == "all" else sel) if m in g]
                Gm = L76.consensus(g, s_, {m: side[m] for m in ms}, 64) if s_ else {}
            if not Gm and arm not in ("n", "tok-n"):
                nog.append(arm)                                            # no fit for this word: the arm falls back to no gate
            v = 0
            for m in ms:
                a_ = src[m] * Gm[m].clamp(0, 1) ** float(c["gamma"]) if m in Gm else src[m]
                v = v + F.interpolate(a_.reshape(1, 1, side[m], side[m]), size=(64, 64), mode="bilinear", align_corners=False)[0, 0]
            seeds[arm] = S92.mm((v / len(ms)).reshape(-1))
        S = torch.stack([seeds[a_] for a_ in arms])
        Gr = S92.graph(PQ, float(c["tau"])); R2 = S92.r2(Gr, S, float(c["alpha"]))
        fi = [i for i, a_ in enumerate(arms) if a_ in FULL_PROPS]
        D1 = S92.mm(S92.walk(Gr, S[fi], float(c["alpha"]))); del Gr
        G1 = S92.graph(PQ, 1.0); x = S[fi].float().T[None].expand(G1.shape[0], -1, -1).contiguous()
        V0 = S92.mm(torch.bmm(G1, torch.bmm(G1, x)).mean(0).T); del G1
    out = {a_: {"R2": R2[i]} for i, a_ in enumerate(arms)}; out["_nogate"] = nog
    for j, i in enumerate(fi):
        out[arms[i]].update(seed=S[i], D1=D1[j], V0=V0[j])
    torch.cuda.empty_cache()
    return out


def eval_(a):
    import torch
    import jc_realvoc as R
    pipe, rec = S93.backbone(BB); fits = Fits114(); Wm = R.word_map()
    dom = "real" if a.src in ("voc", "coco", "context") else "gen"; s = a.src if dom == "real" else a.src[1:]
    arms = ("n", "ours") if a.src == "context" else REAL_ARMS + (TOK_ARMS if dom == "gen" else ())   # Context: Table 3 rows only
    released = np.load(TOKENS, allow_pickle=True).item() if dom == "gen" else None
    if released is not None:
        with torch.inference_mode():
            empty = pipe.tokenizer("", return_tensors="pt").input_ids.to(pipe.device); sot = pipe.text_encoder(empty)[0][0, 0].float()
    out = W / f"cap_{dom}_{s}"; out.mkdir(parents=True, exist_ok=True); ref = W94 / BB / "eval" / f"cap_{dom}_{s}"; nchk = 0
    for x in S92.eval_items(a):
        o = out / f"{x['id']}.npz"
        if o.exists():
            continue
        t0 = time.perf_counter(); img, key, word, cls = S92.eval_image(a.src, x, Wm); tok = None
        if released is not None:
            tk = released.get(cls.replace(" ", "-"))
            assert tk is not None, cls
            tok = torch.stack((sot, torch.from_numpy(np.asarray(tk, np.float32)).to(pipe.device)))[None]
        res = compute(pipe, rec, fits, img, key, word, arms, tok)
        names = [f"{k}|{p}" for k in arms for p in ("seed", "V0", "D1", "R2") if p in res[k]]
        arr = np.stack([res[n.split("|")[0]][n.split("|")[1]].float().cpu().numpy().reshape(64, 64) for n in names]); assert np.isfinite(arr).all()
        extra = {"cls": cls, "nogate": np.array(res["_nogate"], dtype="U8")}
        if dom == "real":
            extra["area"] = float(x["area"])
        else:
            z = np.load(x["gen"]); extra.update(truth=z["truth"], image=z["image"], half=z["half"], wi=z["wi"])
        if nchk < 5 and (ref / f"{x['id']}.npz").exists():               # n / ours must reproduce run 94's SD 1.5 capture (seeds)
            zr = np.load(ref / f"{x['id']}.npz"); rn = [str(v) for v in zr["names"]]
            for mine, theirs in (("n|seed", "new-n|seed"), ("ours|seed", "new-g|seed")):
                d_ = float(np.abs(arr[names.index(mine)] - zr["maps"][rn.index(theirs)].astype(np.float32)).max())
                print(f"  check {mine} vs run 94 {theirs}: {d_:.1e}", flush=True); assert d_ < 0.05
            nchk += 1
        tmp = o.with_name(o.stem + ".tmp.npz")
        np.savez(tmp, maps=arr.astype(np.float16), names=np.array(names), **extra); os.replace(tmp, o)
        print(f"[d114:{a.src}] {x['id']} {cls} {time.perf_counter() - t0:.1f}s" + (f" ungated: {res['_nogate']}" if res["_nogate"] else ""), flush=True)


# ---------------------------------------------------------------- report
def report(a):
    import jc_score44 as S44
    from jc_ladder70 import Set
    from jc_real44 import VOC20
    THRG = [round(float(v), 3) for v in S44.THR]; th = THRG.index(0.55)
    D30, H30 = S93.split30()

    def ld(d):
        fs = sorted(f for f in d.glob("*.npz") if ".tmp" not in f.name) if d.exists() else []
        return {f.stem: np.load(f) for f in fs}
    cols = {}
    for dom, s, nm in (("gen", "voc", "VOC-Sim"), ("gen", "coco", "COCO-Cap"), ("real", "voc", "VOC val"), ("real", "context", "Context"), ("real", "coco", "COCO")):
        Z = ld(W / f"scores_{dom}_{s}")
        if not Z:
            print("skip", nm); continue
        ids = sorted(Z); cls = np.array([str(Z[i]["cls"]) for i in ids]); grp = np.array([str(Z[i]["img"]) for i in ids])
        subs = [(nm, np.ones(len(ids), bool))]
        if nm == "Context":
            subs += [("Context held-out 30", np.isin(cls, H30))]
        if nm == "COCO":
            subs = [("COCO VOC cl.", np.isin(cls, VOC20)), ("COCO other 60", ~np.isin(cls, VOC20)), ("COCO held-out 30", np.isin(cls, H30)), ("COCO", np.ones(len(ids), bool))]
        if dom == "gen":
            wi = np.array([bool(Z[i]["wi"]) for i in ids]); subs += [(f"{nm} word in", wi), (f"{nm} word not in", ~wi)]
        for lab, sl in subs:
            if sl.sum():
                keys = [k for k in Z[ids[0]].files if "|" in k]
                cols[lab] = (Set(cls[sl], grp[sl], a.boot, seed=SEED),
                             {k: np.stack([Z[i][k] if Z[i][k].ndim == 1 else Z[i][k][th] for i, keep in zip(ids, sl) if keep]) for k in keys})
    # threshold-curve and per-class source arrays for the paper figures
    L = ["# Run 114: paper 2 tables regenerated with the adopted method (`PLAN.md`)\n",
         f"Class-macro mIoU (%) at 0.55; one capture per item per column; photo / image bootstrap ({a.boot}).\n"]

    def cell(lab, k):
        S, V = cols[lab]
        return f"{100 * S.miou(V[k]):.1f}" if k in V else "–"

    def diff(lab, x, y):
        S, V = cols[lab]
        if x not in V or y not in V:
            return "–"
        d = S.boot(V[x]) - S.boot(V[y])
        return f"{100 * (S.miou(V[x]) - S.miou(V[y])):+.1f} [{100 * np.nanpercentile(d, 2.5):+.1f}, {100 * np.nanpercentile(d, 97.5):+.1f}]"
    tabs = {
        "Components (Table 5)": [("Cross-attention seed", "n|seed|raw"), ("+ re-seeded walk", "n|R2|raw"), ("+ per-module gate", "each|R2|raw"),
                                 ("+ low-res consensus", "ours|R2|raw"), ("+ edge-aware filter (method)", "ours|R2|g"), ("DenseCRF instead of filter", "ours|R2|crf"),
                                 ("two self-attention steps", "ours|V0|raw"), ("walk without re-seeding", "ours|D1|raw"), ("two steps + filter", "ours|V0|g"),
                                 ("two steps + DenseCRF", "ours|V0|crf"), ("no gate, filter", "n|R2|g"), ("negatives without F filter", "noF|R2|g"),
                                 ("raw (not head-normalised) features", "nohead|R2|g")],
        "Gate design (Table 6)": [("none (object profile only)", "none|R2|g"), ("context of reference photos", "ctx|R2|g"), ("false activations (ours)", "ours|R2|g"),
                                  ("K 1", "K1|R2|g"), ("K 2", "K2|R2|g"), ("K 4 (ours)", "ours|R2|g"), ("K 8", "K8|R2|g"), ("K 16", "K16|R2|g"),
                                  ("each module separately", "each|R2|g"), ("consensus, all low-res modules", "all|R2|g"), ("consensus, 8x8 + up16 (ours)", "ours|R2|g"),
                                  ("no gate", "n|R2|g")],
        "Reference photos (Table 4)": [("no gate", "n|R2|g"), ("per-module gate, 20", "each|R2|g"), ("consensus, 5 photos", "R5|R2|g"),
                                       ("consensus, 20 photos (method)", "ours|R2|g"), ("consensus, 100 photos", "R100|R2|g")],
        "OVAM token (Table 2)": [("word, no gate", "n|R2|g"), ("word, method", "ours|R2|g"), ("token, no gate", "tok-n|R2|g"), ("token, gate", "tok|R2|g")],
    }
    for t_, rows in tabs.items():
        cs = [c_ for c_ in cols if any(k in cols[c_][1] for _, k in rows)]
        L += [f"\n## {t_}\n", "| | " + " | ".join(cs) + " |", "|---|" + "---:|" * len(cs)]
        for lab, k in rows:
            L.append(f"| {lab} (`{k}`) | " + " | ".join(cell(c_, k) for c_ in cs) + " |")
        L += ["\nDifferences from the method (or as named) [95%]:\n", "| | " + " | ".join(cs) + " |", "|---|" + "---|" * len(cs)]
        for lab, k in rows:
            ref = "n|R2|g" if t_.startswith("OVAM") and k.startswith("tok-n") else ("ours|R2|g" if not t_.startswith("OVAM") or k != "tok|R2|g" else "ours|R2|g")
            if k != ref:
                L.append(f"| {lab} − `{ref}` | " + " | ".join(diff(c_, k, ref) for c_ in cs) + " |")
    L += ["\n## Gate gain (method − no gate) [95%]\n", "| | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols),
          "| ours − n (filter) | " + " | ".join(diff(c_, "ours|R2|g", "n|R2|g") for c_ in cols) + " |",
          "| tok − tok-n | " + " | ".join(diff(c_, "tok|R2|g", "tok-n|R2|g") for c_ in cols) + " |"]
    txt = "\n".join(L) + "\n"; print(txt); OUT.mkdir(parents=True, exist_ok=True); (OUT / f"result{a.tag}.md").write_text(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    for c_ in ("ctxdump", "prof100", "fit", "eval", "report"):
        p = sp.add_parser(c_); p.add_argument("--src", choices=["voc", "coco", "context", "gvoc", "gcoco"], default="voc")
        p.add_argument("--shard", type=int, default=0); p.add_argument("--num-shards", type=int, default=1); p.add_argument("--limit", type=int, default=0)
        p.add_argument("--mods", default=""); p.add_argument("--smoke", action="store_true"); p.add_argument("--boot", type=int, default=2000)
        p.add_argument("--tag", default="")
    a = ap.parse_args()
    {"ctxdump": ctxdump, "prof100": prof100, "fit": fit, "eval": eval_, "report": report}[a.cmd](a)
