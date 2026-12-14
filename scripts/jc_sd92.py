#!/usr/bin/env python3
"""Run 92 (runs/92_sd21_settings/PLAN.md; env trdp): which settings make NEGATE work on SD 2.1-base, searched on SD 2.1
itself (run 76 tuned only t, the ungated seed modules and the graph; the gate recipe came from SD 1.5). SD 1.5 gets the
same search as a control. Development photos only (dev92: VOC train, COCO train2017, PASCAL Context train; no held-out-60
class); the test sets are scored once at the end.

items   (CPU)            dev92 items + masks                                             -> <W>/dev92/
prof    (GPU) --bb --t   profile pass over run 90's 2,260 profile photos at noise step t: per photo and low-resolution
                         (8/16/32) cross-attention module, the top-10% queries of each positive word and the top-2%
                         queries of each negative word (fp16, sorted by attention, so smaller fractions are prefixes)
                                                                                         -> <W>/<bb>/t<t>/prof/<img>.npz
fit     (GPU) --bb --t --cfgs base|all   profiles per (p, q, F): object profile = mean of the top-p% positive queries;
                         negatives = top-q% queries; F drops negatives at least as close to the profile as the median
                         positive; 4 spherical k-means centroids (run 42 / 90 code)    -> <W>/<bb>/t<t>/fit_<cfg>.pt
dev     (GPU) --bb --stage 1|2|3 [--t]   R2 walk maps of every arm of the stage on dev92 -> <W>/<bb>/s<k>/maps[_t<t>]/
score   (CPU) --bb --stage  guided filter (run 66), counts at 0.45-0.65                  -> <W>/<bb>/s<k>/scores/
select  (CPU) --bb --stage  rule of PLAN.md                     -> <W>/<bb>/choice<k>.json, runs/92_sd21_settings/stage<k>_<bb>.md
eval    (GPU) --bb --src voc|context|coco|gvoc|gcoco   old (run 76 / paper) and new settings, ungated and gated, one pass
                         per item and t, run 66 format                      -> <W>/<bb>/eval/cap_{real|gen}_<set>/<id>.npz
        scored with jc_d166.py score (D166_WORK=<W>/<bb>/eval D166_GUIDED=R2 D166_CRF=)
report  (CPU)                                                                            -> runs/92_sd21_settings/result.md
"""
from __future__ import annotations

import argparse, json, math, os, random, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
CACHE = Path("/home/shafa/sg_comp")
W = Path(os.environ.get("SD92_WORK", str(CACHE / "jc_sd92")))
OUT = ROOT / os.environ.get("SD92_OUT", "runs/92_sd21_settings")
W90 = CACHE / "jc_neg90"
BBS = ("sd21", "sd15")
TS = (50, 100, 200)
FAMS = ("r16", "r8-16", "r16-32", "r8-16-32", "r16-64", "r8-16-64", "r8-16-32-64")
SRCS = ("S8", "S16", "S32", "S8-16", "S16-32", "S8-16-32")
PS, QS, FLT = (2.5, 5, 10), (0.5, 1, 2), ("N", "F")
FITS = tuple(f"p{p:g}q{q:g}{f}" for p in PS for q in QS for f in FLT)
GAMMAS, TAUS, ALPHAS = (0.5, 1.0, 2.0), (0.4, 0.5, 0.6, 0.8, 1.0), (0.8, 0.9, 0.95)
THRS = (0.45, 0.475, 0.5, 0.525, 0.55, 0.575, 0.6, 0.625, 0.65)
I55 = THRS.index(0.55)
NIT, RESEED, PX = 60, 0.55, 512
TOP_POS, TOP_NEG = 0.10, 0.02          # stored fractions (largest of PS / QS)
MARGIN = 0.005
COLS = ("voc", "coco", "context")
NPH = {"voc": 100, "coco": 110, "context": 50}
SEED = 92
INC = {"sd21": dict(t=50, fam="r8-16", src="S8-16-32", fit="p5q1N", gamma=1.0, tau=0.6, alpha=0.9),       # run 76
       "sd15": dict(t=100, fam="r8-16-64", src="S8-16", fit="p5q1N", gamma=1.0, tau=0.6, alpha=0.9)}      # paper 2 (no F)
SMOKE_WORDS = ("dog", "person", "grass")


# ---------------------------------------------------------------- small helpers
def side_of(m):
    """cross-attention map side at 512 px from the module name (SD 1.5 / 2.1 UNet layout)."""
    if m.startswith("mid_block"):
        return 8
    kind, b = m.split(".")[0], int(m.split(".")[1])
    return {"down_blocks": (64, 32, 16), "up_blocks": (None, 16, 32, 64)}[kind][b]


def res_set(code):
    return {int(v) for v in code[1:].split("-")}


def name(x):
    f = lambda v: f"{float(v):g}"
    if x["src"] == "none":
        return f"t{x['t']}|{x['fam']}|none|tau{f(x['tau'])}|a{f(x['alpha'])}"
    return f"t{x['t']}|{x['fam']}|{x['src']}|{x['fit']}|g{f(x['gamma'])}|tau{f(x['tau'])}|a{f(x['alpha'])}"


def mm(x):
    lo, hi = x.min(-1, keepdim=True).values, x.max(-1, keepdim=True).values
    return (x - lo) / (hi - lo).clamp_min(1e-12)


def graph(pairs, tau):
    """jc_d166.graph with the temperature as a parameter."""
    import torch
    G = 0
    for q, k in pairs:
        q, k = q.cuda().float(), k.cuda().float()
        G = G + torch.softmax(torch.bmm(q, k.transpose(1, 2)) / (tau * math.sqrt(q.shape[-1])), dim=-1)
    return G / len(pairs)


def walk(G, S, alpha):
    import torch
    x = S.float().T[None].expand(G.shape[0], -1, -1).contiguous(); r = torch.zeros_like(x)
    for n in range(1, NIT + 1):
        x = torch.bmm(G, x); r += (alpha ** n) * x
    return r.mean(0).T


def r2(G, S, alpha):
    """jc_d166.d1_r2 (re-seeding twice at 0.55) with alpha as a parameter -> R2 [B, 4096]"""
    import torch
    r = mm(walk(G, S, alpha))
    for _ in range(2):
        r = mm(walk(G, torch.maximum(S, (r >= RESEED).float()), alpha))
    return r


def fit_file(bb, t, cfg):
    return W / bb / f"t{t}" / f"fit_{cfg}.pt"


def load_fit(bb, t, cfg):
    import torch
    import jc_mneg as M
    z = torch.load(fit_file(bb, t, cfg), weights_only=False)
    return M.to_dev({"mo": z["mo"], "neg": z["neg"]})


def choice(bb, k):
    return json.loads((W / bb / f"choice{k}.json").read_text())


# ---------------------------------------------------------------- the shared map code (dev and eval)
def compute(bb, pipe, rec, graphs, img, key, word, arms, fits):
    """arms: [config dict]; fits: {(t, cfg): profiles on the device}. One UNet pass per t.
    -> {name: (seed [4096], R2 [4096])} on the 64 x 64 walk grid."""
    import torch
    import torch.nn.functional as F
    import jc_lab76 as L76
    import jc_realvoc37 as R37
    out = {}; prompt = f"A photograph of a {word}"
    with torch.no_grad():
        for t in sorted({x["t"] for x in arms}):
            At = [x for x in arms if x["t"] == t]
            L76.one_pass(bb, pipe, rec, img, prompt, word, t, PX)
            side = {m: side_of(m) for m in rec.ca_order}
            assert all(math.isqrt(rec.ca[m].numel()) == side[m] for m in rec.ca_order)
            low = [m for m in rec.ca_order if side[m] < 64]
            Q = {m: F.normalize(rec.q[m].permute(1, 0, 2).reshape(rec.q[m].shape[1], -1), dim=-1) for m in low}   # = jc_realvoc.qbar
            base, S = {}, []
            for x in At:
                ms = [m for m in rec.ca_order if side[m] in res_set(x["fam"])]; G = None
                if x["src"] != "none":
                    if x["fit"] not in base:
                        P = fits[(t, x["fit"])]
                        base[x["fit"]] = {m: g for m in low if (g := R37.g_mk4(P, key, m, Q[m])) is not None}
                    sel = [m for m in low if side[m] in res_set(x["src"]) and m in base[x["fit"]]]
                    G = L76.consensus(base[x["fit"]], sel, {m: side[m] for m in ms}, 64) if sel else None
                s = 0
                for m in ms:
                    v = rec.ca[m].float()
                    if G is not None:
                        v = v * G[m].clamp(0, 1) ** float(x["gamma"])
                    s = s + F.interpolate(v.reshape(1, 1, side[m], side[m]), size=(64, 64), mode="bilinear", align_corners=False)[0, 0]
                S.append(mm((s / len(ms)).reshape(-1)))
            S = torch.stack(S); pairs = [rec.pair_qk[m] for m in graphs["up3"]]
            assert math.isqrt(pairs[0][0].shape[1]) == 64
            for tau in sorted({x["tau"] for x in At}):
                Gr = graph(pairs, tau)
                for alpha in sorted({x["alpha"] for x in At if x["tau"] == tau}):
                    idx = [i for i, x in enumerate(At) if x["tau"] == tau and x["alpha"] == alpha]
                    R = r2(Gr, S[idx], alpha)
                    for j, i in enumerate(idx):
                        out[name(At[i])] = (S[i], R[j])
                del Gr
            rec.clear()
    torch.cuda.empty_cache()
    return out


def backbone(bb):
    import jc_lab76 as L76
    pipe, rec, graphs = L76.load(bb)
    if bb == "sd21":
        import jc_sd21_47 as S
        assert "stable-diffusion-2-1-base" in S.SD21
    return pipe, rec, graphs


# ---------------------------------------------------------------- items
def items(a):
    import jc_lab54 as L
    import jc_ov42 as O
    nph = {"voc": 3, "coco": 3, "context": 2} if a.smoke else NPH
    ex = L.excluded(); md = W / "dev92" / "masks"; md.mkdir(parents=True, exist_ok=True); X = []; info = {}; taken = set()
    for p in ("dev", "conf", "conf2", "conf3", "conf4"):
        taken |= {x["img"].split(":", 1)[1] for x in json.loads((L.W / p / "items.json").read_text())}
    taken |= {x["img"].split(":", 1)[1] for x in json.loads((CACHE / "jc_lab76/dev76/items.json").read_text())}
    ntaken = len(taken)
    keep = {"voc": lambda nm: True, "coco": lambda nm: nm in O.SEEN, "context": lambda nm: nm not in O.UNSEEN}
    vt = sorted(l.strip() for l in open(L.VOC_TRAIN) if l.strip()); random.Random(SEED).shuffle(vt)
    ctx_val = {l.strip() for l in open(L.CTX_VAL) if l.strip()}
    ct = sorted(p.stem for p in L.CTX_SEG.glob("*.png") if p.stem not in ctx_val); random.Random(SEED + 1).shuffle(ct)
    for col, pool in (("voc", vt), ("context", ct)):
        n = k = 0
        while n < nph[col]:
            pid = pool[k]; k += 1
            if pid in ex["pascal"] or pid in taken:
                continue
            Lx = [x for x in L.pascal_items(col, pid, md) if keep[col](x["name"])]
            if Lx:
                X += Lx; n += 1; taken.add(pid)
        info[col] = k
    d = json.loads((O.COCO / "annotations/instances_train2017.json").read_text())
    cat = {c["id"]: O.C2V.get(c["name"], c["name"]) for c in d["categories"]}; imgs = {i["id"]: i for i in d["images"]}
    by = defaultdict(list)
    for an in d["annotations"]:
        by[an["image_id"]].append((cat[an["category_id"]], an))
    pool = sorted(by); random.Random(SEED + 2).shuffle(pool); n = k = 0
    while n < nph["coco"]:
        i = pool[k]; k += 1
        if i in ex["coco"] or str(i) in taken:
            continue
        Lx = [x for x in L.coco_items(i, imgs[i], by[i], md, O.C40, O.C2V, O.CLS80) if keep["coco"](x["name"])]
        if Lx:
            X += Lx; n += 1; taken.add(str(i))
    info["coco"] = k
    assert not any(x["name"] in O.UNSEEN for x in X)
    (W / "dev92" / "items.json").write_text(json.dumps(X, indent=0))
    print(f"excluded photos from earlier labs: {ntaken}", flush=True)
    for col in COLS:
        Lc = [x for x in X if x["col"] == col]
        print(f"dev92 {col}: {len({x['img'] for x in Lc})} photos, {len(Lc)} items ({sum(x['area'] < 0.05 for x in Lc)} small), "
              f"{len({x['name'] for x in Lc})} classes; pool positions scanned {info[col]}", flush=True)


def dev_items(a):
    X = json.loads((W / "dev92" / "items.json").read_text())
    return X[a.shard::a.num_shards][: a.limit or None]


# ---------------------------------------------------------------- profile pass
def prof_jobs(a):
    J = sorted(json.loads((W90 / "jobs.json").read_text()), key=lambda x: int(x["img"]))
    if a.smoke:
        import jc_ours44 as O44
        import jc_realvoc as R
        Wm = R.word_map(); keys = {O44.keyword(x["col"], x["name"], Wm)[0] for x in json.loads((W / "dev92" / "items.json").read_text())}
        keys = keys & set(SMOKE_WORDS) or keys
        pos = [x for x in J if x["pos42"] in keys or x["pos44"] in keys][:8]
        neg = [x for x in J if x not in pos and keys & set(x["neg42"] + x["neg44"])][:16]
        J = pos + neg
    return J[a.shard::a.num_shards][: a.limit or None]


def prof(a):
    import torch
    import torch.nn.functional as F
    from PIL import Image
    import jc_lab76 as L76
    import jc_ov42 as O, jc_ours44 as O44, jc_trio as T
    import jc_realvoc as R
    pipe, rec, graphs = backbone(a.bb); rec.pair = set(); Wm = R.word_map()
    low = [m for m in rec.ca_order if side_of(m) < 64]; assert len(low) == 11
    words = sorted(set(O.CLS80) | set(O44.NEW))
    K = T.class_keys({"pipe": pipe, "ca_modules": low}, words)
    out = W / a.bb / f"t{a.t}" / "prof"; out.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for x in prof_jobs(a):
            o = out / f"{x['img']}.npz"
            if o.exists():
                continue
            t0 = time.perf_counter(); w = x["own"]; pw = w if w in O44.SYN44 else O.pword(w, Wm)
            L76.one_pass(a.bb, pipe, rec, np.asarray(Image.open(O.COCO / x["path"]).convert("RGB")), f"A photograph of a {pw}", pw, a.t, PX)
            d = {"modules": np.array(low)}
            for mi, m in enumerate(low):
                q = F.normalize(rec.q[m].permute(1, 0, 2).reshape(rec.q[m].shape[1], -1), dim=-1); N = q.shape[0]
                assert N == side_of(m) ** 2
                for kind, vs, frac in (("p", [v for v in (x["pos42"], x["pos44"]) if v], TOP_POS), ("n", x["neg42"] + x["neg44"], TOP_NEG)):
                    k = max(1, round(frac * N))
                    for v in vs:
                        idx = O.word_attn(rec, K, v, m).topk(k).indices          # sorted: smaller fractions are prefixes
                        d[f"{kind}.{v}.{mi:02d}"] = q[idx].cpu().numpy().astype(np.float16)
            tmp = o.with_name(o.stem + ".tmp.npz"); np.savez(tmp, **d); os.replace(tmp, o)
            print(f"[sd92:prof:{a.bb}:t{a.t}] {x['img']} own {w} neg {len(x['neg42'])}+{len(x['neg44'])} {time.perf_counter() - t0:.1f}s", flush=True)
            rec.clear()


# ---------------------------------------------------------------- fit
def fit(a):
    import torch
    import torch.nn.functional as F
    import jc_mneg as M
    t = a.t if a.t else choice(a.bb, 1)["arm"]["t"]
    cfgs = ("p5q1N",) if a.cfgs == "base" else FITS
    todo = [c for c in cfgs if not fit_file(a.bb, t, c).exists()]
    if not todo:
        print(f"fits exist ({a.bb}, t{t})", flush=True); return
    pd = W / a.bb / f"t{t}" / "prof"; J = prof_jobs(argparse.Namespace(smoke=a.smoke, shard=0, num_shards=1, limit=0))
    fs = [pd / f"{x['img']}.npz" for x in J]                     # sorted by image id (as runs 42 / 76 / 90)
    miss = [f for f in fs if not f.exists()]
    assert not miss, f"{len(miss)} profile photos missing"
    mods = [str(v) for v in np.load(fs[0])["modules"]]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    FIT = {c: {"mo": {}, "neg": {}} for c in todo}; ST = defaultdict(dict)
    for mi, m in enumerate(mods):
        N = side_of(m) ** 2; pos = defaultdict(list); neg = defaultdict(list); t0 = time.perf_counter()
        for f in fs:
            z = np.load(f)
            for k in z.files:
                if k.endswith(f".{mi:02d}"):
                    kind, v, _ = k.split(".")
                    (pos if kind == "p" else neg)[v].append(z[k])
        for v in sorted(set(pos) | set(neg)):
            for c in todo:
                p, q, flt = float(c[1:c.index("q")]), float(c[c.index("q") + 1:-1]), c[-1]
                kp, kq = max(1, round(p / 100 * N)), max(1, round(q / 100 * N))
                if v not in pos:
                    continue
                Pf = torch.from_numpy(np.concatenate([x[:kp] for x in pos[v]]).astype(np.float32)).to(dev)
                mo = Pf.mean(0); mon = F.normalize(mo, dim=0); FIT[c]["mo"][(v, m)] = mo.cpu()
                if v not in neg:
                    continue
                X = F.normalize(torch.from_numpy(np.concatenate([x[:kq] for x in neg[v]]).astype(np.float32)).to(dev), dim=1)
                n0 = X.shape[0]
                if flt == "F":
                    tau = float((F.normalize(Pf, dim=1) @ mon).median()); kk = (X @ mon) < tau
                    X = X[kk] if int(kk.sum()) > 0 else X
                C4, _, _ = M.cluster(X, 4); FIT[c]["neg"][(v, m)] = {4: C4.cpu()}
                ST[c][(v, m)] = (len(pos[v]), int(Pf.shape[0]), len(neg[v]), n0, int(X.shape[0]))
        print(f"[sd92:fit:{a.bb}:t{t}] module {mi} ({m}, {N}) {len(pos)} positive / {len(neg)} negative words "
              f"{time.perf_counter() - t0:.0f}s", flush=True)
    for c in todo:
        st = ST[c]; npos = sorted({s[0] for s in st.values()}) or [0]; kept = [s[4] / s[3] for s in st.values()] or [float("nan")]
        print(f"fit {c}: pairs {len(FIT[c]['mo'])} profiles, {len(FIT[c]['neg'])} with negatives; positive photos per word "
              f"{npos[:3]}..{npos[-3:]}; negatives kept {np.mean(kept):.3f} (min {np.min(kept):.3f})", flush=True)
        torch.save({**FIT[c], "stats": dict(st), "modules": mods, "t": t, "cfg": c}, fit_file(a.bb, t, c))
    if "p5q1N" in todo and not a.smoke:
        check_fit(a.bb, t, FIT["p5q1N"])


def check_fit(bb, t, P):
    """the base recipe at the backbone's earlier t must reproduce the earlier fits (runs 42 / 44 for SD 1.5; run 76 for SD 2.1)."""
    import torch
    refs = {("sd21", 50): [CACHE / "jc_lab76/sd21/ov42/fit.pt"], ("sd15", 100): [CACHE / "jc_ov42/fit.pt", CACHE / "jc_real44/ours/fit44.pt"]}
    for f in refs.get((bb, t), []):
        z = torch.load(f, weights_only=False); Rf = z["fit"]["20"] if "20" in z["fit"] else z["fit"]
        dm = dc = 0.0; n = nc = 0
        for k, mo in Rf["mo"].items():
            if k in P["mo"]:
                dm = max(dm, float((P["mo"][k] - mo.float().cpu()).abs().max())); n += 1
                if k in P["neg"] and k in Rf["neg"] and Rf["neg"][k][4].shape == P["neg"][k][4].shape:
                    dc = max(dc, float((P["neg"][k][4] - Rf["neg"][k][4].float().cpu()).abs().max())); nc += 1
        print(f"check vs {f}: {n} profiles max |diff| {dm:.1e}; {nc} centroid sets max |diff| {dc:.1e}", flush=True)


# ---------------------------------------------------------------- development maps
def arms_for(bb, stage, t=None):
    b = dict(INC[bb])
    if stage == 1:
        A = [dict(b, t=tt, fam=f, src=s) for tt in ((t,) if t else TS) for f in FAMS for s in ("none",) + SRCS]
    elif stage == 2:
        c = choice(bb, 1)["arm"]; A = [dict(c, src="none")] + [dict(c, fit=f) for f in FITS]
    else:
        c = choice(bb, 2)["arm"]
        A = [dict(c, src="none")] + [dict(c, gamma=g, tau=ta, alpha=al) for g in GAMMAS for ta in TAUS for al in ALPHAS]
    U = {}
    for x in A:
        U.setdefault(name(x), x)
    return list(U.values())


def stage_dir(bb, stage):
    return W / bb / f"s{stage}"


def dev(a):
    from PIL import Image
    import jc_ours44 as O44
    import jc_realvoc as R
    arms = arms_for(a.bb, a.stage, a.t); pipe, rec, graphs = backbone(a.bb); Wm = R.word_map()
    fits = {(x["t"], x["fit"]): None for x in arms if x["src"] != "none"}
    fits = {k: load_fit(a.bb, *k) for k in fits}
    out = stage_dir(a.bb, a.stage) / (f"maps_t{a.t}" if a.stage == 1 else "maps"); out.mkdir(parents=True, exist_ok=True)
    print(f"[sd92:dev{a.stage}:{a.bb}] {len(arms)} arms; fits {sorted(fits)}", flush=True)
    for x in dev_items(a):
        o = out / f"{x['id']}.npz"
        if o.exists():
            continue
        t0 = time.perf_counter(); key, word = O44.keyword(x["col"], x["name"], Wm)
        img = np.asarray(Image.open(ROOT / x["path"]).convert("RGB"))
        res = compute(a.bb, pipe, rec, graphs, img, key, word, arms, fits)
        d = {k: v[1].reshape(64, 64).float().cpu().numpy().astype(np.float16) for k, v in res.items()}
        assert all(np.isfinite(v).all() for v in d.values())
        tmp = o.with_name(o.stem + ".tmp.npz"); np.savez(tmp, **d); os.replace(tmp, o)
        print(f"[sd92:dev{a.stage}:{a.bb}] {x['id']} {x['name']} ({word}) {time.perf_counter() - t0:.1f}s", flush=True)


def _score_one(job):
    f, rgbp, mk, o = job; o = Path(o)
    if o.exists():
        return
    import torch
    torch.set_num_threads(1)
    from PIL import Image
    import jc_d166 as D66
    import jc_score44 as S44
    st = S44.st; z = np.load(f); m = np.load(mk); t = m["truth"].astype(bool); v = ~m["ignore"].astype(bool)
    rgb = np.asarray(Image.open(rgbp).convert("RGB"), np.uint8); keys = sorted(z.files)
    C = np.zeros((len(keys), len(THRS), 3), np.int64); th = np.array(THRS)[:, None, None]
    for i, k in enumerate(keys):
        g = D66.guided(st.up(st.mm(z[k].astype(np.float32)), t.shape), rgb) >= th
        C[i] = np.stack([(g & t & v).sum((1, 2)), (g & ~t & v).sum((1, 2)), (~g & t & v).sum((1, 2))], 1)
    tmp = o.with_name(o.stem + ".tmp.npz"); np.savez(tmp, keys=np.array(keys), c=C); os.replace(tmp, o)


def score(a):
    from multiprocessing import get_context
    X = {x["id"]: x for x in json.loads((W / "dev92" / "items.json").read_text())}; sd = stage_dir(a.bb, a.stage); jobs = []
    for md in sorted(sd.glob("maps*")):
        od = sd / ("scores" + md.name[4:]); od.mkdir(parents=True, exist_ok=True)
        jobs += [(str(f), str(ROOT / X[f.stem]["path"]), str(W / "dev92" / "masks" / f.name), str(od / f.name))
                 for f in sorted(md.glob("*.npz")) if ".tmp" not in f.name]
    with get_context("fork").Pool(a.workers) as p:
        for i, _ in enumerate(p.imap_unordered(_score_one, jobs, chunksize=4)):
            if i % 200 == 0:
                print(f"scored {i + 1} / {len(jobs)}", flush=True)
    print(f"scored {len(jobs)} map files ({a.bb}, stage {a.stage})", flush=True)


# ---------------------------------------------------------------- select
class Cols:
    """mean over the dev columns of the class-macro mIoU; photo bootstrap within each column (same resamples for every arm)."""

    def __init__(self, it, nb=2000):
        from jc_ladder70 import Set
        self.ix = {c: np.array([i for i, x in enumerate(it) if x["col"] == c]) for c in COLS}
        self.S = {c: Set(np.array([it[i]["cls"] for i in ix]), np.array([it[i]["img"] for i in ix]), nb, seed=SEED)
                  for c, ix in self.ix.items() if len(ix)}

    def cols(self, C):
        return {c: S.miou(C[self.ix[c]]) for c, S in self.S.items()}

    def score(self, C):
        return float(np.mean(list(self.cols(C).values())))

    def boot(self, C):
        return np.mean([S.boot(C[self.ix[c]]) for c, S in self.S.items()], 0)


def load_stage(bb, stage):
    X = json.loads((W / "dev92" / "items.json").read_text()); sd = stage_dir(bb, stage); per = defaultdict(dict)
    for d in sorted(sd.glob("scores*")):
        for f in sorted(d.glob("*.npz")):
            if ".tmp" in f.name:
                continue
            z = np.load(f)
            for k, c in zip(z["keys"], z["c"]):
                per[f.stem][str(k)] = c
    it = [x for x in X if x["id"] in per]
    keys = sorted(set.intersection(*[set(per[x["id"]]) for x in it]))
    C = {k: np.stack([per[x["id"]][k] for x in it]) for k in keys}          # [items, thresholds, 3]
    return it, C, len(X)


def select(a):
    it, C, nall = load_stage(a.bb, a.stage); E = Cols(it, a.boot)
    inc = dict(INC[a.bb]) if a.stage == 1 else choice(a.bb, a.stage - 1)["arm"]; ki = name(inc)
    assert ki in C, (ki, list(C)[:5])
    sc = {k: E.score(v[:, I55]) for k, v in C.items()}; best = max(sc, key=lambda k: (sc[k], k == ki))
    adopt = sc[best] >= sc[ki] + MARGIN; win = best if adopt else ki
    arm_of = {name(x): x for x in arms_for(a.bb, a.stage)} if a.stage > 1 else \
        {name(x): x for t in TS for x in arms_for(a.bb, 1, t)}
    res = {"arm": arm_of[win], "name": win, "score": sc[win], "incumbent": ki, "inc_score": sc[ki], "best": best,
           "best_score": sc[best], "adopted": bool(adopt), "items": len(it), "items_all": nall}
    L = [f"# Run 92 stage {a.stage} ({a.bb}): {['', 'noise step, seed modules, gate source', 'profile and negative fractions, F', 'gate power, walk temperature and decay'][a.stage]}\n",
         f"dev92, {len(it)} of {nall} items; guided filter; class-macro mIoU at 0.55, mean of the columns "
         f"({', '.join(f'{c} {len(E.ix[c])}' for c in E.S)}). Rule: the best arm replaces the incumbent if it is ≥ {MARGIN} better.\n",
         f"Incumbent `{ki}` {sc[ki]:.4f}; best `{best}` {sc[best]:.4f}; **{'adopted' if adopt else 'incumbent kept'}**.\n"]
    d = E.boot(C[best][:, I55]) - E.boot(C[ki][:, I55])
    L.append(f"Best − incumbent {sc[best] - sc[ki]:+.4f} [{np.percentile(d, 2.5):+.4f}, {np.percentile(d, 97.5):+.4f}] (descriptive)\n")
    if a.stage == 3:
        k = win; ts = {th: E.score(C[k][:, i]) for i, th in enumerate(THRS)}; bt = max(ts, key=lambda th: (ts[th], th == 0.55))
        thr = bt if ts[bt] >= ts[0.55] + MARGIN else 0.55; res["thr"] = thr; res["thr_scores"] = ts
        L.append("Threshold (stage 4) on the chosen arm: " + ", ".join(f"{th:g} {v:.4f}" for th, v in ts.items()) +
                 f" → **{thr:g}**\n")
    L += ["| Arm | Score | " + " | ".join(E.S) + " |", "|---|---:|" + "---:|" * len(E.S)]
    order = sorted(sc, key=lambda k: -sc[k]); show = order[:25] + [k for k in order[25:] if k == ki or "|none|" in k]
    for k in show:
        cl = E.cols(C[k][:, I55]); L.append(f"| `{k}`{' (incumbent)' if k == ki else ''} | {sc[k]:.4f} | " + " | ".join(f"{cl[c]:.4f}" for c in E.S) + " |")
    if a.stage == 1:
        L += ["\n## Gate source × seed modules at the chosen noise step\n"]
        tt = res["arm"]["t"]; base = dict(res["arm"])
        L += ["| Seed \\ gate | none | " + " | ".join(SRCS) + " |", "|---|" + "---:|" * (len(SRCS) + 1)]
        for f in FAMS:
            row = []
            for s in ("none",) + SRCS:
                k = name(dict(base, t=tt, fam=f, src=s)); row.append(f"{sc[k]:.4f}" if k in sc else "—")
            L.append(f"| {f} | " + " | ".join(row) + " |")
    txt = "\n".join(L) + "\n"; print(txt)
    (W / a.bb / f"choice{a.stage}.json").write_text(json.dumps(res, indent=1)); OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"stage{a.stage}_{a.bb}.md").write_text(txt)


# ---------------------------------------------------------------- evaluation
def eval_items(a):
    """run 44's primary items (VOC val, Context val, COCO val2017) or run 66's generated images (as run 87)."""
    import jc_bb87 as L87
    if a.src == "context":
        from jc_real44 import WORK as W44
        X = [x for x in json.loads((W44 / "items.json").read_text())["context"] if x["primary"]][a.shard::a.num_shards]
        return X[:a.limit] if a.limit else X
    return L87.items(a.src, a)


def eval_image(src, x, Wm):
    import jc_bb87 as L87
    if src == "context":
        from PIL import Image
        import jc_ours44 as O44
        key, word = O44.keyword("context", x["cls"], Wm)
        return np.asarray(Image.open(ROOT / x["path"]).convert("RGB")), key, word, x["cls"]
    return L87.image_word(src, x, Wm)


def eval_(a):
    import jc_realvoc as R
    old = dict(INC[a.bb]); new = choice(a.bb, 3)["arm"]
    arms = {"old-n": dict(old, src="none"), "old-g": old, "new-n": dict(new, src="none"), "new-g": new}
    pipe, rec, graphs = backbone(a.bb); Wm = R.word_map()
    fits = {(x["t"], x["fit"]): None for x in arms.values() if x["src"] != "none"}
    fits = {k: load_fit(a.bb, *k) for k in fits}
    dom = "real" if a.src in ("voc", "context", "coco") else "gen"; s = a.src if dom == "real" else a.src[1:]
    out = W / a.bb / "eval" / f"cap_{dom}_{s}"; out.mkdir(parents=True, exist_ok=True)
    ref = {"sd21": CACHE / "jc_lab76/sd21/final/cap_real_voc", "sd15": CACHE / "jc_d166/cap_real_voc"}[a.bb] if a.src == "voc" else None
    nchk = 0
    print(f"[sd92:eval:{a.bb}:{a.src}] old {name(old)}; new {name(new)}", flush=True)
    for x in eval_items(a):
        o = out / f"{x['id']}.npz"
        if o.exists():
            continue
        t0 = time.perf_counter(); img, key, word, cls = eval_image(a.src, x, Wm)
        res = compute(a.bb, pipe, rec, graphs, img, key, word, list({name(v): v for v in arms.values()}.values()), fits)
        nm = list(arms); arr = np.stack([res[name(arms[n])][0].float().cpu().numpy() for n in nm] +
                                        [res[name(arms[n])][1].float().cpu().numpy() for n in nm]).reshape(-1, 64, 64)
        assert np.isfinite(arr).all()
        extra = {"cls": cls}
        if dom == "real":
            extra["area"] = float(x["area"])
        else:
            z = np.load(x["gen"]); extra.update(truth=z["truth"], image=z["image"], half=z["half"], wi=z["wi"])
        if ref is not None and nchk < 5 and (ref / f"{x['id']}.npz").exists():
            zr = np.load(ref / f"{x['id']}.npz"); rn = [str(v) for v in zr["names"]]
            pairs = {"sd21": (("old-n|R2", "u-|R2"), ("old-g|R2", "ours|R2")), "sd15": (("old-n|R2", "u-|R2"), ("old-g|R2", "uL|R2"))}[a.bb]
            mine = {f"{n}|seed": arr[i] for i, n in enumerate(nm)} | {f"{n}|R2": arr[len(nm) + i] for i, n in enumerate(nm)}
            print("  check vs earlier capture: " + ", ".join(
                f"{p} {float(np.abs(mine[p] - zr['maps'][rn.index(q)].astype(np.float32)).max()):.1e}" for p, q in pairs if q in rn), flush=True)
            nchk += 1
        tmp = o.with_name(o.stem + ".tmp.npz")
        np.savez(tmp, maps=arr.astype(np.float16), names=np.array([f"{n}|seed" for n in nm] + [f"{n}|R2" for n in nm]), **extra)
        os.replace(tmp, o)
        print(f"[sd92:eval:{a.bb}:{a.src}] {x['id']} {cls} {time.perf_counter() - t0:.1f}s", flush=True)


# ---------------------------------------------------------------- report
def report(a):
    import jc_score44 as S44
    from jc_ladder70 import Set
    from jc_real44 import VOC20
    THRG = [round(float(v), 3) for v in S44.THR]
    sets = [("real", "voc", "PASCAL VOC"), ("real", "context", "PASCAL Context"), ("real", "coco", "COCO-Object"),
            ("gen", "voc", "VOC-Sim"), ("gen", "coco", "COCO-Cap")]
    thr = {bb: choice(bb, 3).get("thr", 0.55) if (W / bb / "choice3.json").exists() else 0.55 for bb in BBS}

    def load(bb, dom, s):
        d = W / bb / "eval" / f"scores_{dom}_{s}"
        fs = sorted(f for f in d.glob("*.npz") if ".tmp" not in f.name) if d.exists() else []
        if not fs:
            return None
        Z = {f.stem: np.load(f) for f in fs}; return Z

    D = {}
    for dom, s, nm in sets:
        Zs = {bb: load(bb, dom, s) for bb in BBS}
        if any(z is None for z in Zs.values()):
            continue
        ids = sorted(set.intersection(*[set(z) for z in Zs.values()]))
        z0 = Zs[BBS[0]]; cls = np.array([str(z0[i]["cls"]) for i in ids]); grp = np.array([str(z0[i]["img"]) for i in ids])
        val = {}
        for bb in BBS:
            for n in ("old-n", "old-g", "new-n", "new-g"):
                th = thr[bb] if n.startswith("new") else 0.55
                val[f"{bb}:{n}"] = np.stack([Zs[bb][i][f"{n}|R2|g"][THRG.index(th)] for i in ids])
        subs = [(nm, np.ones(len(ids), bool))]
        if nm == "COCO-Object":
            v20 = np.isin(cls, VOC20); subs += [("COCO, 20 VOC classes", v20), ("COCO, 60 other classes", ~v20)]
        for lab, sel in subs:
            D[lab] = (Set(cls[sel], grp[sel], a.boot, seed=SEED), {k: v[sel] for k, v in val.items()}, int(sel.sum()))
    rows = [("SD 2.1, old (run 76), no gate", "sd21:old-n"), ("SD 2.1, old (run 76), NEGATE", "sd21:old-g"),
            ("SD 2.1, new, no gate", "sd21:new-n"), ("SD 2.1, new, NEGATE", "sd21:new-g"),
            ("SD 1.5, paper settings, no gate", "sd15:old-n"), ("SD 1.5, paper settings, NEGATE", "sd15:old-g"),
            ("SD 1.5, searched, no gate", "sd15:new-n"), ("SD 1.5, searched, NEGATE", "sd15:new-g")]
    L = ["# Run 92: SD 2.1 settings searched on SD 2.1, evaluated on every benchmark (`PLAN.md`)\n",
         f"Class-macro mIoU, guided filter; read-out threshold 0.55 for old settings, the selected one for new "
         f"(SD 2.1 {thr['sd21']:g}, SD 1.5 {thr['sd15']:g}). Photo / image bootstrap ({a.boot}). New settings:",
         *(f"- {bb}: `{choice(bb, 3)['name']}`" for bb in BBS if (W / bb / 'choice3.json').exists()), "",
         "| | " + " | ".join(f"{k} ({v[2]})" for k, v in D.items()) + " |", "|---|" + "---:|" * len(D)]
    for lab, k in rows:
        L.append(f"| {lab} | " + " | ".join(f"{S.miou(V[k]):.3f}" for S, V, _ in D.values()) + " |")
    L += ["\n## Differences [95%]\n", "| | " + " | ".join(D) + " |", "|---|" + "---|" * len(D)]
    for lab, x, y in (("SD 2.1 new − old (NEGATE)", "sd21:new-g", "sd21:old-g"), ("SD 2.1 new − SD 1.5 paper (NEGATE)", "sd21:new-g", "sd15:old-g"),
                      ("SD 2.1 old − SD 1.5 paper (NEGATE)", "sd21:old-g", "sd15:old-g"), ("SD 1.5 searched − paper (NEGATE)", "sd15:new-g", "sd15:old-g"),
                      ("SD 2.1 gate gain, new", "sd21:new-g", "sd21:new-n"), ("SD 2.1 gate gain, old", "sd21:old-g", "sd21:old-n"),
                      ("SD 1.5 gate gain, paper", "sd15:old-g", "sd15:old-n")):
        c = []
        for S, V, _ in D.values():
            d = S.boot(V[x]) - S.boot(V[y]); c.append(f"{S.miou(V[x]) - S.miou(V[y]):+.3f} [{np.nanpercentile(d, 2.5):+.3f}, {np.nanpercentile(d, 97.5):+.3f}]")
        L.append(f"| {lab} | " + " | ".join(c) + " |")
    real = [k for k in ("PASCAL VOC", "PASCAL Context", "COCO-Object") if k in D]
    if len(real) == 3:
        pt = np.mean([D[k][0].miou(D[k][1]["sd21:new-g"]) - D[k][0].miou(D[k][1]["sd21:old-g"]) for k in real])
        bd = np.mean([D[k][0].boot(D[k][1]["sd21:new-g"]) - D[k][0].boot(D[k][1]["sd21:old-g"]) for k in real], 0)
        lo, hi = np.nanpercentile(bd, 2.5), np.nanpercentile(bd, 97.5)
        L += [f"\n**Primary (PLAN.md): mean over the three real sets of SD 2.1 new − old = {pt:+.3f} [{lo:+.3f}, {hi:+.3f}] → "
              f"{'PASSED' if lo > 0 else 'FAILED'}** (lower bound must be > 0).\n"]
    txt = "\n".join(L) + "\n"; print(txt); OUT.mkdir(parents=True, exist_ok=True); (OUT / f"result{a.tag}.md").write_text(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    for c in ("items", "prof", "fit", "dev", "score", "select", "eval", "report"):
        p = sp.add_parser(c); p.add_argument("--bb", choices=BBS, default="sd21"); p.add_argument("--t", type=int, default=0)
        p.add_argument("--stage", type=int, default=1); p.add_argument("--cfgs", choices=["base", "all"], default="base")
        p.add_argument("--src", choices=["voc", "context", "coco", "gvoc", "gcoco"], default="voc")
        p.add_argument("--shard", type=int, default=0); p.add_argument("--num-shards", type=int, default=1)
        p.add_argument("--limit", type=int, default=0); p.add_argument("--workers", type=int, default=16)
        p.add_argument("--boot", type=int, default=2000); p.add_argument("--tag", default="")
        p.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    {"items": items, "prof": prof, "fit": fit, "dev": dev, "score": score, "select": select, "eval": eval_, "report": report}[a.cmd](a)
