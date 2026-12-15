#!/usr/bin/env python3
"""Run 93 (runs/93_sd21_beat15/PLAN.md; env trdp): make NEGATE on SD 2.1-base at least as good as on SD 1.5.

Run 92 searched t, seed modules, gate source, profile fractions, gamma and the walk on SD 2.1, but its dev set had no
class outside the VOC 20 and Context, and the chosen settings lost 0.072 on COCO's 60 other classes. Run 93:
  * dev93: fresh VOC train / COCO train / Context train photos (no run 92 dev photo) plus a fourth column, coco60d:
    COCO train photos of 30 of the 60 other COCO classes (seeded split, owner yes 2026-12-15). The other 30 (H30)
    are never developed on; they are a separate test column.
  * new levers aimed at SD 2.1's structure (head count 5/10/20 at head width 64; its 8 x 8 queries collapse to an
    effective rank ~10 vs ~60 on SD 1.5; scratch diagnostic tmp/r93/diag_q.py):
      gate feature space: raw (as before) | head (each head unit-normalised) | cg / hcg (minus the global mean query of
      the profile photos) | ci / hci (minus the photo's own mean query); sigmoid gain of the gate (2 / 4 / 8);
      walk graph: up3 (as before) | all64 (+ down_blocks.0 self-attention) | up3up2 (+ 32 x 32 up_blocks.2 graph,
      head-mean) | up2 (32 x 32 only); noise draws averaged (1 / 2).
  * a column guard: a stage winner may not lose more than 0.010 on any dev column.
SD 1.5 gets the same search (control). Evaluation once at the end on every benchmark.

items   (CPU)                       dev93 items + masks + the 30/30 split                      -> <W>/dev93/
pmean   (GPU) --bb --t              per profile photo and low-res module: mean query (raw unit and head-unit) and
                                    the head count, same pass as run 92's profile pass        -> <W>/<bb>/t<t>/pmean/
fit     (GPU) --bb --stage 2|3 --mods i,j  profiles of the stage's (feature, cfg) list from run 92's stored queries
                                    (<W92>/<bb>/t<t>/prof) per module                         -> <W>/<bb>/t<t>/fit/
dev     (GPU) --bb --stage 1..6 [--t]   R2 maps of every arm on dev93                         -> <W>/<bb>/s<k>/maps*/
score / select (CPU)                                                                          -> stage<k>_<bb>.md
eval    (GPU) --bb --src            old (run 76 / paper) and new, ungated and gated          -> <W>/<bb>/eval/cap_*
report  (CPU)                                                                                -> result.md
"""
from __future__ import annotations

import argparse, json, math, os, random, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import jc_sd92 as S92                                                     # noqa: E402  (helpers, run 92 profiles)

CACHE = Path("/home/shafa/sg_comp")
W = Path(os.environ.get("SD93_WORK", str(CACHE / "jc_sd93")))
OUT = ROOT / os.environ.get("SD93_OUT", "runs/93_sd21_beat15")
W92 = CACHE / "jc_sd92"                                                   # run 92 stored profile queries and raw fits
BBS = ("sd21", "sd15")
TS, FAMS, SRCS, FITS = S92.TS, S92.FAMS, S92.SRCS, S92.FITS
FEATS = ("raw", "head", "cg", "ci", "hcg", "hci")
GAINS, GAMMAS, TAUS, ALPHAS = (2.0, 4.0, 8.0), (0.5, 1.0, 2.0), S92.TAUS, S92.ALPHAS
GRAPHS = ("up3", "all64", "up3up2", "up2")
NDS = (1, 2)
THRS = S92.THRS
I55 = THRS.index(0.55)
MARGIN, GUARD = 0.005, 0.010
COLS = ("voc", "coco", "context", "coco60d")
NPH = {"voc": 100, "coco": 110, "context": 50, "coco60d": 120}
SEED = 93
BASE = dict(feat="raw", gain=4.0, graph="up3", nd=1)
INC = {bb: dict(S92.INC[bb], **BASE) for bb in BBS}
L_UP3 = [f"up_blocks.3.attentions.{i}.transformer_blocks.0.attn1" for i in range(3)]
L_D0 = [f"down_blocks.0.attentions.{i}.transformer_blocks.0.attn1" for i in range(2)]
L_UP2 = [f"up_blocks.2.attentions.{i}.transformer_blocks.0.attn1" for i in range(3)]
STAGE_TXT = {1: "noise step, seed modules, gate source", 2: "gate feature space", 3: "profile and negative fractions, F",
             4: "gate source, sigmoid gain, gate power", 5: "walk graph, temperature, decay", 6: "noise draws; threshold"}


# ---------------------------------------------------------------- helpers
def split30():
    import jc_ov42 as O
    un = sorted(O.UNSEEN); assert len(un) == 60
    d = sorted(random.Random(SEED).sample(un, 30)); return d, sorted(set(un) - set(d))


def name(x):
    n = S92.name(x)
    if x["src"] == "none":
        tail = [x["graph"] if x["graph"] != "up3" else "", f"n{x['nd']}" if x["nd"] != 1 else ""]
    else:
        tail = [x["feat"] if x["feat"] != "raw" else "", f"k{float(x['gain']):g}" if float(x["gain"]) != 4.0 else "",
                x["graph"] if x["graph"] != "up3" else "", f"n{x['nd']}" if x["nd"] != 1 else ""]
    return n + "".join(f"|{v}" for v in tail if v)


def choice(bb, k):
    return json.loads((W / bb / f"choice{k}.json").read_text())


def heads_split(u, H):
    """unit concat [N, D] -> each head unit-normalised, concat / sqrt(H) (unit overall)."""
    import torch.nn.functional as F
    N, D = u.shape
    return F.normalize(u.reshape(N, H, D // H), dim=-1).reshape(N, D) / math.sqrt(H)


def featurize(u, H, feat, mu_u=None, mu_h=None):
    """u: unit queries [N, D] (raw concat, as run 92). mu_*: the mean to subtract (cg / hcg: global; ci / hci: the photo's)."""
    import torch.nn.functional as F
    if feat == "raw":
        return u
    x, mu = (heads_split(u, H), mu_h) if feat.startswith("h") else (u, mu_u)
    if feat == "head":
        return x
    return F.normalize(x - mu, dim=-1)


def g_multi(q, mo, C, gain):
    """jc_mneg.g_multi (hard nearest-negative) with the sigmoid gain as a parameter (run 42 / 90: 4)."""
    import torch
    import torch.nn.functional as F
    Wn = F.normalize(mo[None] - C, dim=1); pp = Wn @ mo; pm = (Wn * C).sum(1)
    G = torch.sigmoid(gain * (q @ Wn.T - (pp + pm) / 2) / (pp - pm).clamp(min=1e-6))
    sim = q @ F.normalize(C, dim=1).T
    return G.gather(1, sim.argmax(1, keepdim=True))[:, 0]


# ---------------------------------------------------------------- profiles (fits)
def fit_dir(bb, t):
    return W / bb / f"t{t}" / "fit"


class Fits:
    """(t, feat, cfg) -> {"mo", "neg"} on the device, plus the global means per (t, feat, module).
    Run 93 module files first; raw fits not refit here come from run 92 (<W92>/<bb>/t<t>/fit_<cfg>.pt)."""

    def __init__(self, bb, need):
        import torch
        import jc_mneg as M
        self.P, self.mug = {}, {}
        byt = defaultdict(set)
        for t, f, c in need:
            byt[t].add((f, c))
        for t, fc in byt.items():
            d = fit_dir(bb, t); got = defaultdict(lambda: {"mo": {}, "neg": {}})
            for p in (sorted(x for x in d.glob("s*_m*.pt") if ".tmp" not in x.name) if d.exists() else []):
                z = torch.load(p, weights_only=False)
                for (f, c), v in z["fits"].items():
                    if (f, c) in fc:
                        got[(f, c)]["mo"].update(v["mo"]); got[(f, c)]["neg"].update(v["neg"])
                for f, mv in z["mug"].items():
                    for m, v in mv.items():
                        self.mug[(t, f, m)] = v.to(M.DEV)
            for f, c in fc:
                r92 = W92 / bb / f"t{t}" / f"fit_{c}.pt"
                if f == "raw" and r92.exists():                   # run 92's raw fits are reused (same recipe)
                    z = torch.load(r92, weights_only=False)
                    self.P[(t, f, c)] = M.to_dev({"mo": z["mo"], "neg": z["neg"]})
                else:
                    assert (f, c) in got, (bb, t, f, c, "missing fit")
                    self.P[(t, f, c)] = M.to_dev(dict(got[(f, c)]))

    def __getitem__(self, k):
        return self.P[k]


# ---------------------------------------------------------------- the shared map code (dev and eval)
def _graph_heads(pairs, tau):
    import torch
    G = 0
    for q, k in pairs:
        q, k = q.cuda().float(), k.cuda().float()
        G = G + torch.softmax(torch.bmm(q, k.transpose(1, 2)) / (tau * math.sqrt(q.shape[-1])), dim=-1)
    return G / len(pairs)


def make_walker(graph, P, tau):
    """P: {layer: [(q, k) per noise draw]} -> function S [B, 4096] -> walk sum [B, 4096] (unnormalised).
    up3 / all64: per-head walk averaged over heads at the end (= run 66 / 92); up3up2 / up2: head-mean operators."""
    import torch
    import torch.nn.functional as F
    if graph in ("up3", "all64"):
        L = L_UP3 + (L_D0 if graph == "all64" else [])
        G = _graph_heads([p for m in L for p in P[m]], tau)
        return lambda S: S92.walk(G, S, alpha_box[0])
    G64 = _graph_heads([p for m in L_UP3 for p in P[m]], tau).mean(0) if graph == "up3up2" else None
    G32 = _graph_heads([p for m in L_UP2 for p in P[m]], tau).mean(0)

    def op(x):                                      # x [4096, B]
        B = x.shape[1]
        d = F.avg_pool2d(x.T.reshape(B, 1, 64, 64), 2).reshape(B, 1024).T
        u = F.interpolate((G32 @ d).T.reshape(B, 1, 32, 32), scale_factor=2, mode="nearest").reshape(B, 4096).T
        return u if G64 is None else 0.5 * (G64 @ x + u)

    def walker(S):
        x = S.float().T.contiguous(); r = torch.zeros_like(x)
        for n in range(1, S92.NIT + 1):
            x = op(x); r += (alpha_box[0] ** n) * x
        return r.T
    return walker


alpha_box = [0.9]


def r2w(walker, S, alpha):
    import torch
    alpha_box[0] = alpha
    r = S92.mm(walker(S))
    for _ in range(2):
        r = S92.mm(walker(torch.maximum(S, (r >= S92.RESEED).float())))
    return r


def graph_layers(arms):
    L = set()
    for x in arms:
        L |= set({"up3": L_UP3, "all64": L_UP3 + L_D0, "up3up2": L_UP3 + L_UP2, "up2": L_UP2}[x["graph"]])
    return L


def compute(bb, pipe, rec, img, key, word, arms, fits, check=False):
    """arms: [config]; fits: Fits. One UNet pass per (t, noise draw). -> {name: (seed [4096], R2 [4096])}."""
    import torch
    import torch.nn.functional as F
    import jc_lab76 as L76
    import jc_realvoc as R
    import jc_realvoc37 as R37
    out = {}; prompt = f"A photograph of a {word}"; side_of = S92.side_of; res_set = S92.res_set
    rec.pair = graph_layers(arms)
    with torch.no_grad():
        for t in sorted({x["t"] for x in arms}):
            At = [x for x in arms if x["t"] == t]; nmax = max(x["nd"] for x in At)
            Ssum = [0] * len(At); P = defaultdict(list)
            for d in range(nmax):
                R.NOISE_SEED = d
                try:
                    L76.one_pass(bb, pipe, rec, img, prompt, word, t, S92.PX)
                finally:
                    R.NOISE_SEED = 0
                side = {m: side_of(m) for m in rec.ca_order}
                low = [m for m in rec.ca_order if side[m] < 64]
                U = {m: F.normalize(rec.q[m].permute(1, 0, 2).reshape(rec.q[m].shape[1], -1), dim=-1) for m in low}
                Hm = {m: rec.q[m].shape[0] for m in low}; Qf = {}; base = {}
                for i, x in enumerate(At):
                    if d >= x["nd"]:
                        continue
                    ms = [m for m in rec.ca_order if side[m] in res_set(x["fam"])]; G = None
                    if x["src"] != "none":
                        f = x["feat"]
                        if f not in Qf:
                            Qf[f] = {}
                            for m in low:
                                h = heads_split(U[m], Hm[m]) if f.startswith("h") else None
                                if f in ("ci", "hci"):
                                    mu_u, mu_h = U[m].mean(0), (h.mean(0) if h is not None else None)
                                elif f in ("cg", "hcg"):
                                    mu_u = mu_h = fits.mug[(t, f, m)]
                                else:
                                    mu_u = mu_h = None
                                Qf[f][m] = featurize(U[m], Hm[m], f, mu_u, mu_h)
                        bk = (f, x["fit"], float(x["gain"]))
                        if bk not in base:
                            Pf = fits[(t, f, x["fit"])]; base[bk] = {}
                            for m in low:
                                mo, neg = Pf["mo"].get((key, m)), Pf["neg"].get((key, m))
                                if mo is not None and neg is not None:
                                    base[bk][m] = g_multi(Qf[f][m], mo, neg[4], float(x["gain"]))
                            if check and f == "raw" and float(x["gain"]) == 4.0:
                                for m in list(base[bk])[:3]:
                                    g0 = R37.g_mk4(Pf, key, m, U[m])
                                    assert float((g0 - base[bk][m]).abs().max()) < 1e-5, "gate differs from jc_realvoc37.g_mk4"
                        sel = [m for m in low if side[m] in res_set(x["src"]) and m in base[bk]]
                        G = L76.consensus(base[bk], sel, {m: side[m] for m in ms}, 64) if sel else None
                    s = 0
                    for m in ms:
                        v = rec.ca[m].float()
                        if G is not None:
                            v = v * G[m].clamp(0, 1) ** float(x["gamma"])
                        s = s + F.interpolate(v.reshape(1, 1, side[m], side[m]), size=(64, 64), mode="bilinear", align_corners=False)[0, 0]
                    Ssum[i] = Ssum[i] + S92.mm((s / len(ms)).reshape(-1))
                for m in rec.pair:
                    P[m].append(rec.pair_qk[m])
                rec.clear()
            S = torch.stack([S92.mm(Ssum[i] / x["nd"]) for i, x in enumerate(At)])
            groups = defaultdict(list)
            for i, x in enumerate(At):
                groups[(x["graph"], float(x["tau"]), x["nd"])].append(i)
            for (gr, tau, nd), idx in groups.items():
                Pn = {m: v[:nd] for m, v in P.items()}; walker = make_walker(gr, Pn, tau)
                for al in sorted({float(At[i]["alpha"]) for i in idx}):
                    ii = [i for i in idx if float(At[i]["alpha"]) == al]
                    Rr = r2w(walker, S[ii], al)
                    for j, i in enumerate(ii):
                        out[name(At[i])] = (S[i], Rr[j])
                del walker
            del P
    torch.cuda.empty_cache()
    return out


def backbone(bb):
    return S92.backbone(bb)[:2]


# ---------------------------------------------------------------- items
def items(a):
    import jc_lab54 as L
    import jc_ov42 as O
    D30, H30 = split30()
    nph = {"voc": 3, "coco": 3, "context": 2, "coco60d": 4} if a.smoke else NPH
    ex = L.excluded(); md = W / "dev93" / "masks"; md.mkdir(parents=True, exist_ok=True); X = []; info = {}; taken = set()
    for p in ("dev", "conf", "conf2", "conf3", "conf4"):
        taken |= {x["img"].split(":", 1)[1] for x in json.loads((L.W / p / "items.json").read_text())}
    taken |= {x["img"].split(":", 1)[1] for x in json.loads((CACHE / "jc_lab76/dev76/items.json").read_text())}
    taken |= {x["img"].split(":", 1)[1] for x in json.loads((W92 / "dev92/items.json").read_text())}       # fresh vs run 92
    prof = {int(x["img"]) for x in json.loads((S92.W90 / "jobs.json").read_text())}
    ntaken = len(taken)
    keep = {"voc": lambda nm: True, "coco": lambda nm: nm in O.SEEN, "context": lambda nm: nm not in H30, "coco60d": lambda nm: nm in D30}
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
    pool = sorted(by); random.Random(SEED + 2).shuffle(pool); n = {"coco": 0, "coco60d": 0}; k = 0
    while n["coco"] < nph["coco"] or n["coco60d"] < nph["coco60d"]:
        i = pool[k]; k += 1
        if i in ex["coco"] or i in prof or str(i) in taken:
            continue
        names = {c for c, _ in by[i]}
        col = "coco60d" if (names & set(D30)) and n["coco60d"] < nph["coco60d"] else "coco"
        if col == "coco" and n["coco"] >= nph["coco"]:
            continue
        Lx = [dict(x, col=col) for x in L.coco_items(i, imgs[i], by[i], md, O.C40, O.C2V, O.CLS80) if keep[col](x["name"])]
        if Lx:
            X += Lx; n[col] += 1; taken.add(str(i))
    info["coco"] = info["coco60d"] = k
    assert not any(x["name"] in H30 for x in X)
    (W / "dev93").mkdir(parents=True, exist_ok=True)
    (W / "dev93" / "items.json").write_text(json.dumps(X, indent=0))
    (W / "dev93" / "split30.json").write_text(json.dumps({"dev30": D30, "heldout30": H30}, indent=1))
    print(f"excluded photos from earlier labs and run 92: {ntaken}; split dev30 {D30}; held-out30 {H30}", flush=True)
    for col in COLS:
        Lc = [x for x in X if x["col"] == col]
        print(f"dev93 {col}: {len({x['img'] for x in Lc})} photos, {len(Lc)} items ({sum(x['area'] < 0.05 for x in Lc)} small), "
              f"{len({x['name'] for x in Lc})} classes; pool positions scanned {info[col]}", flush=True)


def dev_items(a):
    X = json.loads((W / "dev93" / "items.json").read_text())
    return X[a.shard::a.num_shards][: a.limit or None]


# ---------------------------------------------------------------- per-photo mean queries (for the centred features)
def prof_jobs(a):
    return S92.prof_jobs(argparse.Namespace(smoke=a.smoke, shard=a.shard, num_shards=a.num_shards, limit=a.limit))


def pmean(a):
    import torch
    import torch.nn.functional as F
    from PIL import Image
    import jc_lab76 as L76
    import jc_ov42 as O, jc_ours44 as O44
    import jc_realvoc as R
    t = a.t or choice(a.bb, 1)["arm"]["t"]
    pipe, rec = backbone(a.bb); rec.pair = set(); Wm = R.word_map()
    low = [m for m in rec.ca_order if S92.side_of(m) < 64]; assert len(low) == 11
    out = W / a.bb / f"t{t}" / "pmean"; out.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for x in prof_jobs(a):
            o = out / f"{x['img']}.npz"
            if o.exists():
                continue
            t0 = time.perf_counter(); w = x["own"]; pw = w if w in O44.SYN44 else O.pword(w, Wm)
            L76.one_pass(a.bb, pipe, rec, np.asarray(Image.open(O.COCO / x["path"]).convert("RGB")), f"A photograph of a {pw}", pw, t, S92.PX)
            d = {"modules": np.array(low)}
            for mi, m in enumerate(low):
                H = rec.q[m].shape[0]; u = F.normalize(rec.q[m].permute(1, 0, 2).reshape(rec.q[m].shape[1], -1), dim=-1)
                d[f"u.{mi:02d}"] = u.mean(0).cpu().numpy(); d[f"h.{mi:02d}"] = heads_split(u, H).mean(0).cpu().numpy()
                d[f"H.{mi:02d}"] = np.array(H)
            tmp = o.with_name(o.stem + ".tmp.npz"); np.savez(tmp, **d); os.replace(tmp, o)
            print(f"[sd93:pmean:{a.bb}:t{t}] {x['img']} {time.perf_counter() - t0:.1f}s", flush=True)
            rec.clear()


def fit_list(bb, stage):
    if stage == 2:
        return [(f, c) for f in FEATS for c in ("p5q1N", "p5q1F")]
    f = choice(bb, 2)["arm"]["feat"]
    return [(f, c) for c in FITS]


def fit(a):
    """run 92's fit recipe (jc_sd92.fit) in each feature space, for the modules of this shard."""
    import torch
    import torch.nn.functional as F
    import jc_mneg as M
    t = choice(a.bb, 1)["arm"]["t"]
    todo = [(f, c) for f, c in fit_list(a.bb, a.stage) if not (f == "raw" and (W92 / a.bb / f"t{t}" / f"fit_{c}.pt").exists())]
    print(f"[sd93:fit:{a.bb}:t{t}:s{a.stage}] to fit: {todo}", flush=True)
    if not todo:
        return
    pd = W92 / a.bb / f"t{t}" / "prof"; pm = W / a.bb / f"t{t}" / "pmean"
    J = sorted(json.loads((S92.W90 / "jobs.json").read_text()), key=lambda x: int(x["img"]))
    if a.smoke:
        J = [x for x in J if (pd / f"{x['img']}.npz").exists() and (pm / f"{x['img']}.npz").exists()]
    fs = [pd / f"{x['img']}.npz" for x in J]; ms_ = [pm / f"{x['img']}.npz" for x in J]
    miss = [f for f in fs + ms_ if not f.exists()]
    assert not miss, f"{len(miss)} profile / mean files missing, e.g. {miss[:2]}"
    mods = [str(v) for v in np.load(fs[0])["modules"]]
    mis = [int(v) for v in a.mods.split(",")] if a.mods else list(range(len(mods)))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    od = fit_dir(a.bb, t); od.mkdir(parents=True, exist_ok=True)
    for mi in mis:
        m = mods[mi]; o = od / f"s{a.stage}_m{mi:02d}.pt"
        if o.exists():
            continue
        N = S92.side_of(m) ** 2; t0 = time.perf_counter()
        MU = [np.load(f) for f in ms_]; H = int(MU[0][f"H.{mi:02d}"])
        mu_u = torch.from_numpy(np.stack([z[f"u.{mi:02d}"] for z in MU])).float().to(dev)
        mu_h = torch.from_numpy(np.stack([z[f"h.{mi:02d}"] for z in MU])).float().to(dev)
        mug = {"cg": mu_u.mean(0), "hcg": mu_h.mean(0)}
        pos = defaultdict(list); neg = defaultdict(list)
        for j, f in enumerate(fs):
            z = np.load(f)
            for k in z.files:
                if k.endswith(f".{mi:02d}"):
                    kind, v, _ = k.split(".")
                    (pos if kind == "p" else neg)[v].append((j, z[k]))
        tl = time.perf_counter() - t0
        res = {fc: {"mo": {}, "neg": {}} for fc in todo}; st = defaultdict(list)

        cache = {}

        def tr(kind, v, frac, feat):
            # featurise each photo's stored queries once (all stored rows), then take the top-frac prefix
            if (kind, v, feat) not in cache:
                lst = (pos if kind == "p" else neg)[v]; full = []
                for j, arr in lst:
                    u = torch.from_numpy(arr.astype(np.float32)).to(dev)
                    full.append(featurize(u, H, feat, mu_u[j], mu_h[j]) if feat in ("ci", "hci") else featurize(u, H, feat, mug["cg"], mug["hcg"]))
                cache[(kind, v, feat)] = full
            return torch.cat([x[:max(1, round(frac / 100 * N))] for x in cache[(kind, v, feat)]])
        for v in sorted(set(pos) | set(neg)):
            cache.clear()
            if v not in pos:
                continue
            for feat, c in todo:
                p, q, flt = float(c[1:c.index("q")]), float(c[c.index("q") + 1:-1]), c[-1]
                Pf = tr("p", v, p, feat)
                mo = Pf.mean(0); mon = F.normalize(mo, dim=0); res[(feat, c)]["mo"][(v, m)] = mo.cpu()
                if v not in neg:
                    continue
                X = F.normalize(tr("n", v, q, feat), dim=1); n0 = X.shape[0]
                if flt == "F":
                    tau = float((F.normalize(Pf, dim=1) @ mon).median()); kk = (X @ mon) < tau
                    X = X[kk] if int(kk.sum()) > 0 else X
                C4, _, _ = M.cluster(X, 4); res[(feat, c)]["neg"][(v, m)] = {4: C4.cpu()}
                st[(feat, c)].append(X.shape[0] / n0)
        mugs = {"cg": {m: mug["cg"].cpu()}, "hcg": {m: mug["hcg"].cpu()}}
        tmp = o.with_name(o.stem + ".tmp.pt"); torch.save({"fits": res, "mug": mugs, "module": m, "t": t}, tmp); os.replace(tmp, o)
        print(f"[sd93:fit:{a.bb}:t{t}:s{a.stage}] module {mi} ({m}, {N}, H{H}) {len(pos)} words, {len(todo)} cfgs; "
              f"load {tl:.0f}s total {time.perf_counter() - t0:.0f}s", flush=True)
        if ("raw", "p5q1N") in res and (W92 / a.bb / f"t{t}" / "fit_p5q1N.pt").exists():
            z = torch.load(W92 / a.bb / f"t{t}" / "fit_p5q1N.pt", weights_only=False); dm = dc = 0.0
            for kk, mo in res[("raw", "p5q1N")]["mo"].items():
                if kk in z["mo"]:
                    dm = max(dm, float((mo - z["mo"][kk].float()).abs().max()))
                    if kk in z["neg"] and kk in res[("raw", "p5q1N")]["neg"]:
                        dc = max(dc, float((res[("raw", "p5q1N")]["neg"][kk][4] - z["neg"][kk][4].float()).abs().max()))
            print(f"  check raw p5q1N vs run 92 fit: profiles max |diff| {dm:.1e}, centroids {dc:.1e}", flush=True)


# ---------------------------------------------------------------- development maps
def arms_for(bb, stage, t=None):
    if stage == 1:
        b = dict(INC[bb]); A = [dict(b, t=tt, fam=f, src=s) for tt in ((t,) if t else TS) for f in FAMS for s in ("none",) + SRCS]
    else:
        c = choice(bb, stage - 1)["arm"]; A = [dict(c, src="none")]
        if stage == 2:
            A += [dict(c, feat=f, fit=fc) for f in FEATS for fc in ("p5q1N", "p5q1F")]
        elif stage == 3:
            A += [dict(c, fit=fc) for fc in FITS]
        elif stage == 4:
            A += [dict(c, src=s, gain=k, gamma=g) for s in SRCS for k in GAINS for g in GAMMAS]
        elif stage == 5:
            A = [dict(c, src="none", graph=gr) for gr in GRAPHS] + \
                [dict(c, graph=gr, tau=ta, alpha=al) for gr in GRAPHS for ta in TAUS for al in ALPHAS]
        else:
            A = [dict(c, src="none", nd=n) for n in NDS] + [dict(c, nd=n) for n in NDS]
    U = {}
    for x in A:
        U.setdefault(name(x), x)
    return list(U.values())


def need_fits(arms):
    return {(x["t"], x["feat"], x["fit"]) for x in arms if x["src"] != "none"}


def stage_dir(bb, stage):
    return W / bb / f"s{stage}"


def dev(a):
    from PIL import Image
    import jc_ours44 as O44
    import jc_realvoc as R
    arms = arms_for(a.bb, a.stage, a.t); pipe, rec = backbone(a.bb); Wm = R.word_map(); fits = Fits(a.bb, need_fits(arms))
    out = stage_dir(a.bb, a.stage) / (f"maps_t{a.t}" if a.stage == 1 else "maps"); out.mkdir(parents=True, exist_ok=True)
    print(f"[sd93:dev{a.stage}:{a.bb}] {len(arms)} arms; fits {sorted(fits.P)}", flush=True); first = True
    for x in dev_items(a):
        o = out / f"{x['id']}.npz"
        if o.exists():
            continue
        t0 = time.perf_counter(); key, word = O44.keyword({"coco60d": "coco"}.get(x["col"], x["col"]), x["name"], Wm)
        img = np.asarray(Image.open(ROOT / x["path"]).convert("RGB"))
        res = compute(a.bb, pipe, rec, img, key, word, arms, fits, check=first); first = False
        d = {k: v[1].reshape(64, 64).float().cpu().numpy().astype(np.float16) for k, v in res.items()}
        assert all(np.isfinite(v).all() for v in d.values()) and len(d) == len(arms)
        tmp = o.with_name(o.stem + ".tmp.npz"); np.savez(tmp, **d); os.replace(tmp, o)
        print(f"[sd93:dev{a.stage}:{a.bb}] {x['id']} {x['name']} ({word}) {time.perf_counter() - t0:.1f}s", flush=True)


def score(a):
    from multiprocessing import get_context
    X = {x["id"]: x for x in json.loads((W / "dev93" / "items.json").read_text())}; sd = stage_dir(a.bb, a.stage); jobs = []
    for md in sorted(sd.glob("maps*")):
        od = sd / ("scores" + md.name[4:]); od.mkdir(parents=True, exist_ok=True)
        jobs += [(str(f), str(ROOT / X[f.stem]["path"]), str(W / "dev93" / "masks" / f.name), str(od / f.name))
                 for f in sorted(md.glob("*.npz")) if ".tmp" not in f.name]
    with get_context("fork").Pool(a.workers) as p:
        for i, _ in enumerate(p.imap_unordered(S92._score_one, jobs, chunksize=4)):
            if i % 500 == 0:
                print(f"scored {i + 1} / {len(jobs)}", flush=True)
    print(f"scored {len(jobs)} map files ({a.bb}, stage {a.stage})", flush=True)


# ---------------------------------------------------------------- select
class Cols(S92.Cols):
    def __init__(self, it, nb=2000):
        from jc_ladder70 import Set
        self.ix = {c: np.array([i for i, x in enumerate(it) if x["col"] == c]) for c in COLS}
        self.S = {c: Set(np.array([it[i]["cls"] for i in ix]), np.array([it[i]["img"] for i in ix]), nb, seed=SEED)
                  for c, ix in self.ix.items() if len(ix)}


def load_stage(bb, stage):
    X = json.loads((W / "dev93" / "items.json").read_text()); sd = stage_dir(bb, stage); per = defaultdict(dict)
    for d in sorted(sd.glob("scores*")):
        for f in sorted(d.glob("*.npz")):
            if ".tmp" in f.name:
                continue
            z = np.load(f)
            for k, c in zip(z["keys"], z["c"]):
                per[f.stem][str(k)] = c
    it = [x for x in X if x["id"] in per]
    keys = sorted(set.intersection(*[set(per[x["id"]]) for x in it]))
    return it, {k: np.stack([per[x["id"]][k] for x in it]) for k in keys}, len(X)


def select(a):
    it, C, nall = load_stage(a.bb, a.stage); E = Cols(it, a.boot)
    inc = dict(INC[a.bb]) if a.stage == 1 else choice(a.bb, a.stage - 1)["arm"]; ki = name(inc)
    assert ki in C, (ki, list(C)[:5])
    arm_of = {name(x): x for x in arms_for(a.bb, a.stage)} if a.stage > 1 else {name(x): x for t in TS for x in arms_for(a.bb, 1, t)}
    sc = {k: E.score(v[:, I55]) for k, v in C.items()}; cl = {k: E.cols(v[:, I55]) for k, v in C.items()}
    gated_inc = inc["src"] != "none"
    ok = {k for k in sc if all(cl[k][c] >= cl[ki][c] - GUARD for c in cl[ki]) and (k == ki or arm_of[k]["src"] != "none" or not gated_inc)}
    best = max(ok, key=lambda k: (sc[k], k == ki)); top = max(sc, key=lambda k: sc[k])
    adopt = sc[best] >= sc[ki] + MARGIN; win = best if adopt else ki
    res = {"arm": arm_of[win], "name": win, "score": sc[win], "incumbent": ki, "inc_score": sc[ki], "best": best,
           "best_score": sc[best], "top_unguarded": top, "adopted": bool(adopt), "items": len(it), "items_all": nall}
    L = [f"# Run 93 stage {a.stage} ({a.bb}): {STAGE_TXT[a.stage]}\n",
         f"dev93, {len(it)} of {nall} items; guided filter; class-macro mIoU at 0.55, mean of the columns "
         f"({', '.join(f'{c} {len(E.ix[c])}' for c in E.S)}). Rule: best gated arm with no column more than {GUARD} below the "
         f"incumbent replaces it if ≥ {MARGIN} better.\n",
         f"Incumbent `{ki}` {sc[ki]:.4f}; best allowed `{best}` {sc[best]:.4f}; **{'adopted' if adopt else 'incumbent kept'}**. "
         f"Best without the guard: `{top}` {sc[top]:.4f}.\n"]
    d = E.boot(C[best][:, I55]) - E.boot(C[ki][:, I55])
    L.append(f"Best − incumbent {sc[best] - sc[ki]:+.4f} [{np.percentile(d, 2.5):+.4f}, {np.percentile(d, 97.5):+.4f}] (descriptive)\n")
    if a.stage == 6:
        k = win; ts = {th: E.score(C[k][:, i]) for i, th in enumerate(THRS)}; bt = max(ts, key=lambda th: (ts[th], th == 0.55))
        thr = bt if ts[bt] >= ts[0.55] + MARGIN else 0.55; res["thr"] = thr; res["thr_scores"] = ts
        L.append("Threshold on the chosen arm: " + ", ".join(f"{th:g} {v:.4f}" for th, v in ts.items()) + f" → **{thr:g}**\n")
    L += ["| Arm | Score | " + " | ".join(E.S) + " | guard |", "|---|---:|" + "---:|" * len(E.S) + "---|"]
    order = sorted(sc, key=lambda k: -sc[k]); show = order[:30] + [k for k in order[30:] if k == ki or "|none" in k]
    for k in show:
        L.append(f"| `{k}`{' (incumbent)' if k == ki else ''} | {sc[k]:.4f} | " + " | ".join(f"{cl[k][c]:.4f}" for c in E.S) +
                 f" | {'ok' if k in ok else 'fails'} |")
    txt = "\n".join(L) + "\n"; print(txt)
    (W / a.bb / f"choice{a.stage}.json").write_text(json.dumps(res, indent=1)); OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"stage{a.stage}_{a.bb}.md").write_text(txt)


# ---------------------------------------------------------------- evaluation
def eval_(a):
    import jc_realvoc as R
    old = dict(INC[a.bb]); new = choice(a.bb, 6)["arm"]
    arms = {"old-n": dict(old, src="none"), "old-g": old, "new-n": dict(new, src="none"), "new-g": new}
    pipe, rec = backbone(a.bb); Wm = R.word_map(); fits = Fits(a.bb, need_fits(arms.values()))
    dom = "real" if a.src in ("voc", "context", "coco") else "gen"; s = a.src if dom == "real" else a.src[1:]
    out = W / a.bb / "eval" / f"cap_{dom}_{s}"; out.mkdir(parents=True, exist_ok=True)
    ref = W92 / a.bb / "eval" / f"cap_{dom}_{s}"; nchk = 0
    print(f"[sd93:eval:{a.bb}:{a.src}] old {name(old)}; new {name(new)}", flush=True)
    for x in S92.eval_items(a):
        o = out / f"{x['id']}.npz"
        if o.exists():
            continue
        t0 = time.perf_counter(); img, key, word, cls = S92.eval_image(a.src, x, Wm)
        res = compute(a.bb, pipe, rec, img, key, word, list({name(v): v for v in arms.values()}.values()), fits, check=nchk == 0)
        nm = list(arms); arr = np.stack([res[name(arms[n])][0].float().cpu().numpy() for n in nm] +
                                        [res[name(arms[n])][1].float().cpu().numpy() for n in nm]).reshape(-1, 64, 64)
        assert np.isfinite(arr).all()
        extra = {"cls": cls}
        if dom == "real":
            extra["area"] = float(x["area"])
        else:
            z = np.load(x["gen"]); extra.update(truth=z["truth"], image=z["image"], half=z["half"], wi=z["wi"])
        if nchk < 5 and (ref / f"{x['id']}.npz").exists():
            zr = np.load(ref / f"{x['id']}.npz"); rn = [str(v) for v in zr["names"]]
            mine = {f"{n}|seed": arr[i] for i, n in enumerate(nm)} | {f"{n}|R2": arr[len(nm) + i] for i, n in enumerate(nm)}
            print("  check old vs run 92 capture: " + ", ".join(
                f"{p} {float(np.abs(mine[p] - zr['maps'][rn.index(p)].astype(np.float32)).max()):.1e}"
                for p in ("old-n|R2", "old-g|R2") if p in rn), flush=True)
            nchk += 1
        tmp = o.with_name(o.stem + ".tmp.npz")
        np.savez(tmp, maps=arr.astype(np.float16), names=np.array([f"{n}|seed" for n in nm] + [f"{n}|R2" for n in nm]), **extra)
        os.replace(tmp, o)
        print(f"[sd93:eval:{a.bb}:{a.src}] {x['id']} {cls} {time.perf_counter() - t0:.1f}s", flush=True)


# ---------------------------------------------------------------- report
def report(a):
    import jc_score44 as S44
    from jc_ladder70 import Set
    from jc_real44 import VOC20
    D30, H30 = split30()
    THRG = [round(float(v), 3) for v in S44.THR]
    sets = [("real", "voc", "PASCAL VOC"), ("real", "context", "PASCAL Context"), ("real", "coco", "COCO-Object"),
            ("gen", "voc", "VOC-Sim"), ("gen", "coco", "COCO-Cap")]
    thr = {bb: choice(bb, 6).get("thr", 0.55) if (W / bb / "choice6.json").exists() else 0.55 for bb in BBS}

    def load(bb, dom, s):
        d = W / bb / "eval" / f"scores_{dom}_{s}"
        fs = sorted(f for f in d.glob("*.npz") if ".tmp" not in f.name) if d.exists() else []
        return {f.stem: np.load(f) for f in fs} if fs else None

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
            subs += [("COCO, 20 VOC classes", np.isin(cls, VOC20)), ("COCO, 30 dev classes", np.isin(cls, D30)),
                     ("COCO, 30 held-out classes", np.isin(cls, H30))]
            assert sum(int(s_.sum()) for _, s_ in subs[1:]) == len(ids), "COCO classes outside the three groups"
        for lab, sel in subs:
            D[lab] = (Set(cls[sel], grp[sel], a.boot, seed=SEED), {k: v[sel] for k, v in val.items()}, int(sel.sum()))
    rows = [("SD 2.1, run 76 settings, no gate", "sd21:old-n"), ("SD 2.1, run 76 settings, NEGATE", "sd21:old-g"),
            ("SD 2.1, run 93 settings, no gate", "sd21:new-n"), ("SD 2.1, run 93 settings, NEGATE", "sd21:new-g"),
            ("SD 1.5, paper settings, no gate", "sd15:old-n"), ("SD 1.5, paper settings, NEGATE", "sd15:old-g"),
            ("SD 1.5, run 93 settings, no gate", "sd15:new-n"), ("SD 1.5, run 93 settings, NEGATE", "sd15:new-g")]
    L = ["# Run 93: SD 2.1 vs SD 1.5 after a broader search on each backbone (`PLAN.md`)\n",
         f"Class-macro mIoU, guided filter; threshold 0.55 for old settings, the selected one for new (SD 2.1 {thr['sd21']:g}, "
         f"SD 1.5 {thr['sd15']:g}). Photo / image bootstrap ({a.boot}). New settings:",
         *(f"- {bb}: `{choice(bb, 6)['name']}`" for bb in BBS if (W / bb / 'choice6.json').exists()), "",
         "| | " + " | ".join(f"{k} ({v[2]})" for k, v in D.items()) + " |", "|---|" + "---:|" * len(D)]
    for lab, k in rows:
        L.append(f"| {lab} | " + " | ".join(f"{S.miou(V[k]):.3f}" for S, V, _ in D.values()) + " |")
    L += ["\n## Differences [95%]\n", "| | " + " | ".join(D) + " |", "|---|" + "---|" * len(D)]
    comps = (("SD 2.1 run 93 − SD 1.5 paper (NEGATE)", "sd21:new-g", "sd15:old-g"),
             ("SD 2.1 run 93 − SD 1.5 run 93 (NEGATE)", "sd21:new-g", "sd15:new-g"),
             ("SD 2.1 run 93 − run 76 (NEGATE)", "sd21:new-g", "sd21:old-g"),
             ("SD 1.5 run 93 − paper (NEGATE)", "sd15:new-g", "sd15:old-g"),
             ("SD 2.1 run 93 − SD 1.5 paper (no gate)", "sd21:new-n", "sd15:old-n"),
             ("SD 2.1 gate gain, run 93", "sd21:new-g", "sd21:new-n"), ("SD 2.1 gate gain, run 76", "sd21:old-g", "sd21:old-n"),
             ("SD 1.5 gate gain, paper", "sd15:old-g", "sd15:old-n"))
    for lab, x, y in comps:
        c = []
        for S, V, _ in D.values():
            d = S.boot(V[x]) - S.boot(V[y]); c.append(f"{S.miou(V[x]) - S.miou(V[y]):+.3f} [{np.nanpercentile(d, 2.5):+.3f}, {np.nanpercentile(d, 97.5):+.3f}]")
        L.append(f"| {lab} | " + " | ".join(c) + " |")
    real = [k for k in ("PASCAL VOC", "PASCAL Context", "COCO-Object") if k in D]
    if len(real) == 3:
        for lab, x, y, prim in (("Primary: SD 2.1 run 93 − SD 1.5 paper", "sd21:new-g", "sd15:old-g", True),
                                ("Secondary: SD 2.1 run 93 − SD 1.5 run 93", "sd21:new-g", "sd15:new-g", False)):
            pt = np.mean([D[k][0].miou(D[k][1][x]) - D[k][0].miou(D[k][1][y]) for k in real])
            bd = np.mean([D[k][0].boot(D[k][1][x]) - D[k][0].boot(D[k][1][y]) for k in real], 0)
            lo, hi = np.nanpercentile(bd, 2.5), np.nanpercentile(bd, 97.5)
            L += [f"\n**{lab} (NEGATE), mean over the three real sets = {pt:+.3f} [{lo:+.3f}, {hi:+.3f}] → "
                  f"{'PASSED' if lo > 0 else 'FAILED'}**{' (primary; lower bound must be > 0)' if prim else ' (descriptive)'}\n"]
    txt = "\n".join(L) + "\n"; print(txt); OUT.mkdir(parents=True, exist_ok=True); (OUT / f"result{a.tag}.md").write_text(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    for c in ("items", "pmean", "fit", "dev", "score", "select", "eval", "report"):
        p = sp.add_parser(c); p.add_argument("--bb", choices=BBS, default="sd21"); p.add_argument("--t", type=int, default=0)
        p.add_argument("--stage", type=int, default=1); p.add_argument("--mods", default="")
        p.add_argument("--src", choices=["voc", "context", "coco", "gvoc", "gcoco"], default="voc")
        p.add_argument("--shard", type=int, default=0); p.add_argument("--num-shards", type=int, default=1)
        p.add_argument("--limit", type=int, default=0); p.add_argument("--workers", type=int, default=16)
        p.add_argument("--boot", type=int, default=2000); p.add_argument("--tag", default="")
        p.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    {"items": items, "pmean": pmean, "fit": fit, "dev": dev, "score": score, "select": select, "eval": eval_, "report": report}[a.cmd](a)
