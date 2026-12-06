#!/usr/bin/env python3
"""Run 90 (runs/90_negative_contamination/PLAN.md; env trdp): are the gate's negatives contaminated by the word's own region?

jobs (CPU)      the 2,260 profile photos of runs 42 / 44 with their negative and positive assignments -> <W>/jobs.json
pass (GPU)      runs 42 / 44's pass; top-1% negative and top-5% positive query indices (+ features, Context words)
                                                                                                   -> <W>/pass/<img>.npz
measure (CPU)   COCO-Stuff regions -> on-region flags per query, Part 1 table                     -> <W>/onreg/, <W>/part1.json
fit (CPU)       negative centroids N / OQ / OP / F for the 59 Context words                        -> <W>/fit90.pt
items (CPU)     PASCAL Context train items (non-val images with Context labels, area >= 1%)        -> <W>/items_train.json
capture (GPU)   u- L N OQ OP F -> seed, R2 (run 66's real format)                                 -> <W>/dev/cap_real_context/
score (CPU)     run 66's real scorer on the train items                                            -> <W>/dev/scores_real_context/
report                                                                                             -> runs/90_negative_contamination/result{tag}.md
Env: D166_GUIDED=R2 D166_CRF= for score.
"""
from __future__ import annotations

import argparse, json, math, os, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
W = Path(os.environ.get("NEG90_WORK", "/home/shafa/sg_comp/jc_neg90"))
os.environ.setdefault("D166_WORK", str(W / "dev"))
OUT = ROOT / "runs/90_negative_contamination"
STUFF = ROOT / "datasets/cocostuff"
CTX_SEG = ROOT / "datasets/pascal_context/SegmentationClass"
CTX_VAL = ROOT / "other repositories/nerve/data/voc/context_val.txt"
VOC_JPG = ROOT / "datasets/voc2012/VOCdevkit/VOC2012/JPEGImages"
ARMS = ("N", "OQ", "OP", "F")
SEEDS = ("u-", "L") + ARMS
PROPS = ("seed", "R2")
ON_COVER, PRESENT = 0.5, 0.01
# run 44's new words -> COCO-Stuff label ids (1-based, labels.txt); fixed in PLAN.md before any measurement
REGION44 = {
    "bag": [27, 31], "bedclothes": [93], "building": [96, 128, 158], "cabinet": [98, 108], "ceiling": [102, 103],
    "cloth": [104, 168], "computer": [73], "curtain": [109], "door": [112], "fence": [113, 146],
    "floor": [114, 115, 116, 117, 118], "flower": [119], "food": [121, 122, 153, 170] + list(range(52, 62)), "grass": [124],
    "ground": [111, 125, 126, 136, 154], "light": [130], "mountain": [127, 135], "plate": [], "platform": [144], "road": [149],
    "rock": [150, 162], "shelves": [156], "sidewalk": [140], "sign": [13], "sky": [106, 157], "snow": [159],
    "table": [67, 110, 165], "track": [147], "tree": [169], "wall": [171, 172, 173, 174, 175, 176, 177],
    "water": [148, 155, 178], "window": [180, 181], "wood": [182]}
V2C = {"aeroplane": "airplane", "motorbike": "motorcycle", "sofa": "couch"}


def _O():
    import jc_ov42 as O
    return O


def _labels():
    L = {}
    for l in (STUFF / "labels.txt").read_text().splitlines():
        if ":" in l:
            i, n = l.split(":", 1); L[n.strip()] = int(i)
    return L


def region_ids():
    """word -> COCO-Stuff label ids (1-based) for the 80 COCO words and run 44's 33 words."""
    O = _O(); L = _labels(); R = {c: [L[V2C.get(c, c)]] for c in O.CLS80}
    assert all(0 < v[0] <= 91 for v in R.values()); R.update(REGION44); return R


def ctx_keys():
    """the 59 Context classes -> profile key (dining table -> run 44's 'table')."""
    from jc_real44 import CTX59
    return {c: ("table" if c == "dining table" else c) for c in CTX59}


def stuff_map(img):
    """COCO-Stuff label per pixel, 1-based (0 = unlabeled); png value = id - 1, 255 = unlabeled."""
    from PIL import Image
    v = np.asarray(Image.open(STUFF / "stuffthingmaps_trainval2017" / "train2017" / f"{img:012d}.png")).astype(np.int16)
    return np.where(v == 255, 0, v + 1)


# ---------------------------------------------------------------- jobs
def jobs(a):
    O = _O(); import jc_ours44 as O44
    P42 = [p for p in json.loads((O.WORK / "items_prof.json").read_text())["items"] if p["rank"] < 20]
    J44 = json.loads((O44.WORK / "items_prof44.json").read_text())["jobs"]
    J = {}
    for p in P42:
        J[p["img"]] = {"img": p["img"], "path": p["path"], "own": p["cls"], "id42": p["id"], "pos42": p["cls"],
                       "neg42": p["negw"], "id44": None, "pos44": None, "neg44": []}
    for j in J44:
        x = J.setdefault(j["img"], {"img": j["img"], "path": j["path"], "own": j["own"], "id42": None, "pos42": None, "neg42": []})
        assert x["own"] == j["own"], (j, x)
        x.update(id44=j["id"], pos44=j["pos"], neg44=j["negw"])
    X = [J[i] for i in sorted(J)]
    W.mkdir(parents=True, exist_ok=True); (W / "jobs.json").write_text(json.dumps(X))
    print(f"jobs {len(X)}: run 42 photos {sum(x['id42'] is not None for x in X)}, run 44 photos {sum(x['id44'] is not None for x in X)}, "
          f"negative pairs 42 {sum(len(x['neg42']) for x in X)} / 44 {sum(len(x['neg44']) for x in X)}", flush=True)


def _jobs(a):
    X = json.loads((W / "jobs.json").read_text())
    if a.limit:                                   # smoke: first photos of each source
        X = [x for x in X if x["pos44"]][: a.limit] + [x for x in X if not x["pos44"]][: a.limit]
    return X[a.shard::a.num_shards]


# ---------------------------------------------------------------- pass
def pass_(a):
    import torch
    from PIL import Image
    O = _O(); import jc_ours44 as O44
    R, T = O.R, O.T
    words = sorted(set(O.CLS80) | set(O44.NEW)); keys = set(words) if a.all else set(ctx_keys().values())
    pipe, rec = R.load(); Wm = R.word_map(); K = T.class_keys({"pipe": pipe, "ca_modules": rec.ca_order}, words)
    out = W / ("pass80" if a.all else "pass"); out.mkdir(parents=True, exist_ok=True); nchk = 0
    with torch.no_grad():
        for x in _jobs(a):
            o = out / f"{x['img']}.npz"
            if o.exists():
                continue
            t0 = time.perf_counter(); w = x["own"]; pw = w if w in O44.SYN44 else O.pword(w, Wm)
            R.one_pass(pipe, rec, np.asarray(Image.open(O.COCO / x["path"]).convert("RGB")), f"A photograph of a {pw}", pw)
            Q = R.qbar(rec); d = {"modules": np.array(rec.ca_order)}
            chk = nchk < 3; z42 = np.load(O.WORK / "dump" / f"{x['id42']}.npz") if chk and x["id42"] else None
            z44 = np.load(O44.WORK / "dump44" / f"{x['id44']}.npz") if chk and x["id44"] else None
            dmax = 0.0
            for mi, m in enumerate(rec.ca_order):
                N = Q[m].shape[0]; ko, kn = max(1, round(T.TOP_OBJ * N)), max(1, round(T.TOP_SPUR * N)); d[f"n.{mi:02d}"] = N
                todo = []
                if x["pos42"]:
                    todo.append(("p", "42", x["pos42"], ko))
                if x["pos44"]:
                    todo.append(("p", "44", x["pos44"], ko))
                todo += [("n", "42", v, kn) for v in x["neg42"]] + [("n", "44", v, kn) for v in x["neg44"]]
                for kind, src, v, k in todo:
                    idx = O.word_attn(rec, K, v, m).topk(k).indices
                    d[f"{kind}i.{src}.{v}.{mi:02d}"] = idx.cpu().numpy().astype(np.int16)
                    if v in keys:
                        f = Q[m][idx]
                        d[f"{kind}f.{src}.{v}.{mi:02d}"] = f.cpu().numpy().astype(np.float16)
                        if chk and kind == "n":
                            ref = (z42 if src == "42" else z44)[f"n_{mi:02d}_{(O.CLS80 if src == '42' else O44.NEW).index(v):02d}"]
                            dmax = max(dmax, float(np.abs(d[f"nf.{src}.{v}.{mi:02d}"].astype(np.float32) - ref.astype(np.float32)).max()))
                        elif chk and kind == "p":
                            ref = (z42 if src == "42" else z44)[f"o_{mi:02d}"]
                            dmax = max(dmax, float(np.abs(f.sum(0).cpu().numpy() - ref).max()))
            if chk:
                print(f"check {x['img']} features vs runs 42/44 dumps: max |diff| {dmax:.1e}", flush=True); nchk += 1
            tmp = o.with_name(o.stem + ".tmp.npz"); np.savez(tmp, **d); os.replace(tmp, o)
            print(f"[neg90:pass] {x['img']} own {w} neg {len(x['neg42'])}+{len(x['neg44'])} {time.perf_counter() - t0:.1f}s", flush=True)
            rec.clear()


# ---------------------------------------------------------------- measure
def _measure_one(x):
    import torch, torch.nn.functional as F
    torch.set_num_threads(1)
    R = region_ids(); lab = stuff_map(x["img"]); z = np.load(W / "pass" / f"{x['img']}.npz")
    res = {}; on = {}
    for k in z.files:
        if k[1:2] != "i":
            continue
        _, src, v, mi = k.split("."); mi = int(mi); kind = k[0]
        ids = R[v]; mask = np.isin(lab, ids) if ids else np.zeros(lab.shape, bool)
        r = math.isqrt(int(z[f"n.{mi:02d}"]))
        if (v, r) not in on:
            cov = F.adaptive_avg_pool2d(torch.from_numpy(mask.astype(np.float32))[None, None], r)[0, 0].reshape(-1).numpy()
            on[(v, r)] = (cov >= ON_COVER, float(mask.mean()))
        flags, frac = on[(v, r)]; idx = z[k].astype(np.int64)
        res[f"{kind}.{src}.{v}.{mi:02d}"] = flags[idx]
        res[f"c.{src}.{v}.{mi:02d}"] = np.float32(flags.mean())       # chance: share of cells on region
        res[f"a.{src}.{v}"] = np.float32(frac)                         # region share of the photo
    o = W / "onreg" / f"{x['img']}.npz"; np.savez(o, **res); return x["img"]


def measure(a):
    from multiprocessing import get_context
    X = [x for x in _jobs(a) if (W / "pass" / f"{x['img']}.npz").exists()]
    (W / "onreg").mkdir(parents=True, exist_ok=True)
    _check_stuff()
    with get_context("fork").Pool(a.workers) as p:
        for _ in p.imap_unordered(_measure_one, X, chunksize=4):
            pass
    O = _O(); import jc_ours44 as O44
    acc = defaultdict(lambda: np.zeros(7))   # word -> [neg photos, present, neg q, neg on, chance*q, pos q, pos on]
    for x in X:
        z = np.load(W / "onreg" / f"{x['img']}.npz")
        for src, vs, kind in (("42", x["neg42"], "n"), ("44", x["neg44"], "n"), ("42", [x["pos42"]] if x["pos42"] else [], "p"),
                              ("44", [x["pos44"]] if x["pos44"] else [], "p")):
            for v in vs:
                s = acc[(src, v)]
                if kind == "n":
                    s[0] += 1; s[1] += float(z[f"a.{src}.{v}"]) >= PRESENT
                mi = 0
                while f"{kind}.{src}.{v}.{mi:02d}" in z.files:
                    f = z[f"{kind}.{src}.{v}.{mi:02d}"]
                    if kind == "n":
                        s[2] += len(f); s[3] += f.sum(); s[4] += len(f) * float(z[f"c.{src}.{v}.{mi:02d}"])
                    else:
                        s[5] += len(f); s[6] += f.sum()
                    mi += 1
    P = {f"{src}|{v}": dict(zip(("neg_photos", "present", "neg_q", "neg_on", "chance_q", "pos_q", "pos_on"), map(float, s)))
         for (src, v), s in acc.items()}
    (W / f"part1{a.tag}.json").write_text(json.dumps(P)); print(f"part1: {len(P)} (source, word) rows", flush=True)


def _check_stuff():
    """COCO-Stuff value convention: person pixels (id 1) vs the instances json's person masks on a few photos."""
    O = _O(); C40 = O.C40
    X = json.loads((W / "jobs.json").read_text())[:40]
    d = json.loads((O.COCO / "annotations/instances_train2017.json").read_text())
    want = {x["img"] for x in X}; by = defaultdict(list); imgs = {i["id"]: i for i in d["images"] if i["id"] in want}
    for an in d["annotations"]:
        if an["image_id"] in want and an["category_id"] == 1 and not an["iscrowd"]:
            by[an["image_id"]].append(an)
    ious = []
    for i in sorted(by)[:5]:
        im = imgs[i]; t = np.zeros((im["height"], im["width"]), bool)
        for an in by[i]:
            t |= C40.rasterize(an["segmentation"], im["height"], im["width"])
        p = stuff_map(i) == 1; ious.append(float((p & t).sum() / max((p | t).sum(), 1)))
    print(f"check COCO-Stuff person (id 1) vs instance masks, IoU on {len(ious)} photos: {[round(v, 3) for v in ious]}", flush=True)
    assert ious and min(ious) > 0.5


# ---------------------------------------------------------------- fit
def fit(a):
    import torch, torch.nn.functional as F
    O = _O(); import jc_ours44 as O44
    M = O.M; X = _jobs(a)
    F42 = torch.load(O.WORK / "fit.pt", weights_only=False); mods = F42["modules"]; P42 = F42["fit"]["20"]
    P44 = torch.load(O44.WORK / "fit44.pt", weights_only=False)["fit"]
    MO = {**P42["mo"], **P44["mo"]}; NEG = {**P42["neg"], **P44["neg"]}
    keys = sorted(set(ctx_keys().values())); src_of = {k: ("44" if k in O44.SYN44 else "42") for k in keys}
    oid = lambda x, s: x["id42"] if s == "42" else x["id44"]
    rows = defaultdict(list); pos = defaultdict(list)          # (key, mi) -> [(order id, feats, on, present)]
    for x in X:
        z = np.load(W / "pass" / f"{x['img']}.npz"); r = np.load(W / "onreg" / f"{x['img']}.npz")
        for s, vs in (("42", x["neg42"]), ("44", x["neg44"])):
            for v in vs:
                if v not in keys or src_of[v] != s:
                    continue
                pres = float(r[f"a.{s}.{v}"]) >= PRESENT
                for mi in range(len(mods)):
                    rows[(v, mi)].append((oid(x, s), z[f"nf.{s}.{v}.{mi:02d}"], r[f"n.{s}.{v}.{mi:02d}"], pres))
        for s, v in (("42", x["pos42"]), ("44", x["pos44"])):
            if v and v in keys and src_of[v] == s:
                for mi in range(len(mods)):
                    pos[(v, mi)].append(z[f"pf.{s}.{v}.{mi:02d}"])
    FIT = {arm: {} for arm in ARMS}; ST = {}; dN = 0.0
    for (v, mi), L in sorted(rows.items()):
        m = mods[mi]; L.sort(key=lambda t: t[0])
        feats = torch.cat([torch.from_numpy(t[1].astype(np.float32)) for t in L])
        on = torch.from_numpy(np.concatenate([t[2] for t in L])); pres = torch.cat([torch.full((len(t[2]),), t[3]) for t in L])
        mo = F.normalize(MO[(v, m)].float(), dim=0); Xn = F.normalize(feats, dim=1); cos = Xn @ mo
        P = pos.get((v, mi))
        tau = float((F.normalize(torch.from_numpy(np.concatenate(P).astype(np.float32)), dim=1) @ mo).median()) if P else float("inf")
        keep = {"N": torch.ones_like(on), "OQ": ~on, "OP": ~pres, "F": cos < tau}
        for arm, k in keep.items():
            Xa = Xn[k] if int(k.sum()) > 0 else Xn
            C4, _, _ = M.cluster(Xa, 4); FIT[arm][(v, m)] = {4: C4}
            ST[(arm, v, mi)] = (int(k.sum()), int(len(k)))
        rm = ~keep["F"]
        ST[("Fpr", v, mi)] = (int((rm & on).sum()), int(rm.sum()), int(on.sum()))
        if not a.limit:
            dN = max(dN, float((FIT["N"][(v, m)][4] - NEG[(v, m)][4].float().cpu()).abs().max()))
    print(f"fit90: {len(rows)} (word, module) pairs; N vs method centroids max |diff| {dN:.1e}", flush=True)
    torch.save({"fit": FIT, "stats": ST, "modules": mods, "n_vs_L": dN}, W / f"fit90{a.tag}.pt")


# ---------------------------------------------------------------- Context train items
def items(a):
    from PIL import Image
    from jc_real44 import CTX59
    val = {l.strip() for l in open(CTX_VAL) if l.strip()}
    ids = sorted(f.stem for f in CTX_SEG.glob("*.png") if f.stem not in val); X = []
    for v in ids:
        m = np.array(Image.open(CTX_SEG / f"{v}.png"))
        for i in np.unique(m):
            i = int(i)
            if 0 < i <= 59:
                ar = float((m == i).mean())
                X.append({"id": f"ctx_{v}_{i:02d}", "img": v, "path": str((VOC_JPG / f"{v}.jpg").relative_to(ROOT)), "cls": CTX59[i - 1],
                          "ci": i, "area": ar, "primary": ar >= 0.01})
    P = [x for x in X if x["primary"]]
    W.mkdir(parents=True, exist_ok=True); (W / "items_train.json").write_text(json.dumps(X))
    print(f"Context train: photos {len(ids)}, items {len(X)}, primary {len(P)}, classes {len({x['cls'] for x in P})}", flush=True)


# ---------------------------------------------------------------- capture
def capture(a):
    import torch
    from PIL import Image
    import jc_ours44 as O44
    import jc_d166 as D66
    R, R37, G36, M, DEV = O44.R, O44.R37, O44.G36, O44.M, O44.DEV
    pipe, rec = R.load(); Wm = R.word_map()
    P42 = torch.load(O44.O.WORK / "fit.pt", weights_only=False)["fit"]["20"]; P44 = torch.load(O44.WORK / "fit44.pt", weights_only=False)["fit"]
    PL = {"mo": {**P42["mo"], **P44["mo"]}, "neg": {**P42["neg"], **P44["neg"]}}
    F90 = torch.load(W / f"fit90{a.fit_tag}.pt", weights_only=False)["fit"]
    PA = {"L": M.to_dev(PL)}
    for arm in ARMS:
        PA[arm] = M.to_dev({"mo": PL["mo"], "neg": {**PL["neg"], **F90[arm]}})
    X = [x for x in json.loads((W / "items_train.json").read_text()) if x["primary"]][a.shard::a.num_shards]
    X = X[:a.limit] if a.limit else X
    out = W / "dev" / "cap_real_context"; out.mkdir(parents=True, exist_ok=True); checked = False
    w_u = torch.full((len(R.CA_IDX),), 1 / len(R.CA_IDX), device=DEV)
    with torch.no_grad():
        for x in X:
            o = out / f"{x['id']}.npz"
            if o.exists():
                continue
            t0 = time.perf_counter(); key, word = O44.keyword("context", x["cls"], Wm)
            R.one_pass(pipe, rec, np.asarray(Image.open(ROOT / x["path"]).convert("RGB")), f"A photograph of a {word}", word)
            Q = R.qbar(rec); res = {m: math.isqrt(q.shape[0]) for m, q in Q.items()}; G = {"u-": None}; miss = 0
            for arm, P in PA.items():
                base = {m: g for m, q in Q.items() if (g := R37.g_mk4(P, key, m, q)) is not None}
                G[arm] = G36.consensus(base, {m: (1.0 if res[m] < 64 else 0.0) for m in base}) if base else {}
                miss = max(miss, len(Q) - len(base))
            S = torch.stack([R.make_seed(rec, w_u, None if G[s] is None else R37.powered(G[s], Q, 1.0)).float().reshape(-1) for s in SEEDS])
            if not checked:
                print(f"check {x['id']} seed N vs L: max |diff| {float((S[2] - S[1]).abs().max()):.1e}", flush=True); checked = True
            S = D66.mmb(S); Gr = D66.graph([rec.pair_qk[m] for m in D66.UP]); _, R2 = D66.d1_r2(Gr, S); del Gr
            maps = {"seed": S, "R2": R2}
            arr = np.stack([maps[p][i].float().cpu().numpy().reshape(64, 64) for i in range(len(SEEDS)) for p in PROPS])
            assert np.isfinite(arr).all()
            tmp = o.with_name(o.stem + ".tmp.npz")
            np.savez(tmp, maps=arr.astype(np.float16), names=np.array([f"{s}|{p}" for s in SEEDS for p in PROPS]), cls=x["cls"],
                     key=key, miss=miss, area=float(x["area"]))
            os.replace(tmp, o)
            print(f"[neg90:ctx-train] {x['id']} {x['cls']} -> {key} {time.perf_counter() - t0:.1f}s", flush=True)
            rec.clear(); torch.cuda.empty_cache()


def score(a):
    from multiprocessing import get_context
    import jc_d166 as D66
    out = D66.W / "scores_real_context"; out.mkdir(parents=True, exist_ok=True)
    X = [x for x in json.loads((W / "items_train.json").read_text()) if x["primary"]]
    jobs_ = [("real", "context", x, str(out / f"{x['id']}.npz")) for x in X if (D66.W / "cap_real_context" / f"{x['id']}.npz").exists()]
    with get_context("fork").Pool(a.workers) as p:
        for _ in p.imap_unordered(D66.score_one, jobs_, chunksize=8):
            pass
    print(f"scored {len(jobs_)} Context train items", flush=True)


# ---------------------------------------------------------------- report
def report(a):
    import torch
    import jc_score44 as S44
    import jc_ours44 as O44
    from jc_ladder70 import Set
    at = lambda v: v[S44.T55] if v.ndim == 2 else v
    P1 = json.loads((W / f"part1{a.fit_tag}.json").read_text()); FT = torch.load(W / f"fit90{a.fit_tag}.pt", weights_only=False)
    keys = ctx_keys(); src_of = lambda k: "44" if k in O44.SYN44 else "42"
    L = ["# Run 90: contamination of the gate's negatives (`PLAN.md`)\n"]
    # ---- Part 1
    def row(k):
        p = P1.get(f"{src_of(k)}|{k}")
        if not p or not p["neg_q"]:
            return None
        c = p["neg_on"] / p["neg_q"]; ch = p["chance_q"] / p["neg_q"]
        return (p["present"] / max(p["neg_photos"], 1), c, ch, c / ch if ch > 0 else float("nan"),
                p["pos_on"] / p["pos_q"] if p["pos_q"] else float("nan"), int(p["neg_photos"]))
    L += ["## Part 1: measurement (descriptive)\n",
          "Negatives = the word's top-1% queries in its negative photos (captions without the word). On region = the word's COCO-Stuff region covers ≥ 50% of the query cell. "
          "Chance = share of cells on region in the same photos and modules.\n",
          "| Context word | profile source | negative photos | photos containing region | negative queries on region | chance | ratio | positive queries on region |",
          "|---|---|---:|---:|---:|---:|---:|---:|"]
    grp = defaultdict(lambda: np.zeros(4))
    for c in sorted(keys, key=lambda c: (src_of(keys[c]), c)):
        k = keys[c]; r = row(k)
        if r is None:
            L.append(f"| {c} | run {src_of(k)} | — | — | — | — | — | — |"); continue
        L.append(f"| {c} | run {src_of(k)} | {r[5]} | {r[0]:.0%} | {r[1]:.1%} | {r[2]:.1%} | {r[3]:.1f}× | {r[4]:.0%} |")
        p = P1[f"{src_of(k)}|{k}"]
        if REGION44.get(k, [0]):
            grp[src_of(k)] += [p["present"], p["neg_photos"], p["neg_on"], p["neg_q"]]
    for s, nm in (("44", "run 44's words (mostly stuff)"), ("42", "COCO-word Context classes")):
        g = grp[s]
        if g[1]:
            L.append(f"\n- Pooled, {nm}: photos containing region {g[0] / g[1]:.0%}; negative queries on region {g[2] / g[3]:.1%}.")
    ctrl = [(v.split("|")[1], P1[v]) for v in P1 if v.startswith("42|") and P1[v]["neg_q"]]
    if ctrl:
        pr = sum(p["present"] for _, p in ctrl) / sum(p["neg_photos"] for _, p in ctrl); qn = sum(p["neg_on"] for _, p in ctrl) / sum(p["neg_q"] for _, p in ctrl)
        L.append(f"- Control, all 80 COCO words (run 42): photos containing the object {pr:.0%}; negative queries on the object {qn:.1%}.")
    # ---- Part 2
    d = W / "dev" / "scores_real_context"
    Z = [np.load(f) for f in sorted(d.glob("*.npz")) if ".tmp" not in f.name]
    if Z:
        cls = np.array([str(z["cls"]) for z in Z]); img = np.array([str(z["img"]) for z in Z])
        get = lambda s, sub=None: np.stack([at(z[f"{s}|R2|g"]) for z, k in zip(Z, sub if sub is not None else [True] * len(Z)) if k])
        S = Set(cls, img, a.boot); base = get("L")
        L += [f"\n## Part 2: Context train ({len(Z)} items, {len(set(img))} photos), class-macro mIoU at 0.55 after R2 + edge-aware filter\n",
              "| Arm | mIoU | Δ vs L [95%] |", "|---|---:|---|"]
        D = {}
        for s in SEEDS:
            m = S.miou(get(s))
            if s == "L":
                L.append(f"| L (method) | {m:.3f} | — |"); continue
            D[s] = S.delta(get(s), base); L.append(f"| {s} | {m:.3f} | {D[s][0]:+.3f} [{D[s][1]:+.3f}, {D[s][2]:+.3f}] |")
        ok_chk = abs(D["N"][0]) <= 0.003; best = max(("OQ", "OP"), key=lambda s: D[s][0]); cost = D[best][0] >= 0.010
        fpass = cost and D["F"][0] >= 0.010 and D["F"][1] > 0
        L += ["\n### Rules (pre-registered)\n",
              f"1. Check Δ(N − L) within ±0.003: {D['N'][0]:+.4f} → **{'holds' if ok_chk else 'FAILS'}** (centroids N vs method max |diff| {FT['n_vs_L']:.1e}).",
              f"2. Better oracle: **{best}**, Δ {D[best][0]:+.3f} [{D[best][1]:+.3f}, {D[best][2]:+.3f}] → "
              + ("**contamination costs ≥ +0.010**." if cost else "**below +0.010: contamination does not cost measurable accuracy; run 90 closes.**"),
              f"3. Label-free F: Δ {D['F'][0]:+.3f} [{D['F'][1]:+.3f}, {D['F'][2]:+.3f}] → "
              + ("**PASS: confirmation on Context val, VOC, COCO (amendment)**." if fpass else
                 ("**FAIL**." if cost else "not taken further (rule 2); descriptive."))]
        for s_, nm in (("44", "run 44's 33 words"), ("42", "the 26 COCO-word classes")):
            sub = np.array([src_of(keys[c]) == s_ for c in cls])
            if sub.any():
                Ss = Set(cls[sub], img[sub], a.boot); b = get("L", sub)
                L.append(f"\n**{nm}** ({int(sub.sum())} items): L {Ss.miou(b):.3f}; " + "; ".join(
                    f"{s} {(lambda t: f'{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]')(Ss.delta(get(s, sub), b))}" for s in SEEDS if s != "L"))
        L += ["\n### Per class, OQ − L (descriptive)\n", "| Class | items | L | OQ − L |", "|---|---:|---:|---:|"]
        for c in sorted(set(cls)):
            sub = cls == c; Sc = Set(cls[sub], img[sub], 1)
            L.append(f"| {c} | {int(sub.sum())} | {Sc.miou(get('L', sub)):.3f} | {Sc.miou(get('OQ', sub)) - Sc.miou(get('L', sub)):+.3f} |")
    # ---- F and oracle removal statistics
    ST = FT["stats"]; agg = defaultdict(lambda: np.zeros(3))
    for (arm, v, mi), t in ST.items():
        if arm == "Fpr":
            agg[v] += t
    L += ["\n### Queries removed (all modules)\n", "| Word | OQ removes | OP removes | F removes | F precision (removed on region) | F recall (on-region removed) |",
          "|---|---:|---:|---:|---:|---:|"]
    for v in sorted(agg):
        tot = sum(ST[("N", v, mi)][1] for mi in range(len(FT["modules"])) if ("N", v, mi) in ST)
        rm = {arm: 1 - sum(ST[(arm, v, mi)][0] for mi in range(len(FT["modules"])) if (arm, v, mi) in ST) / max(tot, 1) for arm in ("OQ", "OP", "F")}
        g = agg[v]
        L.append(f"| {v} | {rm['OQ']:.0%} | {rm['OP']:.0%} | {rm['F']:.0%} | {g[0] / max(g[1], 1):.0%} | {g[0] / max(g[2], 1):.0%} |")
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"result{a.tag}.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


# ---------------------------------------------------------------- Amendment 1: confirmation
def fit_all(a):
    """F for every word (80 COCO words from run 42's photos, 33 from run 44's) from the all-word pass -> <W>/fitF80{tag}.pt"""
    import torch, torch.nn.functional as F
    O = _O(); import jc_ours44 as O44
    M = O.M; X = _jobs(a)
    F42 = torch.load(O.WORK / "fit.pt", weights_only=False); mods = F42["modules"]
    MO = {**F42["fit"]["20"]["mo"], **torch.load(O44.WORK / "fit44.pt", weights_only=False)["fit"]["mo"]}
    src_of = {**{w: "42" for w in O.CLS80}, **{w: "44" for w in O44.NEW}}
    oid = lambda x, s: x["id42"] if s == "42" else x["id44"]
    rows = defaultdict(list); pos = defaultdict(list)
    for x in X:
        z = np.load(W / "pass80" / f"{x['img']}.npz")
        for s, vs in (("42", x["neg42"]), ("44", x["neg44"])):
            for v in vs:
                if src_of[v] == s:
                    for mi in range(len(mods)):
                        rows[(v, mi)].append((oid(x, s), z[f"nf.{s}.{v}.{mi:02d}"]))
        for s, v in (("42", x["pos42"]), ("44", x["pos44"])):
            if v and src_of[v] == s:
                for mi in range(len(mods)):
                    pos[(v, mi)].append(z[f"pf.{s}.{v}.{mi:02d}"])
    FIT = {}; keep = {}
    for (v, mi), L in sorted(rows.items()):
        m = mods[mi]; L.sort(key=lambda t: t[0])
        Xn = F.normalize(torch.cat([torch.from_numpy(t[1].astype(np.float32)) for t in L]), dim=1)
        mo = F.normalize(MO[(v, m)].float(), dim=0); P = pos.get((v, mi))
        tau = float((F.normalize(torch.from_numpy(np.concatenate(P).astype(np.float32)), dim=1) @ mo).median()) if P else float("inf")
        k = (Xn @ mo) < tau; Xa = Xn[k] if int(k.sum()) > 0 else Xn
        C4, _, _ = M.cluster(Xa, 4); FIT[(v, m)] = {4: C4}; keep[(v, mi)] = (int(k.sum()), int(len(k)))
    d = 0.0
    if not a.limit:
        F90 = torch.load(W / "fit90.pt", weights_only=False)["fit"]["F"]
        d = max(float((FIT[k_][4] - F90[k_][4]).abs().max()) for k_ in F90)
        print(f"check F (all words) vs fit90 F on the 59 Context words: max |diff| {d:.1e} over {len(F90)} pairs", flush=True)
    kept = sum(v[0] for v in keep.values()) / max(sum(v[1] for v in keep.values()), 1)
    print(f"fitF80: {len(FIT)} (word, module) pairs, {len({v for v, _ in rows})} words; negatives kept {kept:.1%}", flush=True)
    torch.save({"fit": FIT, "keep": keep, "modules": mods, "vs_fit90": d}, W / f"fitF80{a.tag}.pt")


def capture_real(a):
    import torch
    from PIL import Image
    import jc_ours44 as O44
    from jc_real44 import WORK as W44
    import jc_d166 as D66
    R, R37, G36, M, DEV = O44.R, O44.R37, O44.G36, O44.M, O44.DEV
    pipe, rec = R.load(); Wm = R.word_map()
    P42 = torch.load(O44.O.WORK / "fit.pt", weights_only=False)["fit"]["20"]
    P44 = torch.load(O44.WORK / "fit44.pt", weights_only=False)["fit"] if a.set == "context" else {"mo": {}, "neg": {}}
    PL = {"mo": {**P42["mo"], **P44["mo"]}, "neg": {**P42["neg"], **P44["neg"]}}
    FF = torch.load(W / f"fitF80{a.tag}.pt", weights_only=False)["fit"]
    PA = {"L": M.to_dev(PL), "F": M.to_dev({"mo": PL["mo"], "neg": {k: (FF[k] if k in FF else v) for k, v in PL["neg"].items()}})}
    seeds = ("u-", "L", "F")
    X = [x for x in json.loads((W44 / "items.json").read_text())[a.set] if x["primary"]][a.shard::a.num_shards]
    X = X[:a.limit] if a.limit else X
    out = D66.W / f"cap_real_{a.set}"; out.mkdir(parents=True, exist_ok=True); checked = False
    w_u = torch.full((len(R.CA_IDX),), 1 / len(R.CA_IDX), device=DEV)
    with torch.no_grad():
        for x in X:
            o = out / f"{x['id']}.npz"
            if o.exists():
                continue
            t0 = time.perf_counter(); key, word = O44.keyword(a.set, x["cls"], Wm)
            path = O44.COCO / x["path"] if a.set == "coco" else ROOT / x["path"]
            R.one_pass(pipe, rec, np.asarray(Image.open(path).convert("RGB")), f"A photograph of a {word}", word)
            Q = R.qbar(rec); res = {m: math.isqrt(q.shape[0]) for m, q in Q.items()}; G = {"u-": None}; miss = 0
            for arm, P in PA.items():
                base = {m: g for m, q in Q.items() if (g := R37.g_mk4(P, key, m, q)) is not None}
                G[arm] = G36.consensus(base, {m: (1.0 if res[m] < 64 else 0.0) for m in base}) if base else {}
                miss = max(miss, len(Q) - len(base))
            S = torch.stack([R.make_seed(rec, w_u, None if G[s] is None else R37.powered(G[s], Q, 1.0)).float().reshape(-1) for s in seeds])
            if not checked:
                f66 = Path("/home/shafa/sg_comp/jc_d166") / f"cap_real_{a.set}" / f"{x['id']}.npz"
                if f66.exists():
                    z = np.load(f66); i = [str(n) for n in z["names"]].index("uL|seed")
                    ref = z["maps"][i].astype(np.float32).reshape(-1); cur = D66.mmb(S[1:2])[0].cpu().numpy()
                    print(f"check {x['id']} L seed vs run 66 capture (float16): max |diff| {np.abs(cur - ref).max():.1e}", flush=True)
                checked = True
            S = D66.mmb(S); Gr = D66.graph([rec.pair_qk[m] for m in D66.UP]); _, R2 = D66.d1_r2(Gr, S); del Gr
            maps = {"seed": S, "R2": R2}
            arr = np.stack([maps[p][i].float().cpu().numpy().reshape(64, 64) for i in range(len(seeds)) for p in PROPS])
            assert np.isfinite(arr).all()
            tmp = o.with_name(o.stem + ".tmp.npz")
            np.savez(tmp, maps=arr.astype(np.float16), names=np.array([f"{s}|{p}" for s in seeds for p in PROPS]), cls=x["cls"],
                     miss=miss, area=float(x["area"]))
            os.replace(tmp, o)
            print(f"[neg90:{a.set}] {x['id']} {x['cls']} -> {key} {time.perf_counter() - t0:.1f}s", flush=True)
            rec.clear(); torch.cuda.empty_cache()


def report_conf(a):
    import jc_score44 as S44
    import jc_d166 as D66
    from jc_ladder70 import Set
    at = lambda v: v[S44.T55] if v.ndim == 2 else v
    from jc_real44 import VOC20 as _V; VOC20 = set(_V)
    specs = (("context", "PASCAL Context val", None, 0.472), ("voc", "PASCAL VOC val", None, 0.749),
             ("coco", "COCO, VOC classes", True, 0.600), ("coco", "COCO, 60 held-out classes", False, 0.505))
    cols = []
    for s, nm, sub, ref in specs:
        Z = [np.load(f) for f in sorted((D66.W / f"scores_real_{s}").glob("*.npz")) if ".tmp" not in f.name]
        if sub is not None:
            Z = [z for z in Z if (str(z["cls"]) in VOC20) == sub]
        if not Z:
            continue
        S = Set(np.array([str(z["cls"]) for z in Z]), np.array([str(z["img"]) for z in Z]), a.boot)
        cols.append((nm, S, (lambda k, Z=Z: np.stack([at(z[f"{k}|R2|g"]) for z in Z])), len(Z), ref))
    L = ["# Run 90, confirmation of F (`PLAN.md`, Amendment 1)\n",
         "Class-macro mIoU at 0.55 after R2 + edge-aware filter; paired photo bootstrap (" + str(a.boot) + "). "
         + "; ".join(f"{c[0]}: {c[3]} items" for c in cols) + ".\n",
         "## 1. mIoU\n", "| Arm | " + " | ".join(c[0] for c in cols) + " |", "|---|" + "---:|" * len(cols)]
    for s, lab in (("u-", "no gate"), ("L", "method (L)"), ("F", "F")):
        L.append(f"| {lab} | " + " | ".join(f"{S.miou(get(s)):.3f}" for _, S, get, _, _ in cols) + " |")
    L += ["\n## 2. Endpoints: Δ(F − L) [95%]\n", "| Column | Δ | Endpoint | Holds |", "|---|---|---|---|"]
    res = {}
    for nm, S, get, _, _ in cols:
        d = S.delta(get("F"), get("L")); prim = "Context" in nm; ok = d[1] > 0 if prim else d[1] > -0.010; res[nm] = ok
        L.append(f"| {nm} | {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}] | {'primary: lower > 0' if prim else 'secondary: lower > −0.010'} | {'yes' if ok else 'no'} |")
    allok = len(res) == 4 and all(res.values())
    L += [f"\n**{'CONFIRMED' if allok else 'FAILED'}** (all four endpoints must hold).",
          "\n## 3. Check: L vs run 66 / Table 3\n", "| Column | L | run 66 | diff |", "|---|---:|---:|---:|"]
    L += [f"| {nm} | {S.miou(get('L')):.3f} | {ref:.3f} | {S.miou(get('L')) - ref:+.4f} |" for nm, S, get, _, ref in cols]
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"result_conf{a.tag}.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


# ---------------------------------------------------------------- Amendment 2: generated benchmarks (run 43's H profiles)
def _E():
    import jc_eval43 as E
    return E


def gen_pass(a):
    """Regenerate each VOC-Sim / COCO-Cap image as run 43's dump; store the own word's top-5% queries -> <W>/genpass/<set>/"""
    import torch
    E = _E(); G36, T, J, AB = E.G36, E.T, E.J, E.AB
    rt = J.make_runtime(G36.MODEL); K = T.class_keys(rt, E.CLASSES); Sp = E.load_split("")
    out = W / "genpass" / a.set; out.mkdir(parents=True, exist_ok=True); nchk = 0
    rows = [r for r in E.nr.rows(a.set) if r["image_id"] in Sp][a.shard::a.num_shards]
    rows = rows[:a.limit] if a.limit else rows
    with torch.no_grad():
        for row in rows:
            iid = row["image_id"]; o = out / f"{iid}.npz"
            if o.exists():
                continue
            t0 = time.perf_counter(); rec, sample = J.generate(rt, row, a.set); lab = AB.label(row); assert lab == Sp[iid]["cls"]
            Q = T.qbar(rec); mods = list(Q); _, Tm = T.ca_seeds(rec, K, tbar=True); d = {"modules": np.array(mods), "label": lab}
            z = np.load(E.WORK / "dump" / a.set / f"{iid}.npz") if nchk < 3 else None; dmax = 0.0
            for i, m in enumerate(mods):
                q = Q[m].float(); ko = max(1, round(T.TOP_OBJ * q.shape[0]))
                f = q[Tm[(lab, m)].float().topk(ko).indices]; d[f"p_{i:02d}"] = f.half().cpu().numpy()
                if z is not None:
                    dmax = max(dmax, float(np.abs(f.sum(0).cpu().numpy() - z[f"o_{i:02d}"]).max() / (np.abs(z[f"o_{i:02d}"]).max() + 1e-12)))
            if z is not None:
                print(f"check {a.set}/{iid} positive sum vs run 43 dump: max rel |diff| {dmax:.1e}", flush=True); nchk += 1
            tmp = o.with_name(o.stem + ".tmp.npz"); np.savez(tmp, **d); os.replace(tmp, o)
            print(f"[neg90:genpass:{a.set}] {iid} {lab} {time.perf_counter() - t0:.1f}s", flush=True)
            J.cleanup(rt, rec, sample)


_GG = {}


def _gen_fit_one(job):
    import torch, torch.nn.functional as F
    key, pos, neg, ci, mo = job
    torch.set_num_threads(1)
    M = _E().M; NR, PF = _GG["NR"], _GG["PF"]
    X = F.normalize(torch.from_numpy(np.concatenate([NR[j][ci] for j in neg]).astype(np.float32)), dim=1)
    CN, _, _ = M.cluster(X, 4)
    mo = F.normalize(mo.float(), dim=0)
    P = [PF[j] for j in pos if PF[j] is not None]
    tau = float((F.normalize(torch.from_numpy(np.concatenate(P).astype(np.float32)), dim=1) @ mo).median()) if P else float("inf")
    k = (X @ mo) < tau; Xa = X[k] if int(k.sum()) > 0 else X
    CF, _, _ = M.cluster(Xa, 4)
    return key, CN, CF, int(k.sum()), int(len(k))


def gen_fit(a):
    """F on run 43's H profiles: same negatives, same object profile, tau from the pool's own-class top-5% queries -> <W>/fitFgen.pt"""
    import torch
    from multiprocessing import get_context
    E = _E(); Sp = E.load_split("")
    FIT = torch.load(E.WORK / "fit.pt", weights_only=False)
    fs = sorted(f for ds in E.SETS for f in (E.WORK / "dump" / ds).glob("*.npz") if not f.stem.endswith(".tmp"))
    ids = [f.stem for f in fs]; meta = [Sp[i] for i in ids]; mods = FIT["mods"]
    RF = E.refs(Sp, ids, "")["H"]
    have = [W / "genpass" / meta[k]["ds"] / f"{i}.npz" for k, i in enumerate(ids)]
    if not a.limit and not all(p.exists() for p in have):
        raise SystemExit(f"{sum(not p.exists() for p in have)} images without genpass")
    OUTF = {k: {} for k in RF}; dN = 0.0; keep = {}
    for mi, m in enumerate(mods):
        t0 = time.perf_counter(); NR, PF = [], []
        for f, p in zip(fs, have):
            NR.append(np.load(f)[f"n_{mi:02d}"]); PF.append(np.load(p)[f"p_{mi:02d}"] if p.exists() else None)
        _GG.update(NR=NR, PF=PF); jobs = []
        for (ds, hh), pool in RF.items():
            for ci, c in enumerate(E.CLASSES):
                mo = FIT["H"][(ds, hh)]["mo"].get((c, m))
                pos = [k for k in pool if meta[k]["cls"] == c]; neg = [k for k in pool if meta[k]["cls"] != c and not meta[k]["mention"][ci]]
                if mo is not None and neg and (c, m) in FIT["H"][(ds, hh)]["C4"]:
                    jobs.append((((ds, hh), c), pos, neg, ci, mo))
        jobs = jobs[: a.limit] if a.limit else jobs
        with get_context("fork").Pool(a.workers) as pool:
            for ((ds, hh), c), CN, CF, nk, nt in pool.imap_unordered(_gen_fit_one, jobs, chunksize=2):
                OUTF[(ds, hh)][(c, m)] = CF; keep[((ds, hh), c, mi)] = (nk, nt)
                dN = max(dN, float((CN - FIT["H"][(ds, hh)]["C4"][(c, m)].float()).abs().max()))
        print(f"gen-fit module {mi}: {len(jobs)} profiles, {time.perf_counter() - t0:.0f}s", flush=True)
    kept = sum(v[0] for v in keep.values()) / max(sum(v[1] for v in keep.values()), 1)
    print(f"check N (refit, no filter) vs run 43 H centroids: max |diff| {dN:.1e}; F keeps {kept:.1%} of negatives", flush=True)
    torch.save({"H": OUTF, "keep": keep, "n_vs_H": dN}, W / f"fitFgen{a.tag}.pt")


def capture_gen(a):
    """u- / L (run 43's H) / F, regenerated as run 66's capture-gen; maps seed and R2 -> <D166_WORK>/cap_gen_<set>/"""
    import torch
    import jc_d166 as D66
    E = _E(); G38, G36, T, J, AB, M = E.G38, E.G36, E.T, E.J, E.AB, E.M
    rt = J.make_runtime(G36.MODEL); md = rt["modules"]; assert md[64] == D66.UP[2]
    rt["recorder_class"].extra_sa = (md[16], md[32], D66.UP[0], D66.UP[1])
    FIT = torch.load(E.WORK / "fit.pt", weights_only=False); Sp = E.load_split("")
    FF = torch.load(W / f"fitFgen{a.tag}.pt", weights_only=False)["H"]
    out = D66.W / f"cap_gen_{a.set}"; out.mkdir(parents=True, exist_ok=True); checked = False
    rows = [r for r in E.nr.rows(a.set) if r["image_id"] in Sp][a.shard::a.num_shards]
    rows = rows[:a.limit] if a.limit else rows
    seeds = ("u-", "L", "F")
    with torch.no_grad():
        for row in rows:
            iid = row["image_id"]; o = out / f"{iid}.npz"
            if o.exists():
                continue
            t0 = time.perf_counter(); x = Sp[iid]; rec, sample = J.generate(rt, row, a.set); lab = AB.label(row)
            pairs = list(rec.multiscale_qk[D66.UP[0]]) + list(rec.multiscale_qk[D66.UP[1]]) + list(rec.sa_qk); assert len(pairs) == 33
            Q = {m: q.to(E.DEV) for m, q in T.qbar(rec).items()}; Tw, Tu = G38.tsums(rec)
            mres = {m: math.isqrt(q.shape[0]) for m, q in Q.items()}; Gs = {}
            for arm in ("L", "F"):
                base = {}
                for m, q in Q.items():
                    mo, C = E.profile_for(FIT, "H", iid, x, lab, m)
                    if arm == "F" and C is not None:
                        C = FF[(x["ds"], x["half"])].get((lab, m), C)
                    if mo is not None and C is not None:
                        base[m] = M.g_multi(q, mo.to(E.DEV), C.to(E.DEV))
                Gs[arm] = G36.consensus(base, {m: (1.0 if mres[m] < 64 else 0.0) for m in base})
            S = torch.stack([G38.make_seed(Tu)] + [G38.make_seed(Tu, G38.powered(Gs[s], Q, E.GAMMA)) for s in ("L", "F")]).float()
            S = D66.mmb(S.reshape(3, -1))
            if not checked:
                f66 = Path("/home/shafa/sg_comp/jc_d166") / f"cap_gen_{a.set}" / f"{iid}.npz"
                if f66.exists():
                    z = np.load(f66); i = [str(n) for n in z["names"]].index("uL|seed")
                    ref = z["maps"][i].astype(np.float32).reshape(-1)
                    print(f"check {a.set}/{iid} L seed vs run 66 capture (float16): max |diff| {np.abs(S[1].cpu().numpy() - ref).max():.1e}", flush=True)
                checked = True
            G = D66.graph(pairs); _, R2 = D66.d1_r2(G, S); del G
            maps = {"seed": S, "R2": R2}
            arr = np.stack([maps[p][i].float().cpu().numpy().reshape(64, 64) for i in range(3) for p in PROPS])
            assert np.isfinite(arr).all()
            tmp = o.with_name(o.stem + ".tmp.npz")
            np.savez(tmp, maps=arr.astype(np.float16), names=np.array([f"{s}|{p}" for s in seeds for p in PROPS]), cls=lab,
                     truth=np.asarray(sample.target_mask, bool), image=np.asarray(sample.generated_image, np.uint8), half=x["half"], wi=x["wi"])
            os.replace(tmp, o)
            print(f"[neg90:gen-{a.set}] {iid} {lab} {time.perf_counter() - t0:.1f}s", flush=True)
            J.cleanup(rt, rec, sample); del pairs; torch.cuda.empty_cache()


def report_gen(a):
    import jc_score44 as S44
    import jc_d166 as D66
    from jc_ladder70 import Set
    at = lambda v: v[S44.T55] if v.ndim == 2 else v
    specs = (("voc", "VOC-Sim", 0.813), ("coco", "COCO-Cap", 0.744))
    cols = []
    for s, nm, ref in specs:
        Z = [np.load(f) for f in sorted((D66.W / f"scores_gen_{s}").glob("*.npz")) if ".tmp" not in f.name]
        if not Z:
            continue
        S = Set(np.array([str(z["cls"]) for z in Z]), np.array([str(z["img"]) for z in Z]), a.boot)
        cols.append((nm, S, (lambda k, Z=Z: np.stack([at(z[f"{k}|R2|g"]) for z in Z])), len(Z), ref, Z))
    L = ["# Run 90, F on the generated benchmarks (`PLAN.md`, Amendment 2)\n",
         "Class-macro mIoU at 0.55 after R2 + edge-aware filter; paired image bootstrap (" + str(a.boot) + "). "
         + "; ".join(f"{c[0]}: {c[3]} images" for c in cols) + ".\n",
         "## 1. mIoU\n", "| Arm | " + " | ".join(c[0] for c in cols) + " |", "|---|" + "---:|" * len(cols)]
    for s, lab in (("u-", "no gate"), ("L", "method (L)"), ("F", "F")):
        L.append(f"| {lab} | " + " | ".join(f"{S.miou(get(s)):.3f}" for _, S, get, _, _, _ in cols) + " |")
    L += ["\n## 2. Endpoints: Δ(F − L) [95%]\n", "| Set | Δ | Endpoint | Holds |", "|---|---|---|---|"]
    res = {}
    for nm, S, get, _, _, _ in cols:
        d = S.delta(get("F"), get("L")); ok = d[1] > -0.010; res[nm] = ok
        L.append(f"| {nm} | {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}] | non-inferiority: lower > −0.010 | {'yes' if ok else 'no'} |")
    allok = len(res) == 2 and all(res.values())
    L += [f"\n**{'PASSED' if allok else 'FAILED'}** (both must hold).", "\n## 3. Descriptive: COCO-Cap by word in prompt\n"]
    for nm, S, get, n, _, Z in cols:
        if nm != "COCO-Cap":
            continue
        for wi in (True, False):
            sel = np.array([bool(z["wi"]) == wi for z in Z])
            Ss = Set(np.array([str(z["cls"]) for z in Z])[sel], np.array([str(z["img"]) for z in Z])[sel], a.boot)
            d = Ss.delta(get("F")[sel], get("L")[sel])
            L.append(f"- word {'in' if wi else 'not in'} prompt ({int(sel.sum())}): {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]")
    L += ["\n## 4. Check: L vs run 66 (R2 + filter)\n", "| Set | L | run 66 | diff |", "|---|---:|---:|---:|"]
    L += [f"| {nm} | {S.miou(get('L')):.3f} | {ref:.3f} | {S.miou(get('L')) - ref:+.4f} |" for nm, S, get, _, ref, _ in cols]
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"result_gen{a.tag}.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("jobs", "pass", "measure", "fit", "items", "capture", "score", "report"):
        p = sub.add_parser(c); p.add_argument("--shard", type=int, default=0); p.add_argument("--num-shards", type=int, default=1)
        p.add_argument("--limit", type=int, default=0); p.add_argument("--workers", type=int, default=8); p.add_argument("--tag", default="")
        p.add_argument("--fit-tag", default=""); p.add_argument("--boot", type=int, default=2000); p.add_argument("--check", action="store_true")
        p.add_argument("--all", action="store_true")
    for c in ("fit-all", "capture-real", "report-conf", "gen-pass", "gen-fit", "capture-gen", "report-gen"):
        p = sub.add_parser(c); p.add_argument("--shard", type=int, default=0); p.add_argument("--num-shards", type=int, default=1)
        p.add_argument("--limit", type=int, default=0); p.add_argument("--tag", default=""); p.add_argument("--boot", type=int, default=2000)
        p.add_argument("--set", choices=["voc", "context", "coco"]); p.add_argument("--all", action="store_true")
        p.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    {"jobs": jobs, "pass": pass_, "measure": measure, "fit": fit, "items": items, "capture": capture, "score": score, "report": report,
     "fit-all": fit_all, "capture-real": capture_real, "report-conf": report_conf,
     "gen-pass": gen_pass, "gen-fit": gen_fit, "capture-gen": capture_gen, "report-gen": report_gen}[a.cmd](a)
