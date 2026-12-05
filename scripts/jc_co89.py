#!/usr/bin/env python3
"""Run 89 (runs/89_cooc_negatives/PLAN.md; env trdp): co-occurrence negatives for the gate.

cooc (CPU)        co-occurring words per class from the captions of its 20 profile photos   -> <W>/cooc.json
dump (GPU)        run 42's profile pass on each class's 20 profile photos; per photo, the top-5% query sum of each
                  co-occurring word mentioned in its captions                                    -> <W>/dump/<id>.npz
fit (CPU)         extra centroids per arm (P1 P3 A1 A3), class and module                        -> <W>/fit89.pt
dev-items (CPU)   600 COCO train2017 photos outside every fit set; VOC-class items, area >= 1%   -> <W>/dev_items.json
capture-dev (GPU) u- L P1 P3 A1 A3, each -> R2; run 66's generated format (truth and image stored) -> <W>/dev/cap_gen_coco/
report-dev        stage 1 selection                                                               -> runs/89_cooc_negatives/result_dev{tag}.md
capture-real      stage 2 (only if stage 1 passes): u- L X on run 66's VOC val / COCO val2017    -> <W>/conf/cap_real_<set>/
report            stage 2                                                                          -> runs/89_cooc_negatives/result{tag}.md
Scoring: D166_WORK=<W>/dev (dom gen, set coco) or <W>/conf (dom real), D166_GUIDED=R2 D166_CRF= python scripts/jc_d166.py score
"""
from __future__ import annotations

import argparse, json, math, os, random, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
W = Path(os.environ.get("CO89_WORK", "/home/shafa/sg_comp/jc_co89"))
OUT = ROOT / "runs/89_cooc_negatives"
ARMS = ("P1", "P3", "A1", "A3")
DEV_SEEDS = ("u-", "L") + ARMS
PROPS = ("seed", "R2")
MIN_PHOTOS, N_REF, N_DEV = 3, 20, 1500
VOC20 = {"aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow", "dining table", "dog", "horse",
         "motorbike", "person", "potted plant", "sheep", "sofa", "train", "tv"}


def _O():
    import jc_ov42 as O
    return O


def _captions():
    O = _O(); caps = defaultdict(list)
    for x in json.loads((O.COCO / "annotations/captions_train2017.json").read_text())["annotations"]:
        caps[x["image_id"]].append(x["caption"])
    return caps


def _prof():
    O = _O(); P = json.loads((O.WORK / "items_prof.json").read_text())["items"]
    return [p for p in P if p["rank"] < N_REF]


# ---------------------------------------------------------------- cooc
def cooc(a):
    O = _O(); caps = _captions(); P = _prof(); by = defaultdict(list)
    for p in P:
        by[p["cls"]].append(p)
    out = {}
    for c in O.CLS80:
        assert len(by[c]) == N_REF, (c, len(by[c]))
        cnt = {v: sum(any(O.mentions(s, v) for s in caps[p["img"]]) for p in by[c]) for v in O.CLS80
               if v != c and not O.mentions(c, v) and not O.mentions(v, c)}   # e.g. "dog" inside "hot dog"
        top = sorted((v for v in cnt if cnt[v] >= MIN_PHOTOS), key=lambda v: (-cnt[v], v))[:3]
        out[c] = {"top": top, "count": {v: cnt[v] for v in top}}
        print(f"cooc {c!r}: " + ", ".join(f"{v} ({cnt[v]})" for v in top), flush=True)
    W.mkdir(parents=True, exist_ok=True); (W / "cooc.json").write_text(json.dumps(out, indent=1))
    print(f"classes with >= 1 / 3 co-occurring words: {sum(len(v['top']) >= 1 for v in out.values())} / "
          f"{sum(len(v['top']) >= 3 for v in out.values())} of 80", flush=True)


# ---------------------------------------------------------------- dump
def dump(a):
    import torch
    from PIL import Image
    O = _O(); R, T = O.R, O.T
    CO = json.loads((W / "cooc.json").read_text()); caps = _captions()
    pipe, rec = R.load(); Wm = R.word_map(); K = T.class_keys({"pipe": pipe, "ca_modules": rec.ca_order}, O.CLS80)
    out = W / f"dump{a.tag}"; out.mkdir(parents=True, exist_ok=True)
    P = _prof()
    if a.classes:
        P = [p for p in P if p["cls"] in a.classes.split(",")]
    P = P[a.shard::a.num_shards]
    with torch.no_grad():
        for p in P:
            o = out / f"{p['id']}.npz"
            if o.exists():
                continue
            t0 = time.perf_counter(); c = p["cls"]
            vs = [v for v in CO[c]["top"] if any(O.mentions(s, v) for s in caps[p["img"]])]
            R.one_pass(pipe, rec, np.asarray(Image.open(O.COCO / p["path"]).convert("RGB")), f"A photograph of a {O.pword(c, Wm)}", O.pword(c, Wm))
            Q = R.qbar(rec); d = {"cls": c, "rank": p["rank"], "modules": np.array(rec.ca_order), "words": np.array(vs, dtype=str)}
            for mi, m in enumerate(rec.ca_order):
                N = Q[m].shape[0]; ko = max(1, round(T.TOP_OBJ * N)); d[f"k_{mi:02d}"] = ko
                if mi == 0 and a.check:     # the class's own top-5% sum must equal run 42's dump (same pass, same code)
                    own = Q[m][O.word_attn(rec, K, c, m).topk(ko).indices].sum(0).cpu().numpy()
                    z42 = np.load(O.WORK / "dump" / f"{p['id']}.npz")
                    print(f"check {p['id']} own profile vs run 42 dump: max |diff| {np.abs(own - z42['o_00']).max():.1e}", flush=True)
                for v in vs:
                    d[f"a_{mi:02d}_{O.CLS80.index(v):02d}"] = Q[m][O.word_attn(rec, K, v, m).topk(ko).indices].sum(0).cpu().numpy().astype(np.float32)
            tmp = o.with_name(o.stem + ".tmp.npz"); np.savez(tmp, **d); os.replace(tmp, o)
            print(f"[co89:dump] {p['id']} {c} words {vs} {time.perf_counter() - t0:.1f}s", flush=True)
            rec.clear()


# ---------------------------------------------------------------- fit
def fit(a):
    import torch
    O = _O(); CO = json.loads((W / "cooc.json").read_text())
    F42 = torch.load(O.WORK / "fit.pt", weights_only=False); mods = F42["modules"]; MO = F42["fit"]["20"]["mo"]
    acc = defaultdict(lambda: [0, 0, 0])          # (c, v, mi) -> [sum, count, photos]
    fs = [f for f in sorted((W / f"dump{a.tag}").glob("p*.npz")) if ".tmp" not in f.name]
    for f in fs:
        z = np.load(f); c = str(z["cls"]); assert [str(x) for x in z["modules"]] == mods
        for k in z.files:
            if k.startswith("a_"):
                _, mi, vi = k.split("_"); mi = int(mi); key = (c, O.CLS80[int(vi)], mi); s = acc[key]
                s[0] = s[0] + z[k]; s[1] += int(z[f"k_{mi:02d}"]); s[2] += 1
    ex = {arm: {} for arm in ARMS}; nph = {}
    for c in O.CLS80:
        top = CO[c]["top"]
        for arm in ARMS:
            Mv = int(arm[1:]); vs = top[:Mv]
            for mi, m in enumerate(mods):
                rows = []
                for v in vs:
                    if arm[0] == "P":
                        rows.append(MO[(v, m)].float())
                    elif (c, v, mi) in acc:
                        s = acc[(c, v, mi)]; rows.append(torch.from_numpy(s[0] / s[1]).float())
                if rows:
                    ex[arm][(c, m)] = torch.stack(rows)
        for v in top:
            nph[(c, v)] = acc[(c, v, 0)][2] if (c, v, 0) in acc else 0
    torch.save({"extra": ex, "modules": mods, "photos": nph, "cooc": CO}, W / f"fit89{a.tag}.pt")
    print(f"fit: {len(fs)} dumps; extras per arm: " + ", ".join(f"{arm} {len(ex[arm])}" for arm in ARMS), flush=True)
    for c in O.CLS80[: (3 if a.tag else 80)]:
        print(f"  {c}: " + ", ".join(f"{v} ({nph.get((c, v), 0)} photos)" for v in CO[c]["top"]), flush=True)


# ---------------------------------------------------------------- dev items
def dev_items(a):
    O = _O(); C40 = O.C40
    fit40 = {int(r["img"]) for r in json.loads((C40.WORK / "items_train.json").read_text())}
    prof = {int(p["img"]) for p in json.loads((O.WORK / "items_prof.json").read_text())["items"]}
    d = json.loads((O.COCO / "annotations/instances_train2017.json").read_text())
    cat = {c["id"]: C40.C2V.get(c["name"], c["name"]) for c in d["categories"]}; imgs = {i["id"]: i for i in d["images"]}
    by = defaultdict(list)
    for an in d["annotations"]:
        by[an["image_id"]].append((cat[an["category_id"]], an))
    ids = sorted(i for i in by if i not in fit40 and i not in prof)
    random.Random(1).shuffle(ids); ids = sorted(ids[:N_DEV]); md = W / "dev_masks"; md.mkdir(parents=True, exist_ok=True); X = []
    for i in ids:
        im = imgs[i]; h, w = im["height"], im["width"]
        for c in sorted({nm for nm, an in by[i] if not an["iscrowd"] and nm in VOC20}):
            t = np.zeros((h, w), bool)
            for nm, an in by[i]:
                if nm == c and not an["iscrowd"]:
                    t |= C40.rasterize(an["segmentation"], h, w)
            if t.mean() < 0.01:
                continue
            iid = f"cdv{i:012d}_{O.CLS80.index(c) + 1:02d}"; np.savez_compressed(md / f"{iid}.npz", truth=t)
            X.append({"id": iid, "img": int(i), "path": f"train2017/{im['file_name']}", "cls": c, "area": float(t.mean())})
    (W / "dev_items.json").write_text(json.dumps(X))
    print(f"dev items {len(X)} from {len({x['img'] for x in X})} photos; classes {len({x['cls'] for x in X})}", flush=True)


# ---------------------------------------------------------------- captures
def _setup():
    import torch
    import jc_ours44 as O44
    os.environ.setdefault("D166_WORK", str(W / "dev"))
    import jc_d166 as D66
    R, R37, G36, M, DEV = O44.R, O44.R37, O44.G36, O44.M, O44.DEV
    pipe, rec = R.load(); Wm = R.word_map()
    P42 = torch.load(O44.O.WORK / "fit.pt", weights_only=False)["fit"]["20"]
    P = M.to_dev({"mo": dict(P42["mo"]), "neg": dict(P42["neg"])})
    EX = torch.load(W / "fit89.pt", weights_only=False)["extra"]
    EX = {arm: {k: v.to(DEV) for k, v in d.items()} for arm, d in EX.items()}
    w_u = torch.full((len(R.CA_IDX),), 1 / len(R.CA_IDX), device=DEV)
    return dict(O44=O44, D66=D66, R=R, R37=R37, G36=G36, M=M, DEV=DEV, pipe=pipe, rec=rec, Wm=Wm, P=P, EX=EX, w_u=w_u)


def _maps(E, key, seeds, check_id=None):
    """Gated seeds for one recorded pass: u- (none), L (method), arms (extra centroids appended) -> {seed, R2}."""
    import torch
    R, R37, G36, M, D66, rec, P = E["R"], E["R37"], E["G36"], E["M"], E["D66"], E["rec"], E["P"]
    Q = R.qbar(rec); res = {m: math.isqrt(q.shape[0]) for m, q in Q.items()}
    lr = lambda gd: G36.consensus(gd, {m: (1.0 if res[m] < 64 else 0.0) for m in gd}) if gd else {}
    base = {m: g for m, q in Q.items() if (g := R37.g_mk4(P, key, m, q)) is not None}
    G = {"u-": None, "L": lr(base)}
    for arm in seeds:
        if arm in ("u-", "L"):
            continue
        gd = {}
        for m, q in Q.items():
            mo, neg = P["mo"].get((key, m)), P["neg"].get((key, m))
            if mo is None or neg is None:
                continue
            ex = E["EX"][arm].get((key, m)); C = neg[4] if ex is None else torch.cat([neg[4], ex.to(neg[4].dtype)])
            gd[m] = M.g_multi(q, mo, C)
        G[arm] = lr(gd)
    if check_id is not None:                     # the L arm through the explicit path (no extras) must equal g_mk4's
        gd = {m: M.g_multi(q, P["mo"][(key, m)], P["neg"][(key, m)][4]) for m, q in Q.items()
              if P["mo"].get((key, m)) is not None and P["neg"].get((key, m)) is not None}
        a_, b_ = R.make_seed(rec, E["w_u"], R37.powered(lr(gd), Q, 1.0)), R.make_seed(rec, E["w_u"], R37.powered(G["L"], Q, 1.0))
        print(f"check {check_id} L via explicit path vs g_mk4: max |diff| {float((a_ - b_).abs().max()):.1e}", flush=True)
    S = torch.stack([R.make_seed(rec, E["w_u"], None if G[s] is None else R37.powered(G[s], Q, 1.0)).float().reshape(-1) for s in seeds])
    S = D66.mmb(S); Gr = D66.graph([rec.pair_qk[m] for m in D66.UP]); _, R2 = D66.d1_r2(Gr, S); del Gr
    return {"seed": S, "R2": R2}, len(Q) - len(base)


def capture_dev(a):
    import torch
    from PIL import Image
    E = _setup(); R, O44, rec = E["R"], E["O44"], E["rec"]
    X = json.loads((W / "dev_items.json").read_text())[a.shard::a.num_shards]; X = X[:a.limit] if a.limit else X
    out = W / "dev" / "cap_gen_coco"; out.mkdir(parents=True, exist_ok=True); checked = False
    with torch.no_grad():
        for x in X:
            o = out / f"{x['id']}.npz"
            if o.exists():
                continue
            t0 = time.perf_counter(); key, word = O44.keyword("coco", x["cls"], E["Wm"])
            img = np.asarray(Image.open(O44.COCO / x["path"]).convert("RGB"), np.uint8)
            R.one_pass(E["pipe"], rec, img, f"A photograph of a {word}", word)
            maps, miss = _maps(E, key, DEV_SEEDS, None if checked else x["id"]); checked = True
            arr = np.stack([maps[p][i].float().cpu().numpy().reshape(64, 64) for i in range(len(DEV_SEEDS)) for p in PROPS])
            assert np.isfinite(arr).all()
            truth = np.load(W / "dev_masks" / f"{x['id']}.npz")["truth"]
            tmp = o.with_name(o.stem + ".tmp.npz")
            np.savez(tmp, maps=arr.astype(np.float16), names=np.array([f"{s}|{p}" for s in DEV_SEEDS for p in PROPS]), cls=x["cls"],
                     truth=truth, image=img, half="dev", wi=True, miss=miss)
            os.replace(tmp, o)
            print(f"[co89:dev] {x['id']} {x['cls']} {time.perf_counter() - t0:.1f}s", flush=True)
            rec.clear(); torch.cuda.empty_cache()


def capture_real(a):
    import torch
    from PIL import Image
    from jc_real44 import WORK as W44
    os.environ["D166_WORK"] = str(W / "conf")
    E = _setup(); R, O44, rec = E["R"], E["O44"], E["rec"]; seeds = ("u-", "L", a.arm)
    X = [x for x in json.loads((W44 / "items.json").read_text())[a.set] if x["primary"]][a.shard::a.num_shards]
    X = X[:a.limit] if a.limit else X
    out = W / "conf" / f"cap_real_{a.set}"; out.mkdir(parents=True, exist_ok=True); checked = False
    with torch.no_grad():
        for x in X:
            o = out / f"{x['id']}.npz"
            if o.exists():
                continue
            t0 = time.perf_counter(); key, word = O44.keyword(a.set, x["cls"], E["Wm"])
            path = O44.COCO / x["path"] if a.set == "coco" else ROOT / x["path"]
            R.one_pass(E["pipe"], rec, np.asarray(Image.open(path).convert("RGB")), f"A photograph of a {word}", word)
            maps, miss = _maps(E, key, seeds, None if checked else x["id"]); checked = True
            arr = np.stack([maps[p][i].float().cpu().numpy().reshape(64, 64) for i in range(len(seeds)) for p in PROPS])
            assert np.isfinite(arr).all()
            tmp = o.with_name(o.stem + ".tmp.npz")
            np.savez(tmp, maps=arr.astype(np.float16), names=np.array([f"{s}|{p}" for s in seeds for p in PROPS]), cls=x["cls"],
                     miss=miss, area=float(x["area"]))
            os.replace(tmp, o)
            print(f"[co89:{a.set}] {x['id']} {x['cls']} {time.perf_counter() - t0:.1f}s", flush=True)
            rec.clear(); torch.cuda.empty_cache()


# ---------------------------------------------------------------- reports
def _cols(root, dom, specs, boot):
    import jc_score44 as S44
    from jc_ladder70 import Set
    at = lambda v: v[S44.T55] if v.ndim == 2 else v; cols = []
    for s, nm, sub in specs:
        Z = [np.load(f) for f in sorted((root / f"scores_{dom}_{s}").glob("*.npz")) if ".tmp" not in f.name]
        if sub is not None:
            Z = [z for z in Z if (str(z["cls"]) in VOC20) == sub]
        if not Z:
            continue
        img = [str(z["img"]).split("_")[0] for z in Z]
        S = Set(np.array([str(z["cls"]) for z in Z]), np.array(img), boot)
        cols.append((nm, S, (lambda k, Z=Z: np.stack([at(z[k]) for z in Z])), len(Z)))
    return cols


def report_dev(a):
    import torch
    cols = _cols(W / "dev", "gen", (("coco", "COCO train (dev), VOC classes", None),), a.boot)
    nm, S, get, n = cols[0]; base = get("L|R2|g")
    L = ["# Run 89, stage 1: development (`PLAN.md`)\n",
         f"COCO train2017 development photos, 20 VOC classes, {n} items; class-macro mIoU at 0.55 after R2 + edge-aware filter; "
         f"paired photo bootstrap ({a.boot}).\n", "## 1. mIoU and Δ vs the method (L)\n", "| Arm | mIoU | Δ vs L [95%] |", "|---|---:|---|"]
    best = None
    for s in DEV_SEEDS:
        m = S.miou(get(f"{s}|R2|g"))
        if s == "L":
            L.append(f"| L (method) | {m:.3f} | — |"); continue
        d = S.delta(get(f"{s}|R2|g"), base); L.append(f"| {s} | {m:.3f} | {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}] |")
        if s in ARMS and (best is None or d[0] > best[1][0]):
            best = (s, d)
    ok = best[1][0] >= 0.010 and best[1][1] > 0
    L += ["\n## 2. Selection (pre-registered)\n", f"- Selected candidate: **{best[0]}**, Δ {best[1][0]:+.3f} [{best[1][1]:+.3f}, {best[1][2]:+.3f}].",
          f"- Rule: Δ ≥ +0.010 and lower bound > 0 → **{'PASS: stage 2 runs with ' + best[0] if ok else 'FAIL: run 89 stops at development'}**."]
    L += ["\n## 3. Same, R2 raw (descriptive)\n", "| Arm | mIoU | Δ vs L [95%] |", "|---|---:|---|"]
    for s in DEV_SEEDS:
        if s == "L":
            continue
        d = S.delta(get(f"{s}|R2|raw"), get("L|R2|raw")); L.append(f"| {s} | {S.miou(get(f'{s}|R2|raw')):.3f} | {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}] |")
    FT = torch.load(W / f"fit89{a.fit_tag}.pt", weights_only=False); CO = FT["cooc"]
    L += ["\n## 4. Co-occurring words (count of the 20 reference photos; photos behind the in-context centroid)\n",
          "| Class | Words |", "|---|---|"]
    for c in sorted(CO):
        L.append(f"| {c} | " + (", ".join(f"{v} ({CO[c]['count'][v]}; {FT['photos'].get((c, v), 0)})" for v in CO[c]["top"]) or "—") + " |")
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"result_dev{a.tag}.md").write_text("\n".join(L) + "\n"); print("\n".join(L))
    (W / f"selected{a.tag}.json").write_text(json.dumps({"arm": best[0], "delta": list(map(float, best[1])), "pass": bool(ok)}))


def report(a):
    cols = _cols(W / "conf", "real", (("voc", "PASCAL VOC val", None), ("coco", "COCO, VOC classes", True),
                                      ("coco", "COCO, 60 held-out classes", False)), a.boot)
    X = json.loads((W / "selected.json").read_text())["arm"]
    L = ["# Run 89, stage 2: confirmation (`PLAN.md`)\n",
         f"Selected arm **{X}** (stage 1). Class-macro mIoU at 0.55 after R2 + edge-aware filter; paired photo bootstrap ({a.boot}). "
         + "; ".join(f"{c[0]}: {c[3]} items" for c in cols) + ".\n",
         "## 1. mIoU\n", "| Arm | " + " | ".join(c[0] for c in cols) + " |", "|---|" + "---:|" * len(cols)]
    for s, lab in (("u-", "no gate"), ("L", "method (L)"), (X, X)):
        L.append(f"| {lab} | " + " | ".join(f"{S.miou(get(f'{s}|R2|g')):.3f}" for _, S, get, _ in cols) + " |")
    L += ["\n## 2. Endpoints: Δ(X − L) [95%]\n", "| Column | Δ | Endpoint | Holds |", "|---|---|---|---|"]
    res = {}
    for nm, S, get, _ in cols:
        d = S.delta(get(f"{X}|R2|g"), get("L|R2|g")); prim = "held-out" in nm
        ok = d[1] > 0 if prim else d[1] > -0.010; res[nm] = ok
        L.append(f"| {nm} | {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}] | {'primary: lower > 0' if prim else 'secondary: lower > −0.010'} | {'yes' if ok else 'no'} |")
    allok = len(res) == 3 and all(res.values())
    L += [f"\n**{'CONFIRMED' if allok else 'FAILED'}** (all three endpoints must hold).",
          "\n## 3. Check: L vs run 66 / Table 3 (0.749 / 0.600 / 0.505)\n",
          "| Column | L |", "|---|---:|"] + [f"| {nm} | {S.miou(get('L|R2|g')):.3f} |" for nm, S, get, _ in cols]
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"result{a.tag}.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("cooc")
    p = sp.add_parser("dump"); p.add_argument("--classes", default=""); p.add_argument("--tag", default=""); p.add_argument("--check", action="store_true")
    p.add_argument("--shard", type=int, default=0); p.add_argument("--num-shards", type=int, default=1)
    p = sp.add_parser("fit"); p.add_argument("--tag", default="")
    sp.add_parser("dev-items")
    p = sp.add_parser("capture-dev"); p.add_argument("--shard", type=int, default=0); p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--limit", type=int, default=0)
    p = sp.add_parser("capture-real"); p.add_argument("--set", required=True, choices=["voc", "coco"]); p.add_argument("--arm", required=True, choices=ARMS)
    p.add_argument("--shard", type=int, default=0); p.add_argument("--num-shards", type=int, default=1); p.add_argument("--limit", type=int, default=0)
    p = sp.add_parser("report-dev"); p.add_argument("--boot", type=int, default=2000); p.add_argument("--tag", default=""); p.add_argument("--fit-tag", default="")
    p = sp.add_parser("report"); p.add_argument("--boot", type=int, default=2000); p.add_argument("--tag", default="")
    a = ap.parse_args()
    {"cooc": cooc, "dump": dump, "fit": fit, "dev-items": dev_items, "capture-dev": capture_dev, "capture-real": capture_real,
     "report-dev": report_dev, "report": report}[a.cmd](a)
