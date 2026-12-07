#!/usr/bin/env python3
"""Run 91 (runs/91_cooc_competition/PLAN.md; env trdp): fixes for the co-occurring-object error of the gate.

cooc (CPU)     competitors per word: the top-3 competitor-vocabulary words in the captions of its 20 profile photos -> <W>/cooc.json
fit (CPU)      C3: negatives refit from the word's negative photos whose captions mention a competitor (run 90's all-word pass)
                                                                                                                -> <W>/fit91.pt
capture (GPU)  PASCAL Context train, development classes: u- L C1 C3 seeds -> R2; C2 = L's R2 with competition after the walk
                                                                                                                -> <W>/dev/cap_real_context/
score (CPU)    run 66's real scorer (D166_GUIDED=R2 D166_CRF=)                                                  -> <W>/dev/scores_real_context/
report (CPU)   stage 1 selection                                                                                -> runs/91_cooc_competition/result_dev{tag}.md
"""
from __future__ import annotations

import argparse, json, math, os, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
W = Path(os.environ.get("CO91_WORK", "/home/shafa/sg_comp/jc_co91"))
os.environ.setdefault("D166_WORK", str(W / "dev"))
W90 = Path("/home/shafa/sg_comp/jc_neg90")
OUT = ROOT / "runs/91_cooc_competition"
ARMS = ("C1", "C2", "C3")
SEEDS = ("u-", "L", "C1", "C3")            # seeds that are walked; C2 re-uses L's walk
N_TOP, MIN_PHOTOS, MIN_NEG_PHOTOS, THR, EPS = 3, 3, 20, 0.55, 1e-6
# competitor vocabulary (fixed in PLAN.md): COCO words except "dining table" (covered by "table") + run 44's object words
OBJ44 = ["bag", "cabinet", "computer", "door", "flower", "light", "plate", "shelves", "sign", "table", "window"]
# development classes on PASCAL Context train (fixed in PLAN.md): VOC classes + run 44's object words, none of the held-out 60
DEV44 = ["bag", "cabinet", "computer", "door", "flower", "light", "plate", "shelves", "sign", "window"]


def _O():
    import jc_ov42 as O
    return O


def _O44():
    import jc_ours44 as O44
    return O44


def vocab():
    O = _O()
    return [c for c in O.CLS80 if c != "dining table"] + OBJ44


def mm_(cap, w):
    O44 = _O44()
    return O44.ment44(cap, w) if w in O44.SYN44 else _O().mentions(cap, w)


def dev_classes():
    from jc_real44 import VOC20
    return sorted(VOC20) + DEV44


def _captions():
    O = _O(); caps = defaultdict(list)
    for x in json.loads((O.COCO / "annotations/captions_train2017.json").read_text())["annotations"]:
        caps[x["image_id"]].append(x["caption"])
    return caps


# ---------------------------------------------------------------- cooc
def cooc(a):
    O = _O(); O44 = _O44(); caps = _captions(); V = vocab()
    prof = defaultdict(list)
    for p in json.loads((O.WORK / "items_prof.json").read_text())["items"]:
        if p["rank"] < 20:
            prof[p["cls"]].append(p["img"])
    for j in json.loads((O44.WORK / "items_prof44.json").read_text())["jobs"]:
        if j["pos"]:
            prof[j["pos"]].append(j["img"])
    out = {}
    for c in sorted(set(O.CLS80) | set(O44.NEW)):
        assert len(prof[c]) == 20, (c, len(prof[c]))
        cand = [v for v in V if v != c and not mm_(c, v) and not mm_(v, c)]
        cnt = {v: sum(any(mm_(s, v) for s in caps[i]) for i in prof[c]) for v in cand}
        order = sorted((v for v in cand if cnt[v] >= MIN_PHOTOS), key=lambda v: (-cnt[v], v)); top = []
        for v in order:                       # overlapping names (e.g. "light" / "traffic light"): keep the more frequent
            if not any(mm_(v, u) or mm_(u, v) for u in top):
                top.append(v)
            if len(top) == N_TOP:
                break
        out[c] = {"top": top, "count": {v: cnt[v] for v in top}}
        print(f"cooc {c!r}: " + ", ".join(f"{v} ({cnt[v]})" for v in top), flush=True)
    W.mkdir(parents=True, exist_ok=True); (W / "cooc.json").write_text(json.dumps(out, indent=1))
    dc = [O44.keyword("context", c, None)[0] if c == "dining table" else c for c in dev_classes()]
    print(f"development classes with >= 1 competitor: {sum(len(out[c]['top']) >= 1 for c in dc)} of {len(dc)}", flush=True)


# ---------------------------------------------------------------- fit (C3)
def fit(a):
    import torch, torch.nn.functional as F
    O = _O(); O44 = _O44(); M = O.M
    CO = json.loads((W / "cooc.json").read_text()); caps = _captions()
    F42 = torch.load(O.WORK / "fit.pt", weights_only=False); mods = F42["modules"]
    NEG = {**F42["fit"]["20"]["neg"], **torch.load(O44.WORK / "fit44.pt", weights_only=False)["fit"]["neg"]}
    src_of = {**{w: "42" for w in O.CLS80}, **{w: "44" for w in O44.NEW}}
    oid = lambda x, s: x["id42"] if s == "42" else x["id44"]
    X = json.loads((W90 / "jobs.json").read_text())
    X = X[: a.limit] if a.limit else X
    rows = defaultdict(list)                           # (word, mi) -> [(order id, feats, partner photo)]
    for x in X:
        z = np.load(W90 / "pass80" / f"{x['img']}.npz")
        for s, vs in (("42", x["neg42"]), ("44", x["neg44"])):
            for v in vs:
                if src_of[v] != s:
                    continue
                part = any(mm_(cap, u) for u in CO[v]["top"] for cap in caps[x["img"]])
                for mi in range(len(mods)):
                    rows[(v, mi)].append((oid(x, s), z[f"nf.{s}.{v}.{mi:02d}"], part))
    FIT = {}; ST = {}; dN = 0.0
    for (v, mi), L in sorted(rows.items()):
        m = mods[mi]; L.sort(key=lambda t: t[0])
        Xn = F.normalize(torch.cat([torch.from_numpy(t[1].astype(np.float32)) for t in L]), dim=1)
        if not a.limit and mi in (0, len(mods) - 1):
            CN, _, _ = M.cluster(Xn, 4); dN = max(dN, float((CN - NEG[(v, m)][4].float().cpu()).abs().max()))
        part = torch.cat([torch.full((len(t[1]),), t[2]) for t in L]); nph = sum(t[2] for t in L)
        ST[(v, mi)] = (nph, len(L))
        if nph >= MIN_NEG_PHOTOS:
            C4, _, _ = M.cluster(Xn[part], 4); FIT[(v, m)] = {4: C4}
    print(f"check N (refit, all negatives) vs the method's centroids, first/last module: max |diff| {dN:.1e}", flush=True)
    words = sorted({v for v, _ in FIT})
    print(f"C3: {len(words)} words with >= {MIN_NEG_PHOTOS} partner photos; e.g. "
          + ", ".join(f"{v} {ST[(v, 0)][0]}/{ST[(v, 0)][1]}" for v in words[:8]), flush=True)
    torch.save({"fit": FIT, "stats": ST, "modules": mods, "n_vs_L": dN}, W / f"fit91{a.tag}.pt")


# ---------------------------------------------------------------- capture
def _dev_items(a):
    dc = set(dev_classes())
    X = [x for x in json.loads((W90 / "items_train.json").read_text()) if x["primary"] and x["cls"] in dc]
    if a.limit:
        X = X[:: max(1, len(X) // a.limit)][: a.limit]
    return X


def capture(a):
    import torch
    from PIL import Image
    import jc_d166 as D66
    O44 = _O44(); R, R37, G36, M, T, DEV = O44.R, O44.R37, O44.G36, O44.M, O44.T, O44.DEV
    O = _O(); CO = json.loads((W / "cooc.json").read_text())
    pipe, rec = R.load(); Wm = R.word_map()
    K = T.class_keys({"pipe": pipe, "ca_modules": rec.ca_order}, sorted(set(vocab())))
    P42 = torch.load(O.WORK / "fit.pt", weights_only=False)["fit"]["20"]; P44 = torch.load(O44.WORK / "fit44.pt", weights_only=False)["fit"]
    PL = {"mo": {**P42["mo"], **P44["mo"]}, "neg": {**P42["neg"], **P44["neg"]}}
    F91 = torch.load(W / f"fit91{a.fit_tag}.pt", weights_only=False)["fit"]
    PA = {"L": M.to_dev(PL), "C3": M.to_dev({"mo": PL["mo"], "neg": {**PL["neg"], **F91}})}
    X = _dev_items(a)[a.shard::a.num_shards]
    out = D66.W / "cap_real_context"; out.mkdir(parents=True, exist_ok=True); checked = False
    w_u = torch.full((len(R.CA_IDX),), 1 / len(R.CA_IDX), device=DEV)

    def gate(P, key, Q, res):
        base = {m: g for m, q in Q.items() if (g := R37.g_mk4(P, key, m, q)) is not None}
        return R37.powered(G36.consensus(base, {m: (1.0 if res[m] < 64 else 0.0) for m in base}), Q, 1.0) if base else None

    def comp_seed(v, g):
        s = torch.zeros((64, 64), device=DEV)
        for i, m in enumerate(rec.ca_order):
            t = O.word_attn(rec, K, v, m); t = t if g is None else t * g[m]; side = math.isqrt(t.numel())
            s += torch.nn.functional.interpolate(t.reshape(1, 1, side, side), size=(64, 64), mode="bilinear", align_corners=False)[0, 0] * w_u[i]
        return s.reshape(-1)

    with torch.no_grad():
        for x in X:
            o = out / f"{x['id']}.npz"
            if o.exists():
                continue
            t0 = time.perf_counter(); key, word = O44.keyword("context", x["cls"], Wm); comps = CO[key]["top"]
            R.one_pass(pipe, rec, np.asarray(Image.open(ROOT / x["path"]).convert("RGB")), f"A photograph of a {word}", word)
            Q = R.qbar(rec); res = {m: math.isqrt(q.shape[0]) for m, q in Q.items()}
            gL, g3 = gate(PA["L"], key, Q, res), gate(PA["C3"], key, Q, res)
            sU = R.make_seed(rec, w_u, None).float().reshape(-1); sL = R.make_seed(rec, w_u, gL).float().reshape(-1)
            s3 = R.make_seed(rec, w_u, g3).float().reshape(-1)
            if comps:
                SP = D66.mmb(torch.stack([comp_seed(v, gate(PA["L"], v, Q, res)) for v in comps]))
                sw = D66.mmb(sL[None])[0]; s1 = sw * sw / (sw + SP.max(0).values + EPS)
            else:
                SP = None; s1 = sL
            S = D66.mmb(torch.stack([sU, sL, s1, s3]))
            if not checked:
                f90 = W90 / "dev" / "cap_real_context" / f"{x['id']}.npz"
                if f90.exists():
                    z = np.load(f90); i = [str(n) for n in z["names"]].index("L|seed")
                    print(f"check {x['id']} L seed vs run 90's capture (float16): max |diff| "
                          f"{np.abs(S[1].cpu().numpy() - z['maps'][i].astype(np.float32).reshape(-1)).max():.1e}", flush=True)
                checked = True
            Gr = D66.graph([rec.pair_qk[m] for m in D66.UP])
            _, R2 = D66.d1_r2(Gr, S if SP is None else torch.cat([S, SP]))
            if SP is not None:
                rw, rp = R2[1], R2[len(SEEDS):].max(0).values
                c2 = torch.where((rp >= THR) & (rp > rw), torch.zeros_like(rw), rw)
            else:
                c2 = R2[1]
            del Gr
            maps = [S[i] for i in range(len(SEEDS))] + [R2[i] for i in range(len(SEEDS))] + [c2]
            names = [f"{s}|seed" for s in SEEDS] + [f"{s}|R2" for s in SEEDS] + ["C2|R2"]
            arr = np.stack([m_.float().cpu().numpy().reshape(64, 64) for m_ in maps]); assert np.isfinite(arr).all()
            tmp = o.with_name(o.stem + ".tmp.npz")
            np.savez(tmp, maps=arr.astype(np.float16), names=np.array(names), cls=x["cls"], key=key, comps=np.array(comps, dtype=str),
                     area=float(x["area"]))
            os.replace(tmp, o)
            print(f"[co91:ctx-train] {x['id']} {x['cls']} -> {key} vs {comps} {time.perf_counter() - t0:.1f}s", flush=True)
            rec.clear(); torch.cuda.empty_cache()


def score(a):
    from multiprocessing import get_context
    import jc_d166 as D66
    out = D66.W / "scores_real_context"; out.mkdir(parents=True, exist_ok=True)
    jobs_ = [("real", "context", x, str(out / f"{x['id']}.npz")) for x in _dev_items(a)
             if (D66.W / "cap_real_context" / f"{x['id']}.npz").exists()]
    with get_context("fork").Pool(a.workers) as p:
        for _ in p.imap_unordered(D66.score_one, jobs_, chunksize=8):
            pass
    print(f"scored {len(jobs_)} Context train items", flush=True)


# ---------------------------------------------------------------- report
def report(a):
    import jc_score44 as S44
    import jc_d166 as D66
    from jc_ladder70 import Set
    from jc_real44 import VOC20
    at = lambda v: v[S44.T55] if v.ndim == 2 else v
    Z = [np.load(f) for f in sorted((D66.W / "scores_real_context").glob("*.npz")) if ".tmp" not in f.name]
    CO = json.loads((W / "cooc.json").read_text()); O44 = _O44()
    cls = np.array([str(z["cls"]) for z in Z]); img = np.array([str(z["img"]) for z in Z])
    get = lambda k, sel=slice(None): np.stack([at(z[f"{k}|R2|g"]) for z in Z])[sel]
    S = Set(cls, img, a.boot)
    L = ["# Run 91, stage 1: co-occurrence competition on PASCAL Context train (`PLAN.md`)\n",
         f"Class-macro mIoU at 0.55 after R2 + edge-aware filter; paired photo bootstrap ({a.boot}). "
         f"{len(Z)} items, {len(set(cls))} classes, {len(set(img))} photos.\n",
         "## 1. mIoU and Δ vs L [95%]\n", "| Arm | mIoU | Δ vs L |", "|---|---:|---|"]
    base = get("L"); res = {}
    for k, lab in (("u-", "no gate"), ("L", "method (L)"), ("C1", "C1 seed competition"), ("C2", "C2 walk competition"),
                   ("C3", "C3 partner-photo negatives")):
        if k in ("u-", "L"):
            L.append(f"| {lab} | {S.miou(get(k)):.3f} | — |"); continue
        d = S.delta(get(k), base); res[k] = d
        L.append(f"| {lab} | {S.miou(get(k)):.3f} | {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}] |")
    best = max(res, key=lambda k: res[k][0]); d = res[best]; ok = d[0] >= 0.010 and d[1] > 0
    L += [f"\n**Selected: {best}** (largest Δ). Rule: Δ ≥ +0.010 and lower bound > 0 → **{'PASSES' if ok else 'FAILED'}**.\n",
          "## 2. Descriptive: by class group\n", "| Arm | VOC classes | run 44 object words |", "|---|---|---|"]
    voc = np.isin(cls, sorted(VOC20))
    for k in ARMS:
        cells = []
        for sel in (voc, ~voc):
            Ss = Set(cls[sel], img[sel], a.boot); dd = Ss.delta(get(k, sel), get("L", sel)); cells.append(f"{dd[0]:+.3f} [{dd[1]:+.3f}, {dd[2]:+.3f}]")
        L.append(f"| {k} | " + " | ".join(cells) + " |")
    L += ["\n## 3. Descriptive: per class, Δ vs L\n", "| Class | items | competitors | " + " | ".join(ARMS) + " |", "|---|---:|---|" + "---:|" * len(ARMS)]
    for c in sorted(set(cls)):
        sel = cls == c; Ss = Set(cls[sel], img[sel], 1)
        comp = ", ".join(CO["table" if c == "dining table" else c]["top"])
        L.append(f"| {c} | {int(sel.sum())} | {comp} | " + " | ".join(f"{Ss.miou(get(k, sel)) - Ss.miou(get('L', sel)):+.3f}" for k in ARMS) + " |")
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"result_dev{a.tag}.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("cooc", "fit", "capture", "score", "report"):
        p = sub.add_parser(c); p.add_argument("--shard", type=int, default=0); p.add_argument("--num-shards", type=int, default=1)
        p.add_argument("--limit", type=int, default=0); p.add_argument("--workers", type=int, default=8); p.add_argument("--tag", default="")
        p.add_argument("--fit-tag", default=""); p.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    {"cooc": cooc, "fit": fit, "capture": capture, "score": score, "report": report}[a.cmd](a)
