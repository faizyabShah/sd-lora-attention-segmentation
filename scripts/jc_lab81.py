#!/usr/bin/env python3
"""Run 81 (runs/81_clip_seed_gate/PLAN.md; env trdp, CLIP stage in env clipseg via jc_clip81.py): does the gate improve a CLIP
seed? Descriptive development lab on 100 fresh train photos (dev81).

items  (CPU) dev81: 50 VOC train + 50 COCO train2017 photos after dev..conf4, dev76 and dev78 -> <W>/dev81/items.json, masks/
words  (CPU) -> <W>/words.json: prompt word of every COCO-80 class and of every dev81 item, profile photo list, top fractions
[jc_clip81.py prof / seed in env clipseg -> <W>/<bb>/dump/, <W>/<bb>/seed/]
fit    (CPU) --bb naclip|sclip -> <W>/<bb>/fit.pt (object profile + 4 false-activation centroids per class, run 42's recipe)
run    (GPU) [--shard k --num-shards n] [--limit n] -> <W>/maps/<id>.npz (seed|arm, R2|arm at 64 x 64)
   SD 1.5 (one pass, as run 73): u- (no gate), ours (paper 2: per-module gate, low-resolution consensus)
   per CLIP backbone bb in naclip, sclip (seed = cosine of the word's text embedding to each patch, 28 x 28, bilinear to 64):
     bb|-   no gate
     bb|A   diffusion gate: mm(mm(seed) x SD 1.5 low-resolution consensus gate at 64 x 64)
     bb|B   CLIP gate: mm(mm(seed) x gate from CLIP patch features and CLIP profiles, bilinear to 64)
     bb|AB  both gates
   every seed -> R2 (walk on SD 1.5's last decoder self-attention + two re-seeding rounds, run 66 code)
score  (CPU) class-macro mIoU at 0.55 on the 64 x 64 map, no filter (run 76's scorer) ; report (CPU) -> result.md
"""
from __future__ import annotations

import argparse, json, math, os, random, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

W = Path(os.environ.get("LAB81_WORK", "/home/shafa/sg_comp/jc_lab81"))
OUT = ROOT / "runs/81_clip_seed_gate"
SET = "dev81"; NPH = {"voc": 50, "coco": 50}
BBS = ("naclip", "sclip"); GRID = 28
PROF = Path("/home/shafa/sg_comp/jc_lab77/ov42/items_prof.json")       # run 42's 1,600 size-20 profile photos (rank < 20)
ARMS = ("u-", "ours") + tuple(f"{b}|{g}" for b in BBS for g in ("-", "A", "B", "AB"))


def items(a):
    import jc_lab54 as L
    import jc_ov42 as O
    import jc_lab76 as L76
    ex = L.excluded(); md = W / SET / "masks"; md.mkdir(parents=True, exist_ok=True); X = []; taken = set(); info = {}
    for p in ("dev", "conf", "conf2", "conf3", "conf4"):
        taken |= {x["img"].split(":", 1)[1] for x in json.loads((L.W / p / "items.json").read_text())}
    taken |= {x["img"].split(":", 1)[1] for x in json.loads((L76.W / L76.SET / "items.json").read_text())}
    taken |= {x["img"].split(":", 1)[1] for x in json.loads(Path("/home/shafa/sg_comp/jc_lab78/dev78/items.json").read_text())}
    vt = sorted(l.strip() for l in open(L.VOC_TRAIN) if l.strip()); random.Random(L.SEED).shuffle(vt); n = k = 0
    while n < NPH["voc"]:
        pid = vt[k]; k += 1
        if pid in ex["pascal"] or pid in taken:
            continue
        Lx = L.pascal_items("voc", pid, md)
        if Lx:
            X += Lx; n += 1; taken.add(pid)
    info["voc"] = k
    d = json.loads((O.COCO / "annotations/instances_train2017.json").read_text())
    cat = {c["id"]: O.C2V.get(c["name"], c["name"]) for c in d["categories"]}; imgs = {i["id"]: i for i in d["images"]}
    by = defaultdict(list)
    for an in d["annotations"]:
        by[an["image_id"]].append((cat[an["category_id"]], an))
    pool = sorted(by); random.Random(L.SEED + 2).shuffle(pool); n = k = 0
    while n < NPH["coco"]:
        i = pool[k]; k += 1
        if i in ex["coco"] or str(i) in taken:
            continue
        Lx = L.coco_items(i, imgs[i], by[i], md, O.C40, O.C2V, O.CLS80)
        if Lx:
            X += Lx; n += 1; taken.add(str(i))
    info["coco"] = k
    (W / SET / "items.json").write_text(json.dumps(X, indent=0))
    for col in NPH:
        Lc = [x for x in X if x["col"] == col]
        print(f"{SET} {col}: {len({x['img'] for x in Lc})} photos, {len(Lc)} items ({sum(x['area'] < 0.05 for x in Lc)} small), "
              f"{len({x['name'] for x in Lc})} classes; pool positions scanned {info[col]}", flush=True)


def words(a):
    import jc_realvoc as R
    import jc_ov42 as O
    import jc_ours44 as O44
    import jc_trio as T
    Wm = R.word_map()
    X = json.loads((W / SET / "items.json").read_text())
    out = {"cls80": {c: O.pword(c, Wm) for c in O.CLS80},
           "items": {x["id"]: list(O44.keyword(x["col"], x["name"], Wm)) for x in X},
           "top_obj": T.TOP_OBJ, "top_spur": T.TOP_SPUR, "coco": str(O.COCO), "prof": str(PROF)}
    (W / "words.json").write_text(json.dumps(out, indent=1)); print(f"words: {len(out['cls80'])} classes, {len(out['items'])} items", flush=True)


def fit(a):
    import torch
    import torch.nn.functional as F
    import jc_ours44 as O44
    M = O44.M; torch.set_num_threads(a.workers)
    Pj = json.loads(PROF.read_text()); CLS80 = list(json.loads((W / "words.json").read_text())["cls80"])
    fs = sorted(f for f in (W / a.bb / "dump").glob("p*.npz") if ".tmp" not in f.name)
    assert a.smoke or len(fs) == len(Pj["items"]), (len(fs), len(Pj["items"]))
    obj = defaultdict(list); neg = defaultdict(list)
    for f in fs:
        z = np.load(f); c = str(z["cls"])
        obj[c].append((int(z["rank"]), torch.from_numpy(z["o"]), int(z["ko"])))
        for k in z.files:
            if k.startswith("n_"):
                neg[CLS80[int(k[2:])]].append(torch.from_numpy(z[k].astype(np.float32)))
    FIT = {"mo": {}, "neg": {}}; nneg = {}
    for c, Lx in obj.items():
        Lx.sort(key=lambda x: x[0]); sub = Lx[:20]; FIT["mo"][(c, "clip")] = sum(x[1] for x in sub) / sum(x[2] for x in sub)
    for c in list(neg):
        X = F.normalize(torch.cat(neg.pop(c)), dim=1); C4, _, _ = M.cluster(X, 4); FIT["neg"][(c, "clip")] = {4: C4}; nneg[c] = int(X.shape[0])
    torch.save({"fit": FIT, "nneg": nneg}, W / a.bb / "fit.pt")
    print(f"fit {a.bb}: {len(fs)} photos; {len(FIT['mo'])} object profiles; {len(FIT['neg'])} negative sets; "
          f"negative patches min {min(nneg.values()) if nneg else 0}, centroids kept min {min(v[4].shape[0] for v in FIT['neg'].values()) if nneg else 0}", flush=True)


def run(a):
    import torch
    import torch.nn.functional as F
    from PIL import Image
    import jc_ours44 as O44, jc_d166 as D66
    R, R37, G36, M, DEV = O44.R, O44.R37, O44.G36, O44.M, O44.DEV
    pipe, rec = R.load(); Wm = R.word_map(); UP = D66.UP
    P42 = torch.load(O44.O.WORK / "fit.pt", weights_only=False)["fit"]["20"]
    P = M.to_dev({"mo": dict(P42["mo"]), "neg": dict(P42["neg"])})
    PB = {b: M.to_dev(torch.load(W / b / "fit.pt", weights_only=False)["fit"]) for b in BBS}
    w_u = torch.full((len(R.CA_IDX),), 1 / len(R.CA_IDX), device=DEV)
    X = json.loads((W / SET / "items.json").read_text())[a.shard::a.num_shards]; X = X[:a.limit] if a.limit else X
    od = W / "maps"; od.mkdir(parents=True, exist_ok=True); first = True
    mm = lambda s: (s - s.min()) / (s.max() - s.min()).clamp_min(1e-12)
    up = lambda v: F.interpolate(v.float().reshape(1, 1, GRID, GRID), size=(64, 64), mode="bilinear", align_corners=False)[0, 0]
    for x in X:
        o = od / f"{x['id']}.npz"
        if o.exists():
            continue
        t0 = time.perf_counter(); key, word = O44.keyword(x["col"], x["name"], Wm)
        with torch.no_grad():
            R.one_pass(pipe, rec, np.asarray(Image.open(ROOT / x["path"]).convert("RGB")), f"A photograph of a {word}", word)
            Q = R.qbar(rec); res = {m: math.isqrt(q.shape[0]) for m, q in Q.items()}
            base = {m: g for m, q in Q.items() if (g := R37.g_mk4(P, key, m, q)) is not None}
            low = [m for m in base if res[m] < 64]
            gp = G36.consensus(base, {m: (1.0 if res[m] < 64 else 0.0) for m in base}) if base else {}
            su = R.make_seed(rec, w_u, None).float(); sp = R.make_seed(rec, w_u, R37.powered(gp, Q, 1.0)).float()
            cb = None
            if low:
                cb = (sum(F.interpolate(base[m].float().view(1, 1, res[m], res[m]), size=(64, 64), mode="bilinear", align_corners=False)[0, 0]
                          for m in low) / len(low)).clamp(0, 1)
            S = [su.reshape(64, 64), sp.reshape(64, 64)]; info = {}
            for b in BBS:
                z = np.load(W / b / "seed" / f"{x['id']}.npz"); assert str(z["word"]) == word, (z["word"], word)
                s = mm(up(torch.from_numpy(z["s"].astype(np.float32)).to(DEV)))
                Fp = torch.from_numpy(z["f"].astype(np.float32)).to(DEV); Fp = F.normalize(Fp, dim=1)
                gb = R37.g_mk4(PB[b], key, "clip", Fp); info[b] = gb is not None
                gB = up(gb).clamp(0, 1) if gb is not None else None
                gA = cb
                S += [s, s if gA is None else mm(s * gA), s if gB is None else mm(s * gB),
                      s if gA is None and gB is None else mm(s * (1 if gA is None else gA) * (1 if gB is None else gB))]
            S = D66.mmb(torch.stack([v.reshape(-1) for v in S]))
            Gr = D66.graph([rec.pair_qk[m] for m in UP]); _, R2 = D66.d1_r2(Gr, S); del Gr
        if first:
            print(f"[lab81] SD gates {len(base)} modules, consensus over {len(low)}; CLIP gate present: {info}", flush=True); first = False
        d = {}
        for i, nm in enumerate(ARMS):
            d[f"seed|{nm}"] = S[i].reshape(64, 64).cpu().numpy().astype(np.float16); d[f"R2|{nm}"] = R2[i].reshape(64, 64).cpu().numpy().astype(np.float16)
        assert all(np.isfinite(v.astype(np.float32)).all() for v in d.values())
        tmp = o.with_name(o.stem + ".tmp.npz"); np.savez(tmp, **d); os.replace(tmp, o)
        print(f"[lab81] {x['id']} {x['name']} {time.perf_counter() - t0:.1f}s", flush=True)
        rec.clear(); torch.cuda.empty_cache()


def score(a):
    import multiprocessing as mp
    import torch
    import jc_lab76 as L76
    torch.set_num_threads(1); od = W / "scores"; od.mkdir(parents=True, exist_ok=True)
    fs = sorted(f for f in (W / "maps").glob("*.npz") if ".tmp" not in f.name)
    with mp.Pool(a.workers) as p:
        list(p.imap_unordered(L76._score_one, [(f, str(W / SET / "masks"), str(od)) for f in fs]))
    print(f"scored {len(fs)} {SET} items", flush=True)


def report(a):
    from jc_ladder70 import Set
    X = {x["id"]: x for x in json.loads((W / SET / "items.json").read_text())}
    fs = sorted(f for f in (W / "scores").glob("*.npz") if ".tmp" not in f.name); it = [X[f.stem] for f in fs]
    Z = [np.load(f) for f in fs]; keys = [str(k) for k in Z[0]["keys"]]; C = np.stack([z["c"] for z in Z]); ki = {k: i for i, k in enumerate(keys)}
    cols = {"VOC": [i for i, x in enumerate(it) if x["col"] == "voc"], "COCO": [i for i, x in enumerate(it) if x["col"] == "coco"]}
    sets = {c: Set(np.array([it[i]["cls"] for i in ix]), np.array([it[i]["img"] for i in ix]), a.boot) for c, ix in cols.items()}
    get = lambda k, c: C[cols[c], ki[k]]
    fd = lambda v: "{:+.3f} [{:+.3f}, {:+.3f}]".format(*v)
    L = ["# Run 81: the gate on CLIP seeds, dev81 (`PLAN.md`)\n",
         f"{len({x['img'] for x in it})} photos, {len(it)} items ({len(cols['VOC'])} VOC, {len(cols['COCO'])} COCO). Class-macro mIoU at 0.55 "
         "on the 64 x 64 map, no filter. R2 = walk on SD 1.5 self-attention + two re-seeding rounds. Paired photo bootstrap (2,000).\n",
         "## 1. mIoU\n", "| Seed | Gate | seed VOC | seed COCO | R2 VOC | R2 COCO | R2 mean |", "|---|---|---:|---:|---:|---:|---:|"]
    lab = {"u-": ("SD 1.5", "none"), "ours": ("SD 1.5", "NEGATE (per module)")}
    for nm in ARMS:
        sd, gt = lab[nm] if nm in lab else (nm.split("|")[0], {"-": "none", "A": "A: diffusion gate", "B": "B: CLIP gate", "AB": "A + B"}[nm.split("|")[-1]])
        r = {c: sets[c].miou(get(f"R2|{nm}", c)) for c in cols}; s = {c: sets[c].miou(get(f"seed|{nm}", c)) for c in cols}
        L.append(f"| {sd} | {gt} | {s['VOC']:.3f} | {s['COCO']:.3f} | {r['VOC']:.3f} | {r['COCO']:.3f} | {(r['VOC'] + r['COCO']) / 2:.3f} |")
    L += ["\n## 2. Gate − no gate, same seed [95%]\n", "| Seed | Gate | Δ seed VOC | Δ seed COCO | Δ R2 VOC | Δ R2 COCO | Δ R2 mean | lead |",
          "|---|---|---|---|---|---|---:|---|"]
    rows = [("SD 1.5", "NEGATE", "ours", "u-")] + [(b, g, f"{b}|{g}", f"{b}|-") for b in BBS for g in ("A", "B", "AB")]
    for sd, gt, k1, k0 in rows:
        ds = {c: sets[c].delta(get(f"seed|{k1}", c), get(f"seed|{k0}", c)) for c in cols}
        dr = {c: sets[c].delta(get(f"R2|{k1}", c), get(f"R2|{k0}", c)) for c in cols}
        mean = (dr["VOC"][0] + dr["COCO"][0]) / 2; lead = mean >= 0.02 and all(dr[c][2] >= 0 for c in cols)
        L.append(f"| {sd} | {gt} | {fd(ds['VOC'])} | {fd(ds['COCO'])} | {fd(dr['VOC'])} | {fd(dr['COCO'])} | {mean:+.3f} | {'yes' if lead else 'no'} |")
    L += ["\n## 3. Gated CLIP seed − NEGATE (R2) [95%]\n", "| Seed | Gate | VOC | COCO |", "|---|---|---|---|"]
    for b in BBS:
        for g in ("-", "A", "B", "AB"):
            L.append(f"| {b} | {g} | " + " | ".join(fd(sets[c].delta(get(f"R2|{b}|{g}", c), get("R2|ours", c))) for c in cols) + " |")
    L += ["\nLead (registered in PLAN.md): mean R2 Δ over the two columns ≥ +0.020 and neither column's upper bound below 0. "
          "A lead only qualifies a gate for a separately registered benchmark run."]
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"result{a.tag}.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("items"); sp.add_parser("words")
    p = sp.add_parser("fit"); p.add_argument("--bb", required=True, choices=BBS); p.add_argument("--workers", type=int, default=8); p.add_argument("--smoke", action="store_true")
    p = sp.add_parser("run"); p.add_argument("--shard", type=int, default=0); p.add_argument("--num-shards", type=int, default=1); p.add_argument("--limit", type=int, default=0)
    p = sp.add_parser("score"); p.add_argument("--workers", type=int, default=16)
    p = sp.add_parser("report"); p.add_argument("--boot", type=int, default=2000); p.add_argument("--tag", default="")
    a = ap.parse_args()
    {"items": items, "words": words, "fit": fit, "run": run, "score": score, "report": report}[a.cmd](a)
