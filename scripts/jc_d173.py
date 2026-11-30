#!/usr/bin/env python3
"""Run 73 (paper 2 gate-design table, descriptive): every gate variant in one capture per real item.

ctx-dump (GPU)  background queries of each class's 20 reference photos (run 42 profile photos, rank < 20):
                per module, the queries whose attention to the class word is below the photo's median, uniformly
                subsampled (seeded) to 24 x kn, so 20 photos give 480 x kn queries per (class, module) = the size of
                the false-activation pool (480 negative photos x kn).            -> <W>/ctx_dump/<id>.npz
refit (CPU)     false-activation pools from run 42's dumps re-clustered at K = 1 and 2 (run 42's M.cluster);
                background pools clustered at K = 4.                              -> <W>/fit73.pt
capture-real    VOC val / COCO val2017 (run 66 items, one t = 100 pass), seeds (uniform module weights, gamma 1):
  u-    no gate (reference)
  none  object profile only: cosine of each query to the object profile, min-max over the module's queries; LR mean
  ctx   background negatives (K = 4); LR mean
  K1/K2 false-activation negatives with 1 / 2 centroids; LR mean
  ours  false-activation negatives, K = 4, low-resolution consensus (mean)   (= paper 2's method)
  each  each module gated by its own gate (no consensus)
  all   consensus over all modules (64 x 64 included)
  hi    consensus over the 64 x 64 modules only
  med   low-resolution consensus, median   (run 41's LR-med)
  trim  low-resolution consensus, trimmed mean (run 41's LR-trim)
  Each seed -> R2 (walk + two re-seeding rounds; run 66 code). Scoring: run 66's jc_d166.score with
  D166_WORK=<W> D166_GUIDED=R2 D166_CRF= (raw and filter).
report
"""
from __future__ import annotations

import argparse, json, math, os, sys, time, zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("D166_WORK", "/home/shafa/sg_comp/jc_d173")
import jc_d166 as D66  # noqa: E402

W = D66.W
OUT = ROOT / "runs/73_gate_design"
UP = D66.UP
SEEDS = ("u-", "none", "ctx", "K1", "K2", "ours", "each", "all", "hi", "med", "trim")
PROPS = ("seed", "R2")
NREF = 20
VOC20 = {"aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow", "dining table", "dog", "horse",
         "motorbike", "person", "potted plant", "sheep", "sofa", "train", "tv"}


# ---------------------------------------------------------------- background (context) dump
def ctx_dump(a):
    import torch
    from PIL import Image
    import jc_ov42 as O
    R, T = O.R, O.T
    pipe, rec = R.load(); Wm = R.word_map(); K = T.class_keys({"pipe": pipe, "ca_modules": rec.ca_order}, O.CLS80)
    Pj = json.loads((O.WORK / "items_prof.json").read_text())
    it = [x for x in Pj["items"] if x["rank"] < NREF][a.shard::a.num_shards]
    it = it[:a.limit] if a.limit else it
    out = W / "ctx_dump"; out.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for x in it:
            o = out / f"{x['id']}.npz"
            if o.exists():
                continue
            t0 = time.perf_counter(); c = x["cls"]; per = Pj["nneg"][c] / NREF
            R.one_pass(pipe, rec, np.asarray(Image.open(O.COCO / x["path"]).convert("RGB")), f"A photograph of a {O.pword(c, Wm)}", O.pword(c, Wm))
            Q = R.qbar(rec); d = {"cls": c, "rank": x["rank"], "modules": np.array(rec.ca_order)}
            for mi, m in enumerate(rec.ca_order):
                N = Q[m].shape[0]; kn = max(1, round(T.TOP_SPUR * N)); n = math.ceil(per * kn)
                low = O.word_attn(rec, K, c, m).argsort()[: N // 2]
                g = torch.Generator(device="cpu").manual_seed(zlib.crc32(f"{x['id']}|{mi}".encode()))
                pick = low[torch.randperm(low.numel(), generator=g)[: min(n, low.numel())].to(low.device)]
                d[f"c_{mi:02d}"] = Q[m][pick].cpu().numpy().astype(np.float16)
            tmp = o.with_name(o.stem + ".tmp.npz"); np.savez(tmp, **d); os.replace(tmp, o)
            print(f"[d173:ctx] {x['id']} {c} {time.perf_counter() - t0:.1f}s", flush=True)
            rec.clear(); torch.cuda.empty_cache()


# ---------------------------------------------------------------- refit
def refit(a):
    import torch
    import torch.nn.functional as F
    import jc_ov42 as O
    M = O.M; torch.manual_seed(0); torch.set_num_threads(a.workers)
    fs = sorted(f for f in (O.WORK / "dump").glob("p*.npz") if ".tmp" not in f.name)
    mods = [str(x) for x in np.load(fs[0])["modules"]]
    neg = defaultdict(list)
    for f in fs:
        z = np.load(f)
        for k in z.files:
            if k.startswith("n_"):
                _, mi, wk = k.split("_"); neg[(O.CLS80[int(wk)], int(mi))].append(torch.from_numpy(z[k].astype(np.float32)))
    ctx = defaultdict(list)
    for f in sorted(f for f in (W / "ctx_dump").glob("*.npz") if ".tmp" not in f.name):
        z = np.load(f); c = str(z["cls"])
        for k in z.files:
            if k.startswith("c_"):
                ctx[(c, int(k[2:]))].append(torch.from_numpy(z[k].astype(np.float32)))
    out = {"neg1": {}, "neg2": {}, "ctx4": {}, "n_neg": {}, "n_ctx": {}, "modules": mods}
    for (c, mi), parts in neg.items():
        X = F.normalize(torch.cat(parts), dim=1); out["n_neg"][(c, mods[mi])] = int(X.shape[0])
        for K in (1, 2):
            out[f"neg{K}"][(c, mods[mi])] = M.cluster(X, K)[0]
    for (c, mi), parts in ctx.items():
        X = F.normalize(torch.cat(parts), dim=1); out["n_ctx"][(c, mods[mi])] = int(X.shape[0])
        out["ctx4"][(c, mods[mi])] = M.cluster(X, 4)[0]
    torch.save(out, W / "fit73.pt")
    r = [out["n_ctx"][k] / out["n_neg"][k] for k in out["n_ctx"] if k in out["n_neg"]]
    print(f"refit: {len(out['neg1'])} false-activation pairs, {len(out['ctx4'])} background pairs; "
          f"background / false-activation pool size min {min(r):.2f} max {max(r):.2f}", flush=True)


# ---------------------------------------------------------------- capture: real
def capture_real(a):
    import torch
    import torch.nn.functional as F
    from PIL import Image
    import jc_ours44 as O44, jc_cons41 as J41
    from jc_real44 import WORK as W44
    R, R37, G36, M, DEV = O44.R, O44.R37, O44.G36, O44.M, O44.DEV
    pipe, rec = R.load(); Wm = R.word_map()
    P42 = torch.load(O44.O.WORK / "fit.pt", weights_only=False)["fit"]["20"]
    P = M.to_dev({"mo": dict(P42["mo"]), "neg": dict(P42["neg"])})
    F73 = torch.load(W / "fit73.pt", weights_only=False)
    ALT = {k: {kk: v.to(DEV) for kk, v in F73[k].items()} for k in ("neg1", "neg2", "ctx4")}
    it = [x for x in json.loads((W44 / "items.json").read_text())[a.set] if x["primary"]][a.shard::a.num_shards]
    it = it[:a.limit] if a.limit else it
    out = W / f"cap_real_{a.set}"; out.mkdir(parents=True, exist_ok=True); checked = False
    w_u = torch.full((len(R.CA_IDX),), 1 / len(R.CA_IDX), device=DEV)

    def gates(key, Q, C):
        return {m: g for m, q in Q.items() if (P["mo"].get((key, m)) is not None and C.get((key, m)) is not None
                                              and (g := M.g_multi(q, P["mo"][(key, m)], C[(key, m)])) is not None)}

    with torch.no_grad():
        for x in it:
            o = out / f"{x['id']}.npz"
            if o.exists():
                continue
            t0 = time.perf_counter(); key, word = O44.keyword(a.set, x["cls"], Wm)
            path = O44.COCO / x["path"] if a.set == "coco" else ROOT / x["path"]
            R.one_pass(pipe, rec, np.asarray(Image.open(path).convert("RGB")), f"A photograph of a {word}", word)
            Q = R.qbar(rec); res = {m: math.isqrt(q.shape[0]) for m, q in Q.items()}
            lr = lambda gd: G36.consensus(gd, {m: (1.0 if res[m] < 64 else 0.0) for m in gd}) if gd else {}
            base = {m: g for m, q in Q.items() if (g := R37.g_mk4(P, key, m, q)) is not None}
            none = {}
            for m, q in Q.items():
                mo = P["mo"].get((key, m))
                if mo is not None and m in base:
                    s = q @ F.normalize(mo, dim=0); none[m] = (s - s.min()) / (s.max() - s.min()).clamp_min(1e-12)
            G = {"u-": None, "none": lr(none), "ctx": lr(gates(key, Q, ALT["ctx4"])), "K1": lr(gates(key, Q, ALT["neg1"])),
                 "K2": lr(gates(key, Q, ALT["neg2"])), "ours": lr(base), "each": base,
                 "all": G36.consensus(base, {m: 1.0 for m in base}) if base else {},
                 "hi": G36.consensus(base, {m: (1.0 if res[m] == 64 else 0.0) for m in base}) if base else {},
                 "med": J41.cons(base, "D")[0] if base else {}, "trim": J41.cons(base, "T")[0] if base else {}}
            S = torch.stack([R.make_seed(rec, w_u, None if G[s] is None else R37.powered(G[s], Q, 1.0)).float().reshape(-1) for s in SEEDS])
            S = D66.mmb(S); Gr = D66.graph([rec.pair_qk[m] for m in UP]); _, R2 = D66.d1_r2(Gr, S); del Gr
            maps = {"seed": S, "R2": R2}
            if not checked:
                f66 = Path("/home/shafa/sg_comp/jc_d166") / f"cap_real_{a.set}" / f"{x['id']}.npz"
                if f66.exists():
                    z = np.load(f66); n66 = [str(n) for n in z["names"]]
                    for p in PROPS:
                        d = np.abs(z["maps"][n66.index(f"uL|{p}")].astype(np.float32).reshape(-1) - maps[p][SEEDS.index("ours")].cpu().numpy()).max()
                        print(f"check {x['id']} ours|{p} vs run 66 uL: max |diff| {d:.1e}", flush=True)
                checked = True
            arr = np.stack([maps[p][i].float().cpu().numpy().reshape(64, 64) for i in range(len(SEEDS)) for p in PROPS])
            assert np.isfinite(arr).all()
            tmp = o.with_name(o.stem + ".tmp.npz")
            np.savez(tmp, maps=arr.astype(np.float16), names=np.array([f"{s}|{p}" for s in SEEDS for p in PROPS]), cls=x["cls"],
                     miss=len(Q) - len(base), area=float(x["area"]))
            os.replace(tmp, o)
            print(f"[d173:{a.set}] {x['id']} {x['cls']} {time.perf_counter() - t0:.1f}s", flush=True)
            rec.clear(); torch.cuda.empty_cache()


# ---------------------------------------------------------------- report
ROWS = [("Negative type", "none (object profile only)", "none"), ("Negative type", "context of reference photos", "ctx"),
        ("Negative type", "false activations (ours)", "ours"),
        ("Centroids", "1", "K1"), ("Centroids", "2", "K2"), ("Centroids", "4 (ours)", "ours"),
        ("Modules", "each module separately", "each"), ("Modules", "consensus, all modules", "all"),
        ("Modules", "consensus, 64x64 only", "hi"), ("Modules", "consensus, below 64x64 (ours)", "ours"),
        ("Combination", "mean (ours)", "ours"), ("Combination", "median", "med"), ("Combination", "trimmed mean", "trim"),
        ("Reference", "no gate", "u-")]


def report(a):
    import jc_score44 as S44
    from jc_ladder70 import Set
    T55 = S44.T55; at = lambda v: v[T55] if v.ndim == 2 else v
    cols = []
    for s, nm, sub in (("voc", "VOC val", None), ("coco", "COCO, VOC classes", True), ("coco", "COCO, other 60", False)):
        Z = [np.load(f) for f in sorted((W / f"scores_real_{s}").glob("*.npz")) if ".tmp" not in f.name]
        if sub is not None:
            Z = [z for z in Z if (str(z["cls"]) in VOC20) == sub]
        if not Z: continue
        S = Set(np.array([str(z["cls"]) for z in Z]), np.array([str(z["img"]) for z in Z]), a.boot)
        get = lambda k, Z=Z: np.stack([at(z[k]) for z in Z]) if k in Z[0].files else None
        cols.append((nm, S, get, len(Z)))
    L = ["# Run 73: paper 2 gate-design table (`PLAN.md`)\n",
         f"Class-macro mIoU at 0.55 after the method's propagation (walk + two re-seeding rounds) and edge-aware filter; "
         f"paired photo bootstrap ({a.boot}); one capture per item. " + "; ".join(f"{c[0]}: {c[3]} items" for c in cols) + ".\n",
         "## 1. mIoU (method read-out: R2 + filter)\n", "| Factor | Setting | " + " | ".join(c[0] for c in cols) + " |", "|---|---|" + "---:|" * len(cols)]
    for f, lab, s in ROWS:
        L.append(f"| {f} | {lab} | " + " | ".join(f"{S.miou(get(f'{s}|R2|g')):.3f}" for _, S, get, _ in cols) + " |")
    L += ["\n## 2. Setting − ours [95%] (R2 + filter)\n", "| Factor | Setting | " + " | ".join(c[0] for c in cols) + " |", "|---|---|" + "---|" * len(cols)]
    for f, lab, s in ROWS:
        if s == "ours": continue
        L.append(f"| {f} | {lab} | " + " | ".join("{:+.3f} [{:+.3f}, {:+.3f}]".format(*S.delta(get(f"{s}|R2|g"), get("ours|R2|g")))
                                                   for _, S, get, _ in cols) + " |")
    L += ["\n## 3. Same contrasts without the filter (R2 raw)\n", "| Factor | Setting | " + " | ".join(c[0] for c in cols) + " |", "|---|---|" + "---|" * len(cols)]
    for f, lab, s in ROWS:
        if s == "ours": continue
        L.append(f"| {f} | {lab} | " + " | ".join("{:+.3f} [{:+.3f}, {:+.3f}]".format(*S.delta(get(f"{s}|R2|raw"), get("ours|R2|raw")))
                                                   for _, S, get, _ in cols) + " |")
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"result{a.tag}.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("ctx-dump"); p.add_argument("--shard", type=int, default=0); p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--limit", type=int, default=0)
    p = sp.add_parser("refit"); p.add_argument("--workers", type=int, default=16)
    p = sp.add_parser("capture-real"); p.add_argument("--set", required=True, choices=["voc", "coco"])
    p.add_argument("--shard", type=int, default=0); p.add_argument("--num-shards", type=int, default=1); p.add_argument("--limit", type=int, default=0)
    p = sp.add_parser("report"); p.add_argument("--boot", type=int, default=2000); p.add_argument("--tag", default="")
    a = ap.parse_args(); {"ctx-dump": ctx_dump, "refit": refit, "capture-real": capture_real, "report": report}[a.cmd](a)
