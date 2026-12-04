#!/usr/bin/env python3
"""Run 83 (runs/83_centroids/PLAN.md; env trdp): sensitivity of the gate to the number of negative centroids K.

refit (CPU)    run 42's false-activation pools (jc_ov42 dumps, the same pools as the method) re-clustered with run 42's
               M.cluster at K = 3, 6, 8, 12, 16 (torch.manual_seed(0), as run 73's refit). K = 1, 2 come from run 73's
               fit73.pt; K = 4 is run 42's fit (the method).                       -> <W>/fit83.pt
capture-real   VOC val / COCO val2017 (run 66 items, one t = 100 pass): seeds u- (no gate) and K1 ... K16
               (uniform module weights, gamma 1, false-activation gate with K centroids, low-resolution consensus mean,
               exactly run 73's 'K1'/'K2'/'ours' rows); each -> R2 (run 66 code).     -> <W>/cap_real_<set>/<id>.npz
score          run 66's scorer: D166_WORK=<W> D166_GUIDED=R2 D166_CRF=
report         -> runs/83_centroids/result{tag}.md
"""
from __future__ import annotations

import argparse, json, math, os, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("D166_WORK", "/home/shafa/sg_comp/jc_d183")
import jc_d166 as D66  # noqa: E402

W = D66.W
W73 = Path("/home/shafa/sg_comp/jc_d173")
OUT = ROOT / "runs/83_centroids"
UP = D66.UP
KS = (1, 2, 3, 4, 6, 8, 12, 16)
NEW = (3, 6, 8, 12, 16)
SEEDS = ("u-",) + tuple(f"K{k}" for k in KS)
PROPS = ("seed", "R2")
VOC20 = {"aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow", "dining table", "dog", "horse",
         "motorbike", "person", "potted plant", "sheep", "sofa", "train", "tv"}


def refit(a):
    import torch
    import torch.nn.functional as F
    import jc_ov42 as O
    M = O.M; torch.manual_seed(0); torch.set_num_threads(a.workers)
    fs = sorted(f for f in (O.WORK / "dump").glob("p*.npz") if ".tmp" not in f.name)
    fs = fs[:a.limit] if a.limit else fs
    mods = [str(x) for x in np.load(fs[0])["modules"]]
    neg = defaultdict(list)
    for f in fs:
        z = np.load(f)
        for k in z.files:
            if k.startswith("n_"):
                _, mi, wk = k.split("_"); neg[(O.CLS80[int(wk)], int(mi))].append(torch.from_numpy(z[k].astype(np.float32)))
    out = {f"neg{K}": {} for K in NEW}; out["n_neg"] = {}; out["kept"] = {K: [] for K in NEW}; out["modules"] = mods
    for (c, mi), parts in sorted(neg.items()):
        X = F.normalize(torch.cat(parts), dim=1); out["n_neg"][(c, mods[mi])] = int(X.shape[0])
        for K in NEW:
            C = M.cluster(X, K)[0]; out[f"neg{K}"][(c, mods[mi])] = C; out["kept"][K].append(int(C.shape[0]))
    tag = "_smoke" if a.limit else ""
    torch.save(out, W / f"fit83{tag}.pt")
    print(f"refit: {len(out['n_neg'])} (class, module) pools from {len(fs)} dumps; pool size min {min(out['n_neg'].values())} "
          f"max {max(out['n_neg'].values())}", flush=True)
    for K in NEW:
        k = np.array(out["kept"][K]); print(f"  K = {K}: centroids kept mean {k.mean():.2f}, min {k.min()}, max {k.max()}, "
                                            f"pools with all {K}: {np.mean(k == K):.2f}", flush=True)


def capture_real(a):
    import torch
    from PIL import Image
    import jc_ours44 as O44
    from jc_real44 import WORK as W44
    R, R37, G36, M, DEV = O44.R, O44.R37, O44.G36, O44.M, O44.DEV
    pipe, rec = R.load(); Wm = R.word_map()
    P42 = torch.load(O44.O.WORK / "fit.pt", weights_only=False)["fit"]["20"]
    P = M.to_dev({"mo": dict(P42["mo"]), "neg": dict(P42["neg"])})
    F73 = torch.load(W73 / "fit73.pt", weights_only=False)
    F83 = torch.load(W / f"fit83{a.fit_tag}.pt", weights_only=False)
    ALT = {1: F73["neg1"], 2: F73["neg2"], **{K: F83[f"neg{K}"] for K in NEW}}
    ALT = {K: {kk: v.to(DEV) for kk, v in d.items()} for K, d in ALT.items()}
    it = [x for x in json.loads((W44 / "items.json").read_text())[a.set] if x["primary"]][a.shard::a.num_shards]
    it = it[:a.limit] if a.limit else it
    out = W / f"cap_real_{a.set}"; out.mkdir(parents=True, exist_ok=True); checked = False
    w_u = torch.full((len(R.CA_IDX),), 1 / len(R.CA_IDX), device=DEV)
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
            G = {"u-": None, "K4": lr(base)}
            for K, C in ALT.items():
                G[f"K{K}"] = lr({m: g for m, q in Q.items() if (P["mo"].get((key, m)) is not None and C.get((key, m)) is not None
                                                                and (g := M.g_multi(q, P["mo"][(key, m)], C[(key, m)])) is not None)})
            S = torch.stack([R.make_seed(rec, w_u, None if G[s] is None else R37.powered(G[s], Q, 1.0)).float().reshape(-1) for s in SEEDS])
            S = D66.mmb(S); Gr = D66.graph([rec.pair_qk[m] for m in UP]); _, R2 = D66.d1_r2(Gr, S); del Gr
            maps = {"seed": S, "R2": R2}
            if not checked:                                       # K4 = run 73's 'ours' on the same item (same code path)
                f73 = W73 / f"cap_real_{a.set}" / f"{x['id']}.npz"
                if f73.exists():
                    z = np.load(f73); n73 = [str(n) for n in z["names"]]
                    for p in PROPS:
                        for s73, s83 in (("ours", "K4"), ("K1", "K1"), ("K2", "K2"), ("u-", "u-")):
                            d = np.abs(z["maps"][n73.index(f"{s73}|{p}")].astype(np.float32).reshape(-1) - maps[p][SEEDS.index(s83)].cpu().numpy()).max()
                            print(f"check {x['id']} {s83}|{p} vs run 73 {s73}: max |diff| {d:.1e}", flush=True)
                checked = True
            arr = np.stack([maps[p][i].float().cpu().numpy().reshape(64, 64) for i in range(len(SEEDS)) for p in PROPS])
            assert np.isfinite(arr).all()
            tmp = o.with_name(o.stem + ".tmp.npz")
            np.savez(tmp, maps=arr.astype(np.float16), names=np.array([f"{s}|{p}" for s in SEEDS for p in PROPS]), cls=x["cls"],
                     miss=len(Q) - len(base), area=float(x["area"]))
            os.replace(tmp, o)
            print(f"[d183:{a.set}] {x['id']} {x['cls']} {time.perf_counter() - t0:.1f}s", flush=True)
            rec.clear(); torch.cuda.empty_cache()


def report(a):
    import torch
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
        get = lambda k, Z=Z: np.stack([at(z[k]) for z in Z])
        cols.append((nm, S, get, len(Z)))
    L = ["# Run 83: number of negative centroids (`PLAN.md`)\n",
         f"Class-macro mIoU at 0.55 after the method's propagation (R2) and edge-aware filter; paired photo bootstrap ({a.boot}); "
         "one capture per item. " + "; ".join(f"{c[0]}: {c[3]} items" for c in cols) + ".\n",
         "## 1. mIoU (method read-out: R2 + filter)\n", "| Centroids K | " + " | ".join(c[0] for c in cols) + " |", "|---|" + "---:|" * len(cols)]
    lab = lambda s: "no gate" if s == "u-" else (f"{s[1:]} (method)" if s == "K4" else s[1:])
    for s in SEEDS:
        L.append(f"| {lab(s)} | " + " | ".join(f"{S.miou(get(f'{s}|R2|g')):.3f}" for _, S, get, _ in cols) + " |")
    for title, ro in (("2. K − method (K = 4) [95%], R2 + filter", "R2|g"), ("3. Same contrasts without the filter (R2 raw)", "R2|raw")):
        L += [f"\n## {title}\n", "| Centroids K | " + " | ".join(c[0] for c in cols) + " |", "|---|" + "---|" * len(cols)]
        for s in SEEDS:
            if s == "K4": continue
            L.append(f"| {lab(s)} | " + " | ".join("{:+.3f} [{:+.3f}, {:+.3f}]".format(*S.delta(get(f"{s}|{ro}"), get(f"K4|{ro}")))
                                                    for _, S, get, _ in cols) + " |")
    F83 = torch.load(W / "fit83.pt", weights_only=False) if (W / "fit83.pt").exists() else None
    if F83 is not None:
        L += ["\n## 4. Centroids actually kept by run 42's clustering (small clusters are dropped)\n", "| K | mean kept | min | max | pools with all K |", "|---|---:|---:|---:|---:|"]
        for K in NEW:
            k = np.array(F83["kept"][K]); L.append(f"| {K} | {k.mean():.2f} | {k.min()} | {k.max()} | {np.mean(k == K):.2f} |")
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"result{a.tag}.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("refit"); p.add_argument("--workers", type=int, default=16); p.add_argument("--limit", type=int, default=0)
    p = sp.add_parser("capture-real"); p.add_argument("--set", required=True, choices=["voc", "coco"])
    p.add_argument("--shard", type=int, default=0); p.add_argument("--num-shards", type=int, default=1); p.add_argument("--limit", type=int, default=0)
    p.add_argument("--fit-tag", default="")
    p = sp.add_parser("report"); p.add_argument("--boot", type=int, default=2000); p.add_argument("--tag", default="")
    a = ap.parse_args(); {"refit": refit, "capture-real": capture_real, "report": report}[a.cmd](a)
