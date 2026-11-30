#!/usr/bin/env python3
"""Run 74 (paper 2 reference-photo table, descriptive): gate by number of reference photos, one capture per COCO item.

capture-real    COCO val2017 (run 66 items, one t = 100 pass), seeds (uniform module weights, gamma 1):
  u-    no gate
  M20   per-module gate (MK4), 20 reference photos
  L5    low-resolution consensus (MK4-LR), 5 reference photos
  L20   low-resolution consensus, 20 reference photos   (= paper 2's method)
  L100  low-resolution consensus, 100 reference photos
  Profiles: run 42 fit sizes 5 / 20 / 100 (nested prefixes); negatives are the same at every size (run 42).
  Each seed -> R2 (walk + two re-seeding rounds; run 66 code). Scoring: run 66's jc_d166.score with
  D166_WORK=<W> D166_GUIDED=R2 D166_CRF= (raw and filter).
report
"""
from __future__ import annotations

import argparse, json, math, os, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("D166_WORK", "/home/shafa/sg_comp/jc_d174")
import jc_d166 as D66  # noqa: E402

W = D66.W
OUT = ROOT / "runs/74_reference_photos"
UP = D66.UP
SEEDS = ("u-", "M20", "L5", "L20", "L100")
PROPS = ("seed", "R2")
VOC20 = {"aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow", "dining table", "dog", "horse",
         "motorbike", "person", "potted plant", "sheep", "sofa", "train", "tv"}


def capture_real(a):
    import torch
    from PIL import Image
    import jc_ours44 as O44
    from jc_real44 import WORK as W44
    R, R37, G36, M, DEV = O44.R, O44.R37, O44.G36, O44.M, O44.DEV
    pipe, rec = R.load(); Wm = R.word_map()
    FIT = torch.load(O44.O.WORK / "fit.pt", weights_only=False)["fit"]
    P = {s: M.to_dev({"mo": dict(FIT[s]["mo"]), "neg": dict(FIT[s]["neg"])}) for s in ("5", "20", "100")}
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
            base = {s: {m: g for m, q in Q.items() if (g := R37.g_mk4(P[s], key, m, q)) is not None} for s in P}
            G = {"u-": None, "M20": base["20"], "L5": lr(base["5"]), "L20": lr(base["20"]), "L100": lr(base["100"])}
            S = torch.stack([R.make_seed(rec, w_u, None if G[s] is None else R37.powered(G[s], Q, 1.0)).float().reshape(-1) for s in SEEDS])
            S = D66.mmb(S); Gr = D66.graph([rec.pair_qk[m] for m in UP]); _, R2 = D66.d1_r2(Gr, S); del Gr
            maps = {"seed": S, "R2": R2}
            if not checked:
                f66 = Path("/home/shafa/sg_comp/jc_d166") / f"cap_real_{a.set}" / f"{x['id']}.npz"
                if f66.exists():
                    z = np.load(f66); n66 = [str(n) for n in z["names"]]
                    for p in PROPS:
                        d = np.abs(z["maps"][n66.index(f"uL|{p}")].astype(np.float32).reshape(-1) - maps[p][SEEDS.index("L20")].cpu().numpy()).max()
                        print(f"check {x['id']} L20|{p} vs run 66 uL: max |diff| {d:.1e}", flush=True)
                checked = True
            arr = np.stack([maps[p][i].float().cpu().numpy().reshape(64, 64) for i in range(len(SEEDS)) for p in PROPS])
            assert np.isfinite(arr).all()
            tmp = o.with_name(o.stem + ".tmp.npz")
            np.savez(tmp, maps=arr.astype(np.float16), names=np.array([f"{s}|{p}" for s in SEEDS for p in PROPS]), cls=x["cls"],
                     miss=len(Q) - len(base["20"]), area=float(x["area"]))
            os.replace(tmp, o)
            print(f"[d174:{a.set}] {x['id']} {x['cls']} {time.perf_counter() - t0:.1f}s", flush=True)
            rec.clear(); torch.cuda.empty_cache()


ROWS = [("None", "u-"), ("Per-module gate, 20 photos", "M20"), ("Low-res. consensus, 5 photos", "L5"),
        ("Low-res. consensus, 20 photos (method)", "L20"), ("Low-res. consensus, 100 photos", "L100")]
CONTRASTS = [("per-module, 20 − none", "M20", "u-"), ("consensus, 5 − none", "L5", "u-"), ("consensus, 20 − none", "L20", "u-"),
             ("consensus, 100 − none", "L100", "u-"), ("consensus, 5 − 20", "L5", "L20"), ("consensus, 100 − 20", "L100", "L20"),
             ("consensus, 20 − per-module, 20", "L20", "M20")]


def report(a):
    import torch
    import jc_score44 as S44, jc_ov42 as O
    from jc_ladder70 import Set
    T55 = S44.T55; at = lambda v: v[T55] if v.ndim == 2 else v
    Z0 = [np.load(f) for f in sorted((W / "scores_real_coco").glob("*.npz")) if ".tmp" not in f.name]
    cols = []
    for nm, sub in (("COCO, VOC classes", True), ("COCO, other 60", False)):
        Z = [z for z in Z0 if (str(z["cls"]) in VOC20) == sub]
        if not Z: continue
        S = Set(np.array([str(z["cls"]) for z in Z]), np.array([str(z["img"]) for z in Z]), a.boot)
        get = lambda k, Z=Z: np.stack([at(z[k]) for z in Z])
        cols.append((nm, S, get, len(Z)))
    npos = torch.load(O.WORK / "fit.pt", weights_only=False)["npos"]
    L = ["# Run 74: paper 2 reference-photo table (`PLAN.md`)\n",
         f"Class-macro mIoU at 0.55; paired photo bootstrap ({a.boot}); one capture per item. "
         + "; ".join(f"{c[0]}: {c[3]} items" for c in cols) + ".\n",
         f"Reference photos available per class (run 42 `npos`): {npos}\n"]
    for rd, tag in (("g", "R2 + filter (method read-out)"), ("raw", "R2 raw")):
        L += [f"## mIoU, {tag}\n", "| Gate | " + " | ".join(c[0] for c in cols) + " |", "|---|" + "---:|" * len(cols)]
        for lab, s in ROWS:
            L.append(f"| {lab} | " + " | ".join(f"{S.miou(get(f'{s}|R2|{rd}')):.3f}" for _, S, get, _ in cols) + " |")
        L += [f"\n## Differences [95%], {tag}\n", "| | " + " | ".join(c[0] for c in cols) + " |", "|---|" + "---|" * len(cols)]
        for lab, s1, s0 in CONTRASTS:
            L.append(f"| {lab} | " + " | ".join("{:+.3f} [{:+.3f}, {:+.3f}]".format(*S.delta(get(f"{s1}|R2|{rd}"), get(f"{s0}|R2|{rd}")))
                                                for _, S, get, _ in cols) + " |")
        L.append("")
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"result{a.tag}.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("capture-real"); p.add_argument("--set", default="coco", choices=["coco"])
    p.add_argument("--shard", type=int, default=0); p.add_argument("--num-shards", type=int, default=1); p.add_argument("--limit", type=int, default=0)
    p = sp.add_parser("report"); p.add_argument("--boot", type=int, default=2000); p.add_argument("--tag", default="")
    a = ap.parse_args(); {"capture-real": capture_real, "report": report}[a.cmd](a)
