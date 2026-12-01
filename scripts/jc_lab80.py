#!/usr/bin/env python3
"""Run 80 (runs/80_seedgate_sd15_sd21/PLAN.md; env trdp): the seed-level gate placement of run 79, on SD 1.5 and SD 2.1-base.

capture (GPU) --bb sd15|sd21 --set voc|coco [--shard k --num-shards n] [--limit n] -> <W>/<bb>/cap_real_<set>/ (run 75's format)
   u-|seed,   u-|R2   : no gate
   ours|seed, ours|R2 : the gate on every module before averaging (SD 1.5 = paper method, run 73 'ours'; SD 2.1 = run 76 C-low)
   sl|seed,   sl|R2   : the same consensus gate applied once to the min-maxed seed: mm(mm(seed) x consensus)  (run 79's placement)
score: run 66's scorer with D166_WORK=<W>/<bb> D166_GUIDED=R2 D166_CRF= ; report (CPU) -> runs/80_seedgate_sd15_sd21/result.md
"""
from __future__ import annotations

import argparse, json, math, os, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

W = Path(os.environ.get("LAB80_WORK", "/home/shafa/sg_comp/jc_lab80"))
OUT = ROOT / "runs/80_seedgate_sd15_sd21"
ARMS = ("u-", "ours", "sl")
NAMES = [f"{s}|{p}" for s in ARMS for p in ("seed", "R2")]


def _mm(s):
    return (s - s.min()) / (s.max() - s.min()).clamp_min(1e-12)


def _cb(gd, mods, size):
    """mean of the gates of `mods`, each bilinear to size x size (the consensus before it is resized back to each module)."""
    import torch.nn.functional as F
    u = [F.interpolate(gd[m].float().view(1, 1, math.isqrt(gd[m].numel()), -1), size=(size, size), mode="bilinear", align_corners=False)[0, 0]
         for m in mods]
    return (sum(u) / len(u)).clamp(0, 1)


def capture(a):
    import torch
    import torch.nn.functional as F
    from PIL import Image
    import jc_ours44 as O44, jc_d166 as D66
    from jc_real44 import WORK as W44
    R, R37, G36, M = O44.R, O44.R37, O44.G36, O44.M
    X = [x for x in json.loads((W44 / "items.json").read_text())[a.set] if x["primary"]][a.shard::a.num_shards]
    X = X[:a.limit] if a.limit else X
    out = W / a.bb / f"cap_real_{a.set}"; out.mkdir(parents=True, exist_ok=True); first = True
    Wm = R.word_map()
    if a.bb == "sd15":                                           # = jc_d173.capture_real, arms u- and ours
        pipe, rec = R.load(); UP = D66.UP
        P42 = torch.load(O44.O.WORK / "fit.pt", weights_only=False)["fit"]["20"]
        P = M.to_dev({"mo": dict(P42["mo"]), "neg": dict(P42["neg"])})
        w_u = torch.full((len(R.CA_IDX),), 1 / len(R.CA_IDX), device=O44.DEV)
    else:                                                        # = jc_lab76.captureB for sd21 with its chosen arm C-low
        import jc_lab76 as L76
        cf, fn, gn, t, px = L76.chosen("sd21"); pipe, rec, graphs = L76.load("sd21")
        F20 = torch.load(L76.fit_path("sd21")[0], weights_only=False)["fit"]["20"]
        P = M.to_dev({"mo": dict(F20["mo"]), "neg": dict(F20["neg"])}); gm = L76.gate_modules("sd21", rec)
        assert json.loads((L76.W / "choiceB.json").read_text())["sd21"] == "C-low"
    for x in X:
        o = out / f"{x['id']}.npz"
        if o.exists():
            continue
        t0 = time.perf_counter(); key, word = O44.keyword(a.set, x["cls"], Wm); prompt = f"A photograph of a {word}"
        img = np.asarray(Image.open(O44.COCO / x["path"] if a.set == "coco" else ROOT / x["path"]).convert("RGB"))
        with torch.no_grad():
            if a.bb == "sd15":
                R.one_pass(pipe, rec, img, prompt, word)
                Q = R.qbar(rec); res = {m: math.isqrt(q.shape[0]) for m, q in Q.items()}
                base = {m: g for m, q in Q.items() if (g := R37.g_mk4(P, key, m, q)) is not None}
                low = [m for m in base if res[m] < 64]
                gp = G36.consensus(base, {m: (1.0 if res[m] < 64 else 0.0) for m in base}) if base else {}
                su = R.make_seed(rec, w_u, None).float()
                sp = R.make_seed(rec, w_u, R37.powered(gp, Q, 1.0)).float()
                cb = _cb(base, low or list(base), 64) if base else None
                S = D66.mmb(torch.stack([su.reshape(-1), sp.reshape(-1), (su if cb is None else _mm(_mm(su) * cb)).reshape(-1)]))
                Gr = D66.graph([rec.pair_qk[m] for m in UP]); g = 64
            else:
                L76.one_pass("sd21", pipe, rec, img, prompt, word, t, px)
                side = {m: math.isqrt(rec.ca[m].numel()) for m in rec.ca_order}; top = max(side.values())
                ms = L76.families("sd21", side)[fn]; g = math.isqrt(rec.pair_qk[graphs[gn][0]][0].shape[1])
                Q = {m: F.normalize(rec.q[m].permute(1, 0, 2).reshape(rec.q[m].shape[1], -1), dim=-1) for m in gm}
                base = {m: gg for m, q in Q.items() if (gg := R37.g_mk4(P, key, m, q)) is not None}
                low = [m for m in base if side[m] < top]
                Gp = L76.consensus(base, low or list(base), {m: side[m] for m in ms}, top) if base else None
                S = []
                for G in (None, Gp):
                    s = 0
                    for m in ms:
                        v = rec.ca[m].float() * (1 if G is None else G[m])
                        s = s + F.interpolate(v.reshape(1, 1, side[m], side[m]), size=(g, g), mode="bilinear", align_corners=False)[0, 0]
                    S.append(_mm((s / len(ms)).reshape(-1)))
                cb = _cb(base, low or list(base), top) if base else None
                if cb is not None and top != g:
                    cb = F.interpolate(cb[None, None], size=(g, g), mode="bilinear", align_corners=False)[0, 0].clamp(0, 1)
                S.append(S[0] if cb is None else _mm(S[0] * cb.reshape(-1)))
                S = torch.stack(S); Gr = D66.graph([rec.pair_qk[m] for m in graphs[gn]])
            _, R2 = D66.d1_r2(Gr, S); del Gr
        if first:
            print(f"[lab80:{a.bb}:{a.set}] gates {len(base)} modules, consensus over {len(low)} low; grid {g}", flush=True); first = False
        to64 = (lambda v: v.reshape(64, 64)) if g == 64 else (
            lambda v: F.interpolate(v.float().reshape(1, 1, g, g), size=(64, 64), mode="bilinear", align_corners=False)[0, 0])
        arr = np.stack([to64(v[i]).float().cpu().numpy() for i in range(3) for v in (S, R2)]); assert np.isfinite(arr).all()
        tmp = o.with_name(o.stem + ".tmp.npz")
        np.savez(tmp, maps=arr.astype(np.float16), names=np.array(NAMES), cls=x["cls"], miss=int(len(base) == 0), nlow=len(low),
                 area=float(x["area"]))
        os.replace(tmp, o); rec.clear(); torch.cuda.empty_cache()
        print(f"[lab80:{a.bb}:{a.set}] {x['id']} {x['cls']} {time.perf_counter() - t0:.1f}s", flush=True)


def report(a):
    import jc_score44 as S44
    from jc_ladder70 import Set
    T55 = S44.T55; at = lambda v: v[T55] if v.ndim == 2 else v
    VOC20 = {"aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow", "dining table", "dog", "horse",
             "motorbike", "person", "potted plant", "sheep", "sofa", "train", "tv"}
    cols = [("VOC val", "voc", None), ("COCO, 20 VOC classes", "coco", True), ("COCO, 60 other classes", "coco", False)]
    W79, W77 = Path("/home/shafa/sg_comp/jc_lab79"), Path("/home/shafa/sg_comp/jc_lab77/final")
    # (backbone, {arm label: (dir, name)})  -- SDXL from runs 77 / 79 (separate captures, same pass; shown for reference)
    src = [("SD 1.5", {"none": (W / "sd15", "u-"), "per module": (W / "sd15", "ours"), "seed-level": (W / "sd15", "sl")}),
           ("SD 2.1-base", {"none": (W / "sd21", "u-"), "per module": (W / "sd21", "ours"), "seed-level": (W / "sd21", "sl")}),
           ("SDXL (runs 77, 79)", {"none": (W79, "u-"), "per module": (W77, "ours"), "seed-level": (W79, "ours")})]

    def load(d, s, sub):
        f = sorted((d / f"scores_real_{s}").glob("*.npz")) if (d / f"scores_real_{s}").exists() else []
        Z = [np.load(x) for x in f if ".tmp" not in x.name]
        return {str(z["img"]) + "|" + str(z["cls"]): z for z in Z if sub is None or (str(z["cls"]) in VOC20) == sub}

    L = ["# Run 80: seed-level gate on SD 1.5 and SD 2.1-base (`PLAN.md`)\n",
         "Class-macro mIoU at 0.55 with the edge-aware filter (run 66's scorer); differences by paired photo bootstrap (2,000).\n",
         "## 1. mIoU\n", "| Backbone | Gate | " + " | ".join(c[0] for c in cols) + " |", "|---|---|" + "---:|" * 3]
    D = ["\n## 2. Differences [95%]\n", "| Backbone | Difference | " + " | ".join(c[0] for c in cols) + " |", "|---|---|" + "---|" * 3]
    for nm, arms in src:
        res = {lab: {} for lab in arms}; dif = {k: {} for k in ("per module − none", "seed-level − none", "seed-level − per module")}
        for cn, s, sub in cols:
            Zs = {lab: load(d, s, sub) for lab, (d, _) in arms.items()}
            keys = sorted(set.intersection(*(set(z) for z in Zs.values())))
            if not keys:
                for lab in arms: res[lab][cn] = None
                for k in dif: dif[k][cn] = None
                continue
            z0 = Zs["none"]; Sb = Set(np.array([str(z0[k]["cls"]) for k in keys]), np.array([str(z0[k]["img"]) for k in keys]), a.boot)
            v = {lab: np.stack([at(Zs[lab][k][f"{arms[lab][1]}|R2|g"]) for k in keys]) for lab in arms}
            for lab in arms: res[lab][cn] = Sb.miou(v[lab])
            dif["per module − none"][cn] = Sb.delta(v["per module"], v["none"])
            dif["seed-level − none"][cn] = Sb.delta(v["seed-level"], v["none"])
            dif["seed-level − per module"][cn] = Sb.delta(v["seed-level"], v["per module"])
        f = lambda x: "--" if x is None else f"{x:.3f}"
        for i, lab in enumerate(arms):
            L.append(f"| {nm if i == 0 else ''} | {lab} | " + " | ".join(f(x) for x in res[lab].values()) + " |")
        for i, (k, cells) in enumerate(dif.items()):
            D.append(f"| {nm if i == 0 else ''} | {k} | " + " | ".join("--" if c is None else "{:+.3f} [{:+.3f}, {:+.3f}]".format(*c) for c in cells.values()) + " |")
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"result{a.tag}.md").write_text("\n".join(L + D) + "\n"); print("\n".join(L + D))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("capture"); p.add_argument("--bb", required=True, choices=["sd15", "sd21"])
    p.add_argument("--set", required=True, choices=["voc", "coco"])
    p.add_argument("--shard", type=int, default=0); p.add_argument("--num-shards", type=int, default=1); p.add_argument("--limit", type=int, default=0)
    p = sp.add_parser("report"); p.add_argument("--boot", type=int, default=2000); p.add_argument("--tag", default="")
    a = ap.parse_args()
    {"capture": capture, "report": report}[a.cmd](a)
