#!/usr/bin/env python3
"""Run 84 (runs/84_gate_gap/PLAN.md; env trdp): why the gate adds more on the 20 VOC classes than on the other 60.

capture-real   VOC val / COCO val2017 (run 66 items, one t = 100 pass, the method's words and profiles):
               u-  ungated seed;  uL  the method's gated seed (low-resolution consensus, gamma 1);
               or  ORACLE: the ungated seed x the ground-truth object fraction per 64 x 64 cell, dilated by one cell
                   (diagnostic only; reads the ground truth, never a method);
               each -> R2 (run 66 code). Also saved: G64, the consensus gate at 64 x 64.  -> <W>/cap_real_<set>/<id>.npz
score          run 66's scorer: D166_WORK=<W> D166_GUIDED=R2 D166_CRF=
analyze (CPU)  per-item diagnostics against the ground truth at 64 x 64            -> <W>/diag_<set>.npz
report         -> runs/84_gate_gap/result{tag}.md
"""
from __future__ import annotations

import argparse, json, math, os, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("D166_WORK", "/home/shafa/sg_comp/jc_d184")
import jc_d166 as D66  # noqa: E402

W = D66.W
OUT = ROOT / "runs/84_gate_gap"
UP = D66.UP
SEEDS = ("u-", "uL", "or")
PROPS = ("seed", "R2")
VOC20 = {"aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow", "dining table", "dog", "horse",
         "motorbike", "person", "potted plant", "sheep", "sofa", "train", "tv"}


def frac64(mask):
    """boolean H x W -> fraction of each of 64 x 64 cells covered (area resize)."""
    import torch
    import torch.nn.functional as F
    return F.adaptive_avg_pool2d(torch.from_numpy(mask.astype(np.float32))[None, None], 64)[0, 0].numpy()


def capture_real(a):
    import torch
    import torch.nn.functional as F
    from PIL import Image
    import jc_ours44 as O44, jc_score44 as S44
    from jc_real44 import WORK as W44
    R, R37, G36, M, DEV = O44.R, O44.R37, O44.G36, O44.M, O44.DEV
    pipe, rec = R.load(); Wm = R.word_map()
    P42 = torch.load(O44.O.WORK / "fit.pt", weights_only=False)["fit"]["20"]
    P = M.to_dev({"mo": dict(P42["mo"]), "neg": dict(P42["neg"])})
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
            base = {m: g for m, q in Q.items() if (g := R37.g_mk4(P, key, m, q)) is not None}
            L = G36.consensus(base, {m: (1.0 if res[m] < 64 else 0.0) for m in base}) if base else {}
            m64 = [m for m in L if res[m] == 64]
            G64 = L[m64[0]].reshape(64, 64).float() if m64 else torch.ones(64, 64, device=DEV)
            truth, valid, _ = S44.truth_of(a.set, x)                                   # oracle arm only
            orc = torch.from_numpy(frac64(truth)).to(DEV)
            orc = F.max_pool2d(orc[None, None], 3, stride=1, padding=1)[0, 0].clamp(0, 1)
            su = R.make_seed(rec, w_u, None).float(); sl = R.make_seed(rec, w_u, R37.powered(L, Q, 1.0)).float()
            S = D66.mmb(torch.stack([su.reshape(-1), sl.reshape(-1), (su * orc).reshape(-1)]))
            Gr = D66.graph([rec.pair_qk[m] for m in UP]); _, R2 = D66.d1_r2(Gr, S); del Gr
            maps = {"seed": S, "R2": R2}
            if not checked:
                f66 = Path("/home/shafa/sg_comp/jc_d166") / f"cap_real_{a.set}" / f"{x['id']}.npz"
                if f66.exists():
                    z = np.load(f66); n66 = [str(n) for n in z["names"]]
                    for s in ("u-", "uL"):
                        for p in PROPS:
                            d = np.abs(z["maps"][n66.index(f"{s}|{p}")].astype(np.float32).reshape(-1) - maps[p][SEEDS.index(s)].cpu().numpy()).max()
                            print(f"check {x['id']} {s}|{p} vs run 66: max |diff| {d:.1e}", flush=True)
                checked = True
            arr = np.stack([maps[p][i].float().cpu().numpy().reshape(64, 64) for i in range(len(SEEDS)) for p in PROPS])
            assert np.isfinite(arr).all()
            tmp = o.with_name(o.stem + ".tmp.npz")
            np.savez(tmp, maps=arr.astype(np.float16), names=np.array([f"{s}|{p}" for s in SEEDS for p in PROPS]), cls=x["cls"],
                     g64=G64.cpu().numpy().astype(np.float16), miss=len(Q) - len(base), area=float(x["area"]))
            os.replace(tmp, o)
            print(f"[d184:{a.set}] {x['id']} {x['cls']} {time.perf_counter() - t0:.1f}s", flush=True)
            rec.clear(); torch.cuda.empty_cache()


# ---------------------------------------------------------------- analysis
def _auc(pos, neg):
    """AUROC of pos > neg (ties count half); nan if a side is empty."""
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    v = np.concatenate([pos, neg]); r = np.empty(len(v)); o = np.argsort(v, kind="mergesort"); r[o] = np.arange(1, len(v) + 1)
    _, inv, cnt = np.unique(v, return_inverse=True, return_counts=True); csum = np.cumsum(cnt); avg = csum - (cnt - 1) / 2
    r = avg[inv]
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def _diag_one(job):
    s, x = job
    import jc_score44 as S44
    z = np.load(W / f"cap_real_{s}" / f"{x['id']}.npz"); nm = [str(n) for n in z["names"]]
    truth, valid, other = S44.truth_of(s, x)
    t = frac64(truth); v = frac64(valid); oth = frac64(other)
    obj, bg_oth, bg = t >= 0.5, (t < 0.5) & (oth >= 0.5) & (v >= 0.5), (t < 0.5) & (oth < 0.5) & (v >= 0.5)
    far = bg & (frac64(_dilate(truth, 0.1)) < 0.5)                           # background beyond 10% of the short side
    g = z["g64"].astype(np.float32); d = {"id": x["id"], "cls": x["cls"], "area": float(x["area"]), "img": str(x["img"])}
    d["g_auc"] = _auc(g[obj], g[~obj & (v >= 0.5)]); d["g_auc_far"] = _auc(g[obj], g[far])
    d["g_obj"], d["g_oth"], d["g_bg"] = [float(g[m].mean()) if m.any() else np.nan for m in (obj, bg_oth, bg)]
    for sd in ("u-", "uL"):
        p = z["maps"][nm.index(f"{sd}|seed")].astype(np.float32); p = p / max(p.sum(), 1e-12)
        d[f"{sd}_m_obj"], d[f"{sd}_m_oth"], d[f"{sd}_m_bg"] = float(p[obj].sum()), float(p[bg_oth].sum()), float(p[bg].sum())
        d[f"{sd}_auc"] = _auc(p[obj], p[~obj & (v >= 0.5)])
    return s, d


def _dilate(mask, frac):
    from scipy.ndimage import binary_dilation
    r = max(1, int(round(frac * min(mask.shape))))
    yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
    return binary_dilation(mask, structure=(yy * yy + xx * xx) <= r * r)


def analyze(a):
    from multiprocessing import get_context
    from jc_real44 import WORK as W44
    X = [x for x in json.loads((W44 / "items.json").read_text())[a.set] if x["primary"]]
    jobs = [(a.set, x) for x in X if (W / f"cap_real_{a.set}" / f"{x['id']}.npz").exists()]
    jobs = jobs[:a.limit] if a.limit else jobs
    with get_context("fork").Pool(a.workers) as pool:
        rows = [d for _, d in pool.imap_unordered(_diag_one, jobs, chunksize=8)]
    rows.sort(key=lambda d: d["id"])
    keys = [k for k in rows[0] if k not in ("id", "cls", "img")]
    np.savez(W / f"diag_{a.set}{a.tag}.npz", id=np.array([r["id"] for r in rows]), cls=np.array([r["cls"] for r in rows]),
             img=np.array([r["img"] for r in rows]), **{k: np.array([r[k] for r in rows], float) for k in keys})
    print(f"diagnostics for {len(rows)} items of {a.set}", flush=True)


def profile_stats():
    """per COCO class: object-profile vs negative-centroid geometry in the low-resolution modules (run 42 fit)."""
    import torch
    import torch.nn.functional as F
    import jc_ov42 as O
    fit = torch.load(O.WORK / "fit.pt", weights_only=False)["fit"]["20"]; out = {}
    for (c, m), mo in fit["mo"].items():
        neg = fit["neg"].get((c, m))
        if neg is None or mo is None:
            continue
        C = F.normalize(neg[4].float(), dim=1); u = F.normalize(mo.float(), dim=0)
        out.setdefault(c, {}).setdefault("cos", []).append(float((C @ u).max()))
        out[c].setdefault("ncent", []).append(int(C.shape[0]))
    return {c: {"cos_max": float(np.mean(v["cos"])), "ncent": float(np.mean(v["ncent"]))} for c, v in out.items()}


def report(a):
    import jc_score44 as S44
    from jc_ladder70 import Set
    T55 = S44.T55; at = lambda v: v[T55] if v.ndim == 2 else v
    cols = []
    for s, nm, sub in (("voc", "VOC val", None), ("coco", "COCO, VOC classes", True), ("coco", "COCO, other 60", False)):
        fs = sorted(f for f in (W / f"scores_real_{s}").glob("*.npz") if ".tmp" not in f.name)
        Z = [np.load(f) for f in fs]
        D = dict(np.load(W / f"diag_{s}.npz")) if (W / f"diag_{s}.npz").exists() else None
        sel = [i for i, z in enumerate(Z) if sub is None or (str(z["cls"]) in VOC20) == sub]
        Z = [Z[i] for i in sel]; ids = [fs[i].stem for i in sel]
        if not Z: continue
        S = Set(np.array([str(z["cls"]) for z in Z]), np.array([str(z["img"]) for z in Z]), a.boot)
        get = lambda k, Z=Z: np.stack([at(z[k]) for z in Z])
        if D is not None:
            pos = {i: k for k, i in enumerate(D["id"])}; idx = np.array([pos[i] for i in ids])
            D = {k: v[idx] for k, v in D.items()}
        cols.append((nm, S, get, len(Z), D, np.array([str(z["cls"]) for z in Z]), np.array([float(z["area"]) for z in Z]),
                     np.array([str(z["img"]) for z in Z])))
    L = ["# Run 84: why the gate adds less on the 60 held-out COCO classes (`PLAN.md`)\n",
         f"Descriptive diagnosis. Class-macro mIoU at 0.55 after R2 + edge-aware filter; paired photo bootstrap ({a.boot}). "
         "The oracle arm reads the ground truth and is a diagnostic bound, never a method. "
         + "; ".join(f"{c[0]}: {c[3]} items" for c in cols) + ".\n",
         "## 1. Gate gain and oracle headroom (R2 + filter)\n",
         "| | " + " | ".join(c[0] for c in cols) + " |", "|---|" + "---:|" * len(cols)]
    for lab, k in (("no gate", "u-"), ("gate (method)", "uL"), ("oracle gate", "or")):
        L.append(f"| {lab} | " + " | ".join(f"{S.miou(get(f'{k}|R2|g')):.3f}" for _, S, get, *_ in cols) + " |")
    for lab, x, y in (("gate − no gate", "uL", "u-"), ("oracle − no gate", "or", "u-"), ("oracle − gate", "or", "uL")):
        L.append(f"| {lab} | " + " | ".join("{:+.3f} [{:+.3f}, {:+.3f}]".format(*S.delta(get(f"{x}|R2|g"), get(f"{y}|R2|g"))) for _, S, get, *_ in cols) + " |")
    L.append("| share of oracle headroom the gate realises | " + " | ".join(
        f"{(S.miou(get('uL|R2|g')) - S.miou(get('u-|R2|g'))) / max(S.miou(get('or|R2|g')) - S.miou(get('u-|R2|g')), 1e-9):.2f}" for _, S, get, *_ in cols) + " |")
    if all(c[4] is not None for c in cols):
        L += ["\n## 2. Where the ungated seed's mass is, and how the gate separates (class-macro means)\n",
              "| Quantity | " + " | ".join(c[0] for c in cols) + " |", "|---|" + "---:|" * len(cols)]
        def cm(D, cl, k):
            v = D[k]; return np.nanmean([np.nanmean(v[cl == c]) for c in np.unique(cl)])
        for lab, k in (("ungated seed: mass on the object", "u-_m_obj"), ("ungated seed: mass on other annotated objects", "u-_m_oth"),
                       ("ungated seed: mass on background", "u-_m_bg"), ("gated seed: mass on the object", "uL_m_obj"),
                       ("gated seed: mass on other annotated objects", "uL_m_oth"), ("gated seed: mass on background", "uL_m_bg"),
                       ("ungated seed AUROC (object vs rest)", "u-_auc"), ("gated seed AUROC (object vs rest)", "uL_auc"),
                       ("gate AUROC (object vs rest)", "g_auc"), ("gate AUROC (object vs far background)", "g_auc_far"),
                       ("gate mean on the object", "g_obj"), ("gate mean on other annotated objects", "g_oth"), ("gate mean on background", "g_bg")):
            L.append(f"| {lab} | " + " | ".join(f"{cm(c[4], c[5], k):.3f}" for c in cols) + " |")
        L.append("| share of off-object seed mass the gate removes | " + " | ".join(
            f"{1 - (cm(c[4], c[5], 'uL_m_oth') + cm(c[4], c[5], 'uL_m_bg')) / max(cm(c[4], c[5], 'u-_m_oth') + cm(c[4], c[5], 'u-_m_bg'), 1e-9):.3f}" for c in cols) + " |")
        L.append("| share of off-object mass on other annotated objects (ungated) | " + " | ".join(
            f"{cm(c[4], c[5], 'u-_m_oth') / max(cm(c[4], c[5], 'u-_m_oth') + cm(c[4], c[5], 'u-_m_bg'), 1e-9):.3f}" for c in cols) + " |")
    L += ["\n## 3. Object size: gate − no gate by area (R2 + filter) [95%]\n", "| Area | " + " | ".join(c[0] for c in cols) + " |", "|---|" + "---|" * len(cols)]
    for lab, lo, hi in (("< 5%", 0, 0.05), ("5–20%", 0.05, 0.2), ("≥ 20%", 0.2, 1.01)):
        cells = []
        for nm, S, get, n, D, cl, ar, im in cols:
            sel = (ar >= lo) & (ar < hi)
            if sel.sum() < 20:
                cells.append("—"); continue
            Ss = Set(cl[sel], im[sel], a.boot)
            cells.append("{:+.3f} [{:+.3f}, {:+.3f}]".format(*Ss.delta(get("uL|R2|g")[sel], get("u-|R2|g")[sel])) + f" (n {int(sel.sum())}, {sel.mean():.0%})")
        L.append(f"| {lab} | " + " | ".join(cells) + " |")
    try:
        P = profile_stats()
        L += ["\n## 4. Profile geometry (run 42 fit, low- and high-resolution modules, class means)\n",
              "| Quantity | COCO, VOC classes | COCO, other 60 |", "|---|---:|---:|"]
        import jc_ov42 as O
        v20 = [c for c in O.CLS80 if c in P and c in {"airplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow",
                                                       "dining table", "dog", "horse", "motorcycle", "person", "potted plant", "sheep", "couch",
                                                       "train", "tv"}]
        o60 = [c for c in O.CLS80 if c in P and c not in v20]
        for lab, k in (("max cosine, object profile vs negative centroids", "cos_max"), ("centroids kept", "ncent")):
            L.append(f"| {lab} | {np.mean([P[c][k] for c in v20]):.3f} | {np.mean([P[c][k] for c in o60]):.3f} |")
    except Exception as e:  # noqa: BLE001
        L.append(f"\n(profile geometry not computed: {e})")
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"result{a.tag}.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


def percls(a):
    """per-class table (COCO, all 80): gate gain, oracle gain, diagnostics; Spearman correlations across classes."""
    from scipy.stats import spearmanr
    import jc_score44 as S44
    T55 = S44.T55
    fs = sorted(f for f in (W / "scores_real_coco").glob("*.npz") if ".tmp" not in f.name); Z = [np.load(f) for f in fs]
    D = dict(np.load(W / "diag_coco.npz")); pos = {i: k for k, i in enumerate(D["id"])}; idx = np.array([pos[f.stem] for f in fs])
    D = {k: v[idx] for k, v in D.items()}; cl = np.array([str(z["cls"]) for z in Z])
    iou = lambda k, sel: (lambda C: C[:, 0].sum() / max(C[:, :3].sum(), 1))(np.stack([z[k][T55] for z, s in zip(Z, sel) if s]).astype(np.float64))
    rows = []
    for c in sorted(set(cl)):
        sel = cl == c
        u, g, o = iou("u-|R2|g", sel), iou("uL|R2|g", sel), iou("or|R2|g", sel)
        rows.append(dict(cls=c, voc=c in VOC20, n=int(sel.sum()), gain=g - u, oracle=o - u, iou_u=u,
                         area=float(np.median(D["area"][sel])), off_oth=float(np.nanmean(D["u-_m_oth"][sel])), off_bg=float(np.nanmean(D["u-_m_bg"][sel])),
                         g_auc=float(np.nanmean(D["g_auc"][sel])), u_auc=float(np.nanmean(D["u-_auc"][sel]))))
    L = ["\n## 5. Per class (COCO): what goes with the gate's gain (Spearman across the 80 classes)\n",
         "| Diagnostic | ρ with gate gain | ρ within the other 60 |", "|---|---:|---:|"]
    gain = np.array([r["gain"] for r in rows]); o60 = np.array([not r["voc"] for r in rows])
    for k, lab in (("oracle", "oracle headroom"), ("iou_u", "ungated mIoU"), ("area", "median object area"), ("off_oth", "ungated mass on other objects"),
                   ("off_bg", "ungated mass on background"), ("g_auc", "gate AUROC"), ("u_auc", "ungated seed AUROC")):
        v = np.array([r[k] for r in rows])
        L.append(f"| {lab} | {spearmanr(v, gain, nan_policy='omit')[0]:+.2f} | {spearmanr(v[o60], gain[o60], nan_policy='omit')[0]:+.2f} |")
    L += ["\n| Class | VOC | items | gate gain | oracle gain | ungated IoU | median area | mass other obj. | mass background | gate AUROC |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in sorted(rows, key=lambda r: r["gain"]):
        L.append(f"| {r['cls']} | {'yes' if r['voc'] else ''} | {r['n']} | {r['gain']:+.3f} | {r['oracle']:+.3f} | {r['iou_u']:.3f} | {r['area']:.3f} | "
                 f"{r['off_oth']:.3f} | {r['off_bg']:.3f} | {r['g_auc']:.3f} |")
    f = OUT / f"result{a.tag}.md"; f.write_text(f.read_text() + "\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("capture-real"); p.add_argument("--set", required=True, choices=["voc", "coco"])
    p.add_argument("--shard", type=int, default=0); p.add_argument("--num-shards", type=int, default=1); p.add_argument("--limit", type=int, default=0)
    p = sp.add_parser("analyze"); p.add_argument("--set", required=True, choices=["voc", "coco"]); p.add_argument("--workers", type=int, default=16)
    p.add_argument("--limit", type=int, default=0); p.add_argument("--tag", default="")
    p = sp.add_parser("report"); p.add_argument("--boot", type=int, default=2000); p.add_argument("--tag", default="")
    p = sp.add_parser("percls"); p.add_argument("--tag", default="")
    a = ap.parse_args(); {"capture-real": capture_real, "analyze": analyze, "report": report, "percls": percls}[a.cmd](a)
