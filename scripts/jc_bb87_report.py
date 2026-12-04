#!/usr/bin/env python3
"""Runs 87 / 88 reports (env trdp, CPU).

report87         Table 4 extension: NEGATE none / gate per backbone on real (VOC val, COCO VOC classes, COCO other 60) and
                 generated (VOC-Sim, COCO-Cap; images processed as photos) items, and GoCA (class word) per backbone.
                 -> runs/87_backbones_gen_goca/result{tag}.md
diag88           per item: AUROC (object vs rest, 64 x 64) and raw word-probability mass of each backbone's seeds
                 -> <W>/diag88_<src>.npz
report88         seed backbone x graph backbone factorial, seed diagnostics, oracle-threshold (in-sample) read-out
                 -> runs/88_sdxl_gap/result{tag}.md
"""
from __future__ import annotations

import argparse, os, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
W = Path(os.environ.get("BB87_WORK", "/home/shafa/sg_comp/jc_bb87"))
BBS = ("sd15", "sd21", "sdxl"); BBN = {"sd15": "SD 1.5", "sd21": "SD 2.1-base", "sdxl": "SDXL"}
VOC20 = {"aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow", "dining table", "dog", "horse",
         "motorbike", "person", "potted plant", "sheep", "sofa", "train", "tv"}
COLS = (("VOC val", "real_voc", None), ("COCO, VOC classes", "real_coco", True), ("COCO, other 60", "real_coco", False),
        ("VOC-Sim", "gen_voc", None), ("COCO-Cap", "gen_coco", None))


def load(d, key):
    """scores dir -> (Set, getter, n) for one column; None if missing."""
    import jc_score44 as S44
    from jc_ladder70 import Set
    T55 = S44.T55
    p = d / f"scores_{key[0]}"
    if not p.exists():
        return None
    Z = [np.load(f) for f in sorted(p.glob("*.npz")) if ".tmp" not in f.name]
    if key[1] is not None:
        Z = [z for z in Z if (str(z["cls"]) in VOC20) == key[1]]
    if not Z:
        return None
    S = Set(np.array([str(z["cls"]) for z in Z]), np.array([str(z["img"]) for z in Z]), key[2])
    def get(k, t=None):
        v = np.stack([z[k] for z in Z]); return v[:, T55 if t is None else t] if v.ndim == 3 else v
    return S, get, len(Z), Z


def report87(a):
    import jc_score44 as S44
    THR = np.asarray(S44.THR); T50 = int(np.argmin(np.abs(THR - 0.5)))
    L = ["# Run 87: Table 4 extended — generated benchmarks and GoCA on three backbones (`PLAN.md`)\n",
         f"Class-macro mIoU (paired photo / image bootstrap, {a.boot}). NEGATE: each backbone's paper settings, read-out R2 + edge-aware filter at 0.55. "
         "Generated images are processed as photos (one noised pass), for every backbone. GoCA: class-word adapter, its affinity output, min-max, fixed 0.5 "
         "(adapter rule) and 0.55.\n", "## 1. mIoU\n", "| Backbone | Method | " + " | ".join(c[0] for c in COLS) + " |", "|---|---|" + "---:|" * len(COLS)]
    Dl = ["\n## 2. NEGATE gate − none [95%]\n", "| Backbone | " + " | ".join(c[0] for c in COLS) + " |", "|---|" + "---|" * len(COLS)]
    for bb in BBS:
        cols = [load(W / bb, (k, sub, a.boot)) for _, k, sub in COLS]
        f = lambda c, k, t=None: f"{c[0].miou(c[1](k, t)):.3f}" if c else "—"
        L.append(f"| {BBN[bb]} | NEGATE, no gate | " + " | ".join(f(c, f"{bb}-n|R2|g") for c in cols) + " |")
        L.append(f"| | NEGATE | " + " | ".join(f(c, f"{bb}-g|R2|g") for c in cols) + " |")
        gcols = [load(W / f"goca_{bb}", (k, sub, a.boot)) for _, k, sub in COLS]
        L.append(f"| | GoCA (0.5) | " + " | ".join(f(c, "goca|post|raw", T50) for c in gcols) + " |")
        L.append(f"| | GoCA (0.55) | " + " | ".join(f(c, "goca|post|raw") for c in gcols) + " |")
        Dl.append(f"| {BBN[bb]} | " + " | ".join("{:+.3f} [{:+.3f}, {:+.3f}]".format(*c[0].delta(c[1](f"{bb}-g|R2|g"), c[1](f"{bb}-n|R2|g"))) if c else "—" for c in cols) + " |")
    # reproduction of Table 4 (real) and the paper's generation-route SD 1.5 numbers
    R = ["\n## 3. Checks and references\n", "| Backbone | Column | this run, none / NEGATE | Table 4 source, none / NEGATE |", "|---|---|---|---|"]
    src = {"sd15": (Path("/home/shafa/sg_comp/jc_d166"), "u-", "uL"), "sd21": (Path("/home/shafa/sg_comp/jc_lab76/sd21/final"), "u-", "ours"),
           "sdxl": (Path("/home/shafa/sg_comp/jc_lab79"), "u-", "ours")}
    for bb in BBS:
        d, sn, sg = src[bb]
        for (nm, k, sub) in COLS[:3]:
            c, c0 = load(W / bb, (k, sub, 10)), load(d, (k, sub, 10))
            if c and c0:
                R.append(f"| {BBN[bb]} | {nm} | {c[0].miou(c[1](f'{bb}-n|R2|g')):.3f} / {c[0].miou(c[1](f'{bb}-g|R2|g')):.3f} | "
                         f"{c0[0].miou(c0[1](f'{sn}|R2|g')):.3f} / {c0[0].miou(c0[1](f'{sg}|R2|g')):.3f} |")
    for nm, k, sub in COLS[3:]:
        c0 = load(Path("/home/shafa/sg_comp/jc_d166"), (k, sub, 10))
        if c0:
            R.append(f"| SD 1.5, generation route (paper Table 1) | {nm} | — | {c0[0].miou(c0[1]('u-|R2|g')):.3f} / {c0[0].miou(c0[1]('uL|R2|g')):.3f} |")
    OUT = ROOT / "runs/87_backbones_gen_goca"; OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"result{a.tag}.md").write_text("\n".join(L + Dl + R) + "\n"); print("\n".join(L + Dl + R))


def _diag_one(job):
    src, f = job
    import jc_score44 as S44
    from jc_d184 import frac64, _auc
    z = np.load(f); out = {"id": Path(f).stem, "cls": str(z["cls"])}
    if src.startswith("g"):
        t = frac64(np.load(Path("/home/shafa/sg_comp/jc_d166") / f"cap_gen_{src[1:]}" / f"{Path(f).stem}.npz")["truth"]); v = np.ones_like(t)
    else:
        if src not in _X:
            from jc_real44 import WORK as W44
            import json
            _X[src] = {x["id"]: x for x in json.loads((W44 / "items.json").read_text())[src]}
        tr, va, _ = S44.truth_of(src, _X[src][out["id"]]); t, v = frac64(tr), frac64(va)
    obj, rest = t >= 0.5, (t < 0.5) & (v >= 0.5)
    for bb in BBS:
        zz = np.load(W / f"seeds_{bb}" / src / f"{out['id']}.npz")
        for i, g in enumerate("ng"):
            s = zz["s"][i]; out[f"{bb}-{g}_auc"] = _auc(s[obj], s[rest]); out[f"{bb}-{g}_obj"] = float(s[obj].sum() / max(s.sum(), 1e-12))
        out[f"{bb}_raw"] = float(zz["raw"])
    return out


_X = {}


def diag88(a):
    from multiprocessing import get_context
    if a.src in ("voc", "coco"):
        import json
        from jc_real44 import WORK as W44
        _X[a.src] = {x["id"]: x for x in json.loads((W44 / "items.json").read_text())[a.src]}      # loaded once, shared by fork
    fs = sorted(str(f) for f in (W / "seeds_sd15" / a.src).glob("*.npz") if ".tmp" not in f.name)
    fs = [f for f in fs if all((W / f"seeds_{bb}" / a.src / Path(f).name).exists() for bb in BBS)]
    fs = fs[:a.limit] if a.limit else fs
    with get_context("fork").Pool(a.workers) as p:
        rows = list(p.imap_unordered(_diag_one, [(a.src, f) for f in fs], chunksize=8))
    rows.sort(key=lambda r: r["id"]); keys = [k for k in rows[0] if k not in ("id", "cls")]
    np.savez(W / f"diag88_{a.src}.npz", id=np.array([r["id"] for r in rows]), cls=np.array([r["cls"] for r in rows]),
             **{k: np.array([r[k] for r in rows], float) for k in keys})
    print(f"diag88 {a.src}: {len(rows)} items", flush=True)


def report88(a):
    import jc_score44 as S44
    THR = np.asarray(S44.THR)
    cols = (("VOC val", "real_voc", None, "voc"), ("COCO-Object", "real_coco", None, "coco"), ("VOC-Sim", "gen_voc", None, "gvoc"), ("COCO-Cap", "gen_coco", None, "gcoco"))
    L = ["# Run 88: why SDXL is lower — seed backbone x walk-graph backbone (`PLAN.md`)\n",
         f"Class-macro mIoU, R2 + edge-aware filter at 0.55 (paired bootstrap, {a.boot}). Every seed is walked on every backbone's graph in one capture per graph.\n"]
    for title, g in (("no gate", "n"), ("gate (each backbone's own NEGATE gate)", "g")):
        L += [f"## 1{g}. mIoU, seeds {title}\n", "| Seed backbone | Graph backbone | " + " | ".join(c[0] for c in cols) + " |", "|---|---|" + "---:|" * len(cols)]
        for sb in BBS:
            for gb in BBS:
                cc = [load(W / gb, (k, sub, 10)) for _, k, sub, _ in cols]
                L.append(f"| {BBN[sb]} | {BBN[gb]} | " + " | ".join(f"{c[0].miou(c[1](f'{sb}-{g}|R2|g')):.3f}" if c else "—" for c in cc) + " |")
    L += ["\n## 2. Contrasts [95%] (R2 + filter, no gate)\n", "| Contrast | " + " | ".join(c[0] for c in cols) + " |", "|---|" + "---|" * len(cols)]
    for lab, (sx, gx), (sy, gy) in (("SDXL seed − SD 1.5 seed, both on the SD 1.5 graph", ("sdxl", "sd15"), ("sd15", "sd15")),
                                    ("SDXL seed − SD 1.5 seed, both on the SDXL graph", ("sdxl", "sdxl"), ("sd15", "sdxl")),
                                    ("SDXL graph − SD 1.5 graph, SD 1.5 seed", ("sd15", "sdxl"), ("sd15", "sd15")),
                                    ("SDXL graph − SD 1.5 graph, SDXL seed", ("sdxl", "sdxl"), ("sdxl", "sd15"))):
        cells = []
        for _, k, sub, _ in cols:
            cx, cy = load(W / gx, (k, sub, a.boot)), load(W / gy, (k, sub, a.boot))
            if not (cx and cy):
                cells.append("—"); continue
            if gx == gy:
                cells.append("{:+.3f} [{:+.3f}, {:+.3f}]".format(*cx[0].delta(cx[1](f"{sx}-n|R2|g"), cx[1](f"{sy}-n|R2|g"))))
            else:   # different graph folders: same items, same order (sorted ids); paired by item
                ix = [str(z["img"]) + str(z["cls"]) for z in cx[3]]; iy = [str(z["img"]) + str(z["cls"]) for z in cy[3]]
                if ix != iy:
                    cells.append("items differ"); continue
                cells.append("{:+.3f} [{:+.3f}, {:+.3f}]".format(*cx[0].delta(cx[1](f"{sx}-n|R2|g"), cy[1](f"{sy}-n|R2|g"))))
        L.append(f"| {lab} | " + " | ".join(cells) + " |")
    L += ["\n## 3. Seed diagnostics (64 x 64, class-macro means)\n", "| Backbone | Quantity | " + " | ".join(c[0] for c in cols) + " |", "|---|---|" + "---:|" * len(cols)]
    Dg = {c[3]: dict(np.load(W / f"diag88_{c[3]}.npz")) for c in cols if (W / f"diag88_{c[3]}.npz").exists()}
    cm = lambda D, k: np.nanmean([np.nanmean(D[k][D["cls"] == c]) for c in np.unique(D["cls"])])
    for bb in BBS:
        for lab, k in (("seed AUROC, no gate", f"{bb}-n_auc"), ("seed AUROC, gate", f"{bb}-g_auc"), ("seed mass on the object, no gate", f"{bb}-n_obj"),
                       ("seed mass on the object, gate", f"{bb}-g_obj"), ("mean word probability (raw)", f"{bb}_raw")):
            L.append(f"| {BBN[bb]} | {lab} | " + " | ".join(f"{cm(Dg[c[3]], k):.3f}" if c[3] in Dg else "—" for c in cols) + " |")
    L += ["\n## 4. Threshold: own pipeline at 0.55 vs the best single threshold per column (in-sample oracle, diagnostic)\n",
          "| Backbone | Gate | " + " | ".join(c[0] for c in cols) + " |", "|---|---|" + "---|" * len(cols)]
    for bb in BBS:
        for g in "ng":
            cells = []
            for _, k, sub, _ in cols:
                c = load(W / bb, (k, sub, 10))
                if not c: cells.append("—"); continue
                v = [c[0].miou(c[1](f"{bb}-{g}|R2|g", t)) for t in range(len(THR))]; b = int(np.argmax(v))
                cells.append(f"{c[0].miou(c[1](f'{bb}-{g}|R2|g')):.3f} / {v[b]:.3f} at {THR[b]:.2f}")
            L.append(f"| {BBN[bb]} | {'yes' if g == 'g' else 'no'} | " + " | ".join(cells) + " |")
    OUT = ROOT / "runs/88_sdxl_gap"; OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"result{a.tag}.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("report87"); p.add_argument("--boot", type=int, default=2000); p.add_argument("--tag", default="")
    p = sp.add_parser("diag88"); p.add_argument("--src", required=True, choices=["voc", "coco", "gvoc", "gcoco"]); p.add_argument("--workers", type=int, default=16)
    p.add_argument("--limit", type=int, default=0)
    p = sp.add_parser("report88"); p.add_argument("--boot", type=int, default=2000); p.add_argument("--tag", default="")
    a = ap.parse_args(); {"report87": report87, "diag88": diag88, "report88": report88}[a.cmd](a)
