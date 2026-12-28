#!/usr/bin/env python3
"""Run 85 scoring and report (env trdp, CPU). runs/85_gate_on_baselines/PLAN.md.

score --set S   per primary item of run 44: DiffSegmenter (ungated / gated: 64 x 64 map -> bilinear, min-max, > 0.5, as
                run 44), iSeg and NERVE (label == class; gated masks from the run 85 files) -> <W85>/scores_<set>/<id>.npz
                (counts at the single read-out; run 44's cc.counts). NERVE-walk maps are scored by run 66's scorer
                (D166_WORK=<W85>/nervewalk D166_GUIDED=R2 D166_CRF=).
report          -> runs/85_gate_on_baselines/result{tag}.md
"""
from __future__ import annotations

import argparse, json, os, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
W85 = Path(os.environ.get("LAB85_WORK", "/home/shafa/sg_comp/jc_base85"))
W66 = Path(os.environ.get("LAB85_W66", "/home/shafa/sg_comp/jc_d166"))   # [run 115] overrides
US, GS = os.environ.get("LAB85_SEEDS", "u-,uL").split(",")
OUT = ROOT / os.environ.get("LAB85_OUT", "runs/85_gate_on_baselines")   # [run 115] override
VOC20 = {"aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow", "dining table", "dog", "horse",
         "motorbike", "person", "potted plant", "sheep", "sofa", "train", "tv"}
SETS = (("voc", "PASCAL VOC (20)"), ("context", "PASCAL Context (59)"), ("coco", "COCO-Object (80)"))


def _one(job):
    s, x, tabs = job
    o = W85 / f"scores_{s}" / f"{x['id']}.npz"
    if o.exists():
        return
    import jc_score44 as S44
    from jc_names44 import method_index
    st, cc = S44.st, S44.cc
    truth, valid, other = S44.truth_of(s, x); hw = truth.shape
    cnt = lambda m: cc.counts(np.asarray(m, bool)[None], truth, valid, other)[0]
    res = {"cls": x["cls"], "img": str(x["img"]), "area": float(x["area"])}
    f = W85 / "diffseg" / s / f"{x['id']}.npz"
    if f.exists():
        z = np.load(f)
        res["diffseg|u"] = cnt(st.up(st.mm(z["m64"].astype(np.float32)), hw) > 0.5)
        res["diffseg|g"] = cnt(st.up(st.mm(z["g64"].astype(np.float32)), hw) > 0.5)
        f44 = S44.WORK / "diffseg" / s / f"{x['id']}.npz"
        if f44.exists():
            res["diffseg|run44"] = cnt(st.up(st.mm(np.load(f44)["m64"].astype(np.float32)), hw) > 0.5)
    key = str(x["img"]); key12 = f"{int(x['img']):012d}" if s == "coco" else key
    for meth, fname, arms in (("iseg", key12, (("g", "gmask"),)), ("nerve", key, (("x", "gx"), ("xp", "gxp")))):
        f = W85 / meth / s / f"{fname}.npz"
        if not f.exists() or meth not in tabs:
            continue
        z = np.load(f); ids = [str(i) for i in z["ids"]]; i = ids.index(x["id"])
        lab = S44.label_of(tabs[meth], s, x["cls"])
        res[f"{meth}|u"] = cnt(z["label"] == lab)
        for nm, k in arms:
            res[f"{meth}|{nm}"] = cnt(np.unpackbits(z[k][i])[: hw[0] * hw[1]].reshape(hw).astype(bool))
        if meth == "iseg":
            res["iseg|present"] = bool(z["present"][i])
    o.parent.mkdir(parents=True, exist_ok=True); tmp = o.with_name(o.stem + ".tmp.npz"); np.savez(tmp, **res); os.replace(tmp, o)


def score(a):
    from multiprocessing import get_context
    import jc_score44 as S44
    from jc_real44 import WORK as W44
    X = [x for x in json.loads((W44 / "items.json").read_text())[a.set] if x["primary"]]
    X = X[:a.limit] if a.limit else X
    k12 = lambda x: f"{int(x['img']):012d}" if a.set == "coco" else str(x["img"])
    X = [x for x in X if (W85 / "diffseg" / a.set / f"{x['id']}.npz").exists() or (W85 / "iseg" / a.set / f"{k12(x)}.npz").exists()
         or (W85 / "nerve" / a.set / f"{x['img']}.npz").exists()]                       # items with at least one run 85 output
    tabs = S44.names_tables(a.set)
    with get_context("fork").Pool(a.workers) as p:
        for _ in p.imap_unordered(_one, [(a.set, x, tabs) for x in X], chunksize=16):
            pass
    print(f"scored {len(X)} items of {a.set}", flush=True)


def report(a):
    import jc_score44 as S44
    from jc_ladder70 import Set
    T55 = S44.T55; at = lambda v: v[T55] if v.ndim == 2 else v
    L = ["# Run 85: the gate inside DiffSegmenter, iSeg and NERVE, and NERVE's walk from NEGATE's seeds (`PLAN.md`)\n",
         f"Run 44's real items; class-macro mIoU; 95% paired photo bootstrap ({a.boot}). Gated and ungated come from the same passes. "
         "Each method keeps its released read-out (DiffSegmenter: min-max, 0.5; iSeg, NERVE: label map).\n"]
    D = {}
    for s, nm in SETS:
        fs = sorted(f for f in (W85 / f"scores_{s}").glob("*.npz") if ".tmp" not in f.name)
        if fs:
            D[nm] = (s, [np.load(f) for f in fs], [f.stem for f in fs])
    helps = lambda lo, hi: "helps" if lo > 0 else ("hurts" if hi < 0 else "not resolved")
    L += ["## 1. Gated − ungated\n", "| Method | Arm | " + " | ".join(D) + " |", "|---|---|" + "---|" * len(D)]
    rows = (("DiffSegmenter", "diffseg|u", "diffseg|g", "gate on its cross-attention map"), ("iSeg", "iseg|u", "iseg|g", "gate on its cross-attention column"),
            ("NERVE", "nerve|u", "nerve|x", "gate on its CLIP map"), ("NERVE", "nerve|u", "nerve|xp", "gate on its CLIP map, peak-matched"))
    for meth, ku, kg, arm in rows:
        cells = []
        for nm, (s, Z, ids) in D.items():
            ZZ = [z for z in Z if ku in z.files and kg in z.files]
            if not ZZ: cells.append("—"); continue
            S = Set(np.array([str(z["cls"]) for z in ZZ]), np.array([str(z["img"]) for z in ZZ]), a.boot)
            u, g = np.stack([z[ku] for z in ZZ]), np.stack([z[kg] for z in ZZ]); d, lo, hi = S.delta(g, u)
            cells.append(f"{S.miou(u):.3f} → {S.miou(g):.3f}: {d:+.3f} [{lo:+.3f}, {hi:+.3f}] {helps(lo, hi)}")
        L.append(f"| {meth} | {arm} | " + " | ".join(cells) + " |")
    L += ["\n## 2. Subsets (descriptive, gated − ungated)\n", "| Method | Arm | Subset | items | ungated | gated | Δ [95%] |", "|---|---|---|---:|---:|---:|---|"]
    for meth, ku, kg, arm in rows:
        for nm, (s, Z, ids) in D.items():
            if s == "voc": continue
            for lab, sub in (("20 VOC classes", True), ("other classes", False)):
                ZZ = [z for z in Z if ku in z.files and kg in z.files and (str(z["cls"]) in VOC20) == sub]
                if not ZZ: continue
                S = Set(np.array([str(z["cls"]) for z in ZZ]), np.array([str(z["img"]) for z in ZZ]), a.boot)
                u, g = np.stack([z[ku] for z in ZZ]), np.stack([z[kg] for z in ZZ]); d, lo, hi = S.delta(g, u)
                L.append(f"| {meth} | {arm} | {nm.split(' (')[0]}, {lab} | {len(ZZ)} | {S.miou(u):.3f} | {S.miou(g):.3f} | {d:+.3f} [{lo:+.3f}, {hi:+.3f}] |")
    # NERVE's walk from NEGATE's seeds vs NEGATE (run 66, same seeds)
    L += ["\n## 3. NERVE's walk from NEGATE's seeds (NEGATE's read-out: min-max, 0.55, edge-aware filter)\n",
          "| Seed → propagation | " + " | ".join(nm for nm, _ in SETS) + " |", "|---|" + "---:|" * len(SETS)]
    NW = {}
    for s, nm in SETS:
        fs = sorted(f for f in (W85 / "nervewalk" / f"scores_real_{s}").glob("*.npz") if ".tmp" not in f.name)
        if not fs: continue
        Z = [np.load(f) for f in fs]; Z66 = [np.load(W66 / f"scores_real_{s}" / f.name) for f in fs]
        S = Set(np.array([str(z["cls"]) for z in Z]), np.array([str(z["img"]) for z in Z]), a.boot)
        g = lambda ZZ, k: np.stack([at(z[k]) for z in ZZ])
        NW[nm] = dict(S=S, nwL=g(Z, f"nw:{GS}|R2|g"), nwu=g(Z, f"nw:{US}|R2|g"), nwLr=g(Z, f"nw:{GS}|R2|raw"), R2L=g(Z66, f"{GS}|R2|g"), R2u=g(Z66, f"{US}|R2|g"))
    for lab, k in (("gated seed → NERVE's walk", "nwL"), ("gated seed → NERVE's walk, no filter", "nwLr"), ("gated seed → our walk (NEGATE, run 66)", "R2L"),
                   ("ungated seed → NERVE's walk", "nwu"), ("ungated seed → our walk (run 66)", "R2u")):
        L.append(f"| {lab} | " + " | ".join(f"{NW[nm]['S'].miou(NW[nm][k]):.3f}" if nm in NW else "—" for _, nm in SETS) + " |")
    for lab, x, y in (("NERVE's walk − our walk, gated seed", "nwL", "R2L"), ("gate gain under NERVE's walk", "nwL", "nwu"), ("gate gain under our walk", "R2L", "R2u")):
        L.append(f"| {lab} | " + " | ".join("{:+.3f} [{:+.3f}, {:+.3f}]".format(*NW[nm]["S"].delta(NW[nm][x], NW[nm][y])) if nm in NW else "—" for _, nm in SETS) + " |")
    L += ["\n## 4. Checks\n", "| Method | Column | ungated mIoU, this run | run 44 | photos with an identical label map |", "|---|---|---:|---:|---:|"]
    sc44 = {}
    for nm, (s, Z, ids) in D.items():
        Z44 = {f.stem: np.load(f) for f in (S44.WORK / f"scores_{s}").glob("*.npz") if f.stem in set(ids)}
        for meth, ku, k44 in (("DiffSegmenter", "diffseg|u", "diffseg|0.5"), ("iSeg", "iseg|u", "iseg|own"), ("NERVE", "nerve|u", "nerve|own")):
            pairs = [(z, Z44[i]) for z, i in zip(Z, ids) if ku in z.files and i in Z44 and k44 in Z44[i].files]
            if not pairs: continue
            S = Set(np.array([str(z["cls"]) for z, _ in pairs]), np.array([str(z["img"]) for z, _ in pairs]), 10)
            same = "—"
            if meth != "DiffSegmenter":
                key = {"iSeg": "exact44", "NERVE": "same44"}[meth]; sub = {"iSeg": "iseg", "NERVE": "nerve"}[meth]
                v = [float(np.load(f)[key]) for f in (W85 / sub / s).glob("*.npz") if ".tmp" not in f.name]
                same = f"{np.mean(np.array(v) == 1.0):.3f} (mean pixel agreement {np.mean(v):.4f})"
            L.append(f"| {meth} | {nm} | {S.miou(np.stack([z[ku] for z, _ in pairs])):.3f} | {S.miou(np.stack([z4[k44] for _, z4 in pairs])):.3f} | {same} |")
        pres = [bool(z["iseg|present"]) for z in Z if "iseg|present" in z.files]
        if pres:
            L.append(f"\niSeg, {nm}: queried class among TagCLIP's labels for {np.mean(pres):.3f} of items (others: the gate cannot act).")
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"result{a.tag}.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("score"); p.add_argument("--set", required=True, choices=["voc", "context", "coco"]); p.add_argument("--workers", type=int, default=32)
    p.add_argument("--limit", type=int, default=0)
    p = sp.add_parser("report"); p.add_argument("--boot", type=int, default=2000); p.add_argument("--tag", default="")
    a = ap.parse_args(); {"score": score, "report": report}[a.cmd](a)
