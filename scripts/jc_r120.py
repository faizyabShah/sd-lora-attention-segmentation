#!/usr/bin/env python3
"""Run 120: one method list across the paper's tables (runs/120_consistent_baselines/PLAN.md).

A. Generated benchmarks: the training-free methods re-run on real photographs (run 44's drivers, unchanged) run as
   released on the generated images that the paper's NEGATE row uses (run 118's captures, jc_d118/cap_gen_*), so every
   re-run generated row is paired with NEGATE. Each set is presented to the drivers as a PASCAL VOC column (the 20 VOC
   classes, the drivers' VOC settings and vocabularies), exactly as on PASCAL VOC val.
B. Plug-in table: DAAM and OVAM (no token optimisation) with the paper's gate (run 119 gates, jc_gate119) on the three
   real sets: the stored run 44 maps (jc_real44/daam, jc_real44/ovam) multiplied by the 64 x 64 gate before each method's
   own read-out; the ungated arm is the same stored map.

prep      (CPU)  PNGs from the run 118 captures; per set an items file in run 44's format; NERVE labels; iSeg list and
                 VOC-style root (JPEGImages/<id>.jpg -> the PNG); OVDiff photo and id lists
run       (GPU)  --method diffseg | iseg | clip:<sclip|clearclip|naclip|proxyclip> | nerve  --set vocsim | cococap
                 run 44's driver with its work directory pointed at <W>/<set> (NERVE: run 43's driver, <W>/nerve43)
score-gen (CPU)  per generated item: tp / fp / fn / tn of every method's mask (truth = OVAM's mask in the capture)
score-plug(CPU)  --set voc | context | coco: DAAM / OVAM, ungated and gated, per run 44 primary item
report    (CPU)  -> runs/120_consistent_baselines/result.md
Ground truth is read only by the score steps.
"""
from __future__ import annotations

import argparse, json, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
W = Path(os.environ.get("R120_WORK", "/home/shafa/sg_comp/jc_r120"))
CAP = Path("/home/shafa/sg_comp/jc_d118")                      # run 118: the paper's generated captures (NEGATE row)
GATE = Path("/home/shafa/sg_comp/jc_gate119/gate")             # run 119: the paper's gate, per real item, 64 x 64
REAL44 = Path("/home/shafa/sg_comp/jc_real44")
GEN = {"vocsim": "voc", "cococap": "coco"}                     # set -> capture suffix (cap_gen_<x>)
CLIPS = ("sclip", "clearclip", "naclip", "proxyclip")
OUT = ROOT / "runs/120_consistent_baselines"


def gen_ids(s):
    return sorted(f.stem for f in (CAP / f"cap_gen_{GEN[s]}").glob("*.npz") if ".tmp" not in f.name)


# ------------------------------------------------------------------------------------------------------------ prep
def prep(a):
    import numpy as np
    from PIL import Image
    labels = {}
    for s in GEN:
        d = W / s; png = W / "png" / s; png.mkdir(parents=True, exist_ok=True); X = []
        root = d / "vocroot" / "JPEGImages"; root.mkdir(parents=True, exist_ok=True)
        for iid in gen_ids(s):
            p = png / f"{iid}.png"
            z = np.load(CAP / f"cap_gen_{GEN[s]}" / f"{iid}.npz"); cls = str(z["cls"]).replace("_", " ")
            if not p.exists():
                Image.fromarray(np.asarray(z["image"], np.uint8)).save(p)
            j = root / f"{iid}.jpg"                              # iSeg's VOC loader reads <root>/JPEGImages/<name>.jpg
            if not j.exists():
                j.symlink_to(p)
            X.append({"id": iid, "img": iid, "path": str(p), "cls": cls, "primary": True})
            labels[iid] = cls
        assert X and all(x["cls"] in __import__("jc_real44").VOC20 for x in X), s
        (d / "items.json").write_text(json.dumps({"voc": X}, indent=0))
        (d / "iseg").mkdir(parents=True, exist_ok=True)
        (d / "iseg" / "list_voc.txt").write_text("\n".join(x["img"] for x in X) + "\n")
        (d / "ovdiff").mkdir(parents=True, exist_ok=True)
        (d / "ovdiff" / "photos_voc44.json").write_text(json.dumps([x["path"] for x in X]))
        (d / "ovdiff" / "ids_voc44.json").write_text(json.dumps([x["img"] for x in X]))
        n43 = W / "nerve43" / "png" / GEN[s]; n43.parent.mkdir(parents=True, exist_ok=True)
        if not n43.exists():
            n43.symlink_to(png)                                  # run 43's driver reads <WORK>/png/<voc|coco>/*.png
        print(s, len(X), "images", flush=True)
    (W / "nerve43" / "labels.json").write_text(json.dumps(labels))
    (W / "ovdiff_classes_voc44.json").write_text((REAL44 / "ovdiff" / "classes_voc44.json").read_text())


# ------------------------------------------------------------------------------------------------------------- run
def run(a):
    ns = argparse.Namespace(set="voc", shard=a.shard, num_shards=a.num_shards, limit=a.limit)
    d = W / a.set
    if a.method == "diffseg":
        import jc_diffseg44 as M
        M.WORK = d; M.run(ns)
    elif a.method == "iseg":
        import jc_iseg44 as M                                    # REPO stays run 44's prepared copy
        M.WORK = d; M.VOC_ROOT = d / "vocroot"
        ns.given = False
        if not a.limit:
            M.labels(argparse.Namespace(set="voc", shard=0, num_shards=1, limit=0))
        else:
            M.labels(ns)
        M.seg(ns)
    elif a.method.startswith("clip:"):
        import jc_clip44 as M
        M.WORK = d; ns.repo = a.method.split(":")[1]; M.run(ns)
    elif a.method == "nerve":
        import jc_nerve43 as M                                   # run 43's driver: VOC21 config, SD 2.1-base (REPO unchanged)
        M.WORK = W / "nerve43"
        M.run(argparse.Namespace(set=GEN[a.set], tag="", shard=a.shard, num_shards=a.num_shards))
    else:
        raise SystemExit(a.method)


# ----------------------------------------------------------------------------------------------------------- score
def score_gen_one(job):
    s, iid, o = job
    import numpy as np, torch
    from jc_score44 import cc, st, label_of
    o = Path(o)
    if o.exists():
        return
    z = np.load(CAP / f"cap_gen_{GEN[s]}" / f"{iid}.npz"); truth = z["truth"].astype(bool)
    valid = np.ones_like(truth); other = np.zeros_like(truth); hw = truth.shape; cls = str(z["cls"]).replace("_", " ")
    cnt = lambda m: cc.counts(np.asarray(m, bool)[None], truth, valid, other)[0]
    res = {"cls": cls, "img": iid, "wi": bool(z["wi"])}
    d = W / s
    f = d / "diffseg" / "voc" / f"{iid}.npz"
    if f.exists():
        res["diffseg|0.5"] = cnt(st.up(st.mm(np.load(f)["m64"].astype(np.float32)), hw) > 0.5)
    f = d / "iseg" / "voc" / f"{iid}.npz"; nf = d / "iseg" / "names_voc.json"
    if f.exists() and nf.exists():
        res["iseg|own"] = cnt(np.load(f)["label"] == label_of(json.loads(nf.read_text())["names"], "voc", cls))
    for r in CLIPS:
        f = d / f"clip_{r}" / "voc" / f"{iid}.npz"; nf = d / f"clip_{r}" / "names_voc.json"
        if f.exists() and nf.exists():
            res[f"{r}|own"] = cnt(np.load(f)["pred"] == label_of(json.loads(nf.read_text())["names"][1:], "voc", cls))
    f = W / "nerve43" / "nerve" / GEN[s] / f"{iid}.npz"
    if f.exists():
        res["nerve|own"] = cnt(np.load(f)["own"].astype(bool))
    ids = d / "ovdiff" / "ids_voc44.json"
    if ids.exists():
        k = json.loads(ids.read_text()).index(iid); f = d / "ovdiff" / "pred" / f"{k:0>5d}.pt"
        if f.exists():
            p = torch.load(f, map_location="cpu")["preds"].numpy()
            if p.shape != tuple(hw):
                p = p[(np.arange(hw[0]) * p.shape[0]) // hw[0]][:, (np.arange(hw[1]) * p.shape[1]) // hw[1]]
            res["ovdiff|own"] = cnt(p == label_of(json.loads((W / "ovdiff_classes_voc44.json").read_text())[1:], "voc", cls))
    tmp = o.with_name(o.stem + ".tmp.npz"); np.savez(tmp, **res); os.replace(tmp, o)


def score_plug_one(job):
    s, x, o = job
    import numpy as np
    from jc_score44 import cc, st, truth_of
    o = Path(o)
    if o.exists():
        return
    truth, valid, other = truth_of(s, x); hw = truth.shape
    cnt = lambda m: cc.counts(np.asarray(m, bool)[None], truth, valid, other)[0]
    G = np.load(GATE / s / f"{x['id']}.npz")["g"].astype(np.float32)
    assert G.shape == (64, 64) and np.isfinite(G).all()
    res = {"cls": x["cls"], "img": str(x["img"])}
    m = np.load(REAL44 / "daam" / s / f"{x['id']}.npz")["daam"].astype(np.float32); assert m.shape == (64, 64)
    for arm, v in (("u", m), ("g", m * G)):                     # run 44 read-out: bilinear, min-max, > 0.4
        res[f"daam|{arm}"] = cnt(st.up(st.mm(v), hw) > 0.4)
    z = np.load(REAL44 / "ovam" / s / f"{x['id']}.npz"); h0 = z["ovam"].astype(np.float32); assert h0.shape == (64, 64)
    sa = st.up(z["sa"].astype(np.float32), hw); sa = (sa - sa.min()) / max(float(sa.max() - sa.min()), 1e-12) * (1 - 0.85) + 0.85
    for arm, v in (("u", h0), ("g", h0 * G)):                   # run 44 read-out: bilinear, / max, x SA in [0.85, 1], > 0.4
        h = st.up(v, hw); res[f"ovam|{arm}"] = cnt((h / max(float(h.max()), 1e-12)) * sa > 0.4)
    tmp = o.with_name(o.stem + ".tmp.npz"); np.savez(tmp, **res); os.replace(tmp, o)


def _pool(fn, jobs, workers):
    from multiprocessing import get_context
    with get_context("fork").Pool(workers) as p:
        for _ in p.imap_unordered(fn, jobs, chunksize=8):
            pass


def score_gen(a):
    for s in GEN:
        out = W / f"scores_gen_{s}"; out.mkdir(parents=True, exist_ok=True)
        jobs = [(s, i, str(out / f"{i}.npz")) for i in gen_ids(s)]
        _pool(score_gen_one, jobs[:a.limit] if a.limit else jobs, a.workers); print("scored", s, len(jobs), flush=True)


def score_plug(a):
    X = [x for x in json.loads((REAL44 / "items.json").read_text())[a.set] if x["primary"]]
    out = W / f"scores_plug_{a.set}"; out.mkdir(parents=True, exist_ok=True)
    jobs = [(a.set, x, str(out / f"{x['id']}.npz")) for x in X]
    _pool(score_plug_one, jobs[:a.limit] if a.limit else jobs, a.workers); print("scored plug", a.set, len(jobs), flush=True)


# ---------------------------------------------------------------------------------------------------------- report
GEN_ROWS = [("DiffSegmenter", "diffseg|0.5"), ("iSeg", "iseg|own"), ("SCLIP", "sclip|own"), ("ClearCLIP", "clearclip|own"),
            ("NACLIP", "naclip|own"), ("ProxyCLIP", "proxyclip|own"), ("NERVE", "nerve|own"), ("OVDiff", "ovdiff|own")]


def _load(d, extra=()):
    import numpy as np
    fs = sorted(f for f in d.glob("*.npz") if ".tmp" not in f.name); Z = [np.load(f) for f in fs]
    S = {"id": np.array([f.stem for f in fs]), "cls": np.array([str(z["cls"]) for z in Z]), "grp": np.array([str(z["img"]) for z in Z])}
    for k in extra:
        S[k] = np.array([z[k] for z in Z])
    for k in sorted({k for z in Z for k in z.files if "|" in k}):
        if all(k in z.files for z in Z):
            S[k] = np.stack([z[k] for z in Z])
    S["missing"] = {k: sum(k not in z.files for z in Z) for k in {k for z in Z for k in z.files if "|" in k}}
    return S


def report(a):
    import numpy as np
    from jc_score44 import O, T55
    P = lambda S, k: S[k][:, T55] if S[k].ndim == 3 else S[k]
    sub = lambda S, sel: {k: (v[sel] if isinstance(v, np.ndarray) and len(v) == len(sel) else v) for k, v in S.items()}
    ci = lambda A, B: f"{100 * (A[0] - B[0]):+.1f} [{100 * np.percentile(A[1] - B[1], 2.5):+.1f}, {100 * np.percentile(A[1] - B[1], 97.5):+.1f}]"
    L = ["# Run 120: one method list across the paper's tables (`PLAN.md`)\n",
         f"Class-macro mIoU (%); paired image / photo bootstrap ({a.boot}). Ground truth only here.\n",
         "## A. Generated benchmarks (run 118 images; NEGATE = `ours|R2|g` at 0.55 from the same captures)\n"]
    cols = []
    for s, nm in (("vocsim", "VOC-Sim"), ("cococap", "COCO-Cap")):
        S = _load(W / f"scores_gen_{s}", ("wi",)); N = _load(CAP / f"scores_gen_{GEN[s]}")
        assert list(N["id"]) == list(S["id"]), s
        S["ours"] = N["ours|R2|g"]; S["nogate"] = N["n|R2|g"]
        cols.append((nm, S))
        if s == "cococap":
            cols += [("in prompt", sub(S, S["wi"])), ("not in prompt", sub(S, ~S["wi"]))]
    B = {nm: O.Boot(S, a.boot) for nm, S in cols}
    L += ["| Method | " + " | ".join(nm for nm, _ in cols) + " |", "|---|" + "---:|" * len(cols)]
    for lab, k in GEN_ROWS + [("No gate (ablation)", "nogate"), ("**NEGATE**", "ours")]:
        L.append(f"| {lab} | " + " | ".join(f"{100 * B[nm].stat(P(S, k))[0]:.1f}" if k in S else "—" for nm, S in cols) + " |")
    L += ["\nNEGATE − method [95%]:\n", "| Method | " + " | ".join(nm for nm, _ in cols) + " |", "|---|" + "---|" * len(cols)]
    for lab, k in GEN_ROWS:
        L.append(f"| {lab} | " + " | ".join(ci(B[nm].stat(P(S, "ours")), B[nm].stat(P(S, k))) if k in S else "—" for nm, S in cols) + " |")
    L.append("\nCoverage: " + "; ".join(f"{nm} {len(S['id'])} items, missing {({k: v for k, v in S['missing'].items() if v}) or 'none'}"
                                        for nm, S in cols[:2]))
    L += ["\n## B. Plug-in: gate on DAAM and OVAM (run 44 maps x run 119 gate, each method's own read-out)\n",
          "| Pipeline | PASCAL VOC | PASCAL Context | COCO-Object |", "|---|---|---|---|"]
    E = {}
    for s in ("voc", "context", "coco"):
        S = _load(W / f"scores_plug_{s}"); n = sum(x["primary"] for x in json.loads((REAL44 / "items.json").read_text())[s])
        assert len(S["id"]) == n, (s, len(S["id"]), n); E[s] = (S, O.Boot(S, a.boot))
    for lab, m in (("DAAM", "daam"), ("OVAM (no token opt.)", "ovam")):
        cells = []
        for s in ("voc", "context", "coco"):
            S, Bs = E[s]; U, G_ = Bs.stat(P(S, f"{m}|u")), Bs.stat(P(S, f"{m}|g"))
            cells.append(f"{100 * U[0]:.1f} → {100 * G_[0]:.1f} ({ci(G_, U)})")
        L.append(f"| {lab} | " + " | ".join(cells) + " |")
    L.append("\nUngated arms reproduce run 44's DAAM / OVAM rows when the read-out matches (check: "
             + "; ".join(f"{s} DAAM {100 * E[s][1].stat(P(E[s][0], 'daam|u'))[0]:.1f}, OVAM {100 * E[s][1].stat(P(E[s][0], 'ovam|u'))[0]:.1f}"
                         for s in ("voc", "context", "coco")) + ").")
    txt = "\n".join(L) + "\n"; print(txt); OUT.mkdir(parents=True, exist_ok=True); (OUT / f"result{a.tag}.md").write_text(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("prep")
    p = sp.add_parser("run"); p.add_argument("--method", required=True); p.add_argument("--set", required=True, choices=list(GEN))
    p.add_argument("--shard", type=int, default=0); p.add_argument("--num-shards", type=int, default=1); p.add_argument("--limit", type=int, default=0)
    p = sp.add_parser("score-gen"); p.add_argument("--workers", type=int, default=16); p.add_argument("--limit", type=int, default=0)
    p = sp.add_parser("score-plug"); p.add_argument("--set", required=True, choices=["voc", "context", "coco"])
    p.add_argument("--workers", type=int, default=16); p.add_argument("--limit", type=int, default=0)
    p = sp.add_parser("report"); p.add_argument("--boot", type=int, default=2000); p.add_argument("--tag", default="")
    a = ap.parse_args()
    {"prep": prep, "run": run, "score-gen": score_gen, "score-plug": score_plug, "report": report}[a.cmd](a)
