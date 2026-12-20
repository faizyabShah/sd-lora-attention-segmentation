#!/usr/bin/env python3
"""Run 100 (runs/100_classes_given/PLAN.md): our pipeline in the scaling paper's (GoCA, CVPR 2026) setting.

Setting: every class present in the photo is given (read from the label map, as GoCA's captioner does); each class gets
its own map from our pipeline (one pass per class word, as always); the maps of a photo compete per pixel (argmax),
with a constant background channel at threshold thr; standard semantic mIoU over the classes plus background,
pixels accumulated over the whole set (void excluded).

Part A, SD 1.5 (paper 2's adopted settings, run 94 `new`): run 94 already captured every primary item (class area
>= 1%); this run captures the remaining (non-primary) items with the same code and settings, so every present class
has a map.

cap    (GPU) --src voc|context|coco --shard --num-shards   non-primary items  -> <W>/sd15/cap_real_<s>/<id>.npz
             first item of shard 0 also recomputes 3 run 94 primary items and prints the max difference (check only)
score  (CPU) --src --workers   per photo: counts (intersection, union) per arm x threshold x class -> <W>/sd15/sem_<s>/
report (CPU)                                                                  -> runs/100_classes_given/result_sd15.md
"""
from __future__ import annotations

import argparse, json, os, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

CACHE = Path("/home/shafa/sg_comp")
W = Path(os.environ.get("R100_WORK", str(CACHE / "jc_r100")))
OUT = ROOT / os.environ.get("R100_OUT", "runs/100_classes_given")
W94E = CACHE / "jc_sd94" / "sd15" / "eval"
SETS = ("voc", "context", "coco")
ARMS = ("new-n|R2", "new-g|R2")             # paper 2 settings without / with the gate
THRS = (0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8)
I55 = THRS.index(0.55)
SEED = 100
GOCA = {"SD 1.5": (60.7, 40.4, 39.2), "SDXL": (65.6, 42.3, 44.3), "Flux": (70.7, 51.1, 48.1)}   # their Table, VOC/Context/COCO-Obj


def all_items():
    from jc_real44 import WORK as W44
    return json.loads((W44 / "items.json").read_text())


# ---------------------------------------------------------------- capture (GPU)
def cap(a):
    import jc_realvoc as R
    import jc_sd92 as S92
    import jc_sd93 as S93
    import jc_sd94 as S94
    I = all_items(); arms = S94.eval_arms("sd15"); U = list({S94.name(v): v for v in arms.values()}.values())
    pipe, rec = S93.backbone("sd15"); Wm = R.word_map(); fits = S94.Fits("sd15", U)
    out = W / "sd15" / f"cap_real_{a.src}"; out.mkdir(parents=True, exist_ok=True)
    X = [x for x in I[a.src] if not x["primary"]][a.shard::a.num_shards]
    X = X[:a.limit] if a.limit else X
    nm = list(arms)

    def run(x):
        img, key, word, cls = S92.eval_image(a.src, x, Wm)
        res = S94.compute("sd15", pipe, rec, img, key, word, U, fits)
        return np.stack([res[S94.name(arms[n])][0].float().cpu().numpy() for n in nm] +
                        [res[S94.name(arms[n])][1].float().cpu().numpy() for n in nm]).reshape(-1, 64, 64), cls

    if a.shard == 0:
        for x in [x for x in I[a.src] if x["primary"]][:3]:
            f = W94E / f"cap_real_{a.src}" / f"{x['id']}.npz"
            if f.exists():
                arr, _ = run(x); zr = np.load(f); rn = [str(v) for v in zr["names"]]
                mine = {f"{n}|R2": arr[len(nm) + i] for i, n in enumerate(nm)}
                print(f"  check vs run 94 capture {x['id']}: " + ", ".join(
                    f"{k} {float(np.abs(mine[k] - zr['maps'][rn.index(k)].astype(np.float32)).max()):.1e}" for k in ARMS), flush=True)
    for x in X:
        o = out / f"{x['id']}.npz"
        if o.exists():
            continue
        t0 = time.perf_counter(); arr, cls = run(x); assert np.isfinite(arr).all()
        tmp = o.with_name(o.stem + ".tmp.npz")
        np.savez(tmp, maps=arr.astype(np.float16), names=np.array([f"{n}|seed" for n in nm] + [f"{n}|R2" for n in nm]),
                 cls=cls, area=float(x["area"]))
        os.replace(tmp, o)
        print(f"[r100:cap:{a.src}] {x['id']} {cls} {time.perf_counter() - t0:.1f}s", flush=True)


# ---------------------------------------------------------------- semantic scoring (CPU)
def label_map(s, img, its):
    """-> int64 label (0 background, 1..K class index, -1 void), photo path."""
    from PIL import Image
    import jc_score44 as S44
    if s == "coco":
        import jc_ov42 as O
        L = None; void = None
        for x in its:
            z = np.load(O.WORK / "masks" / f"{x['id'][len('coco_'):]}.npz")
            if L is None:
                L = np.zeros(z["truth"].shape, np.int64); void = np.zeros(z["truth"].shape, bool)
            L[z["truth"].astype(bool)] = x["k"]; void |= z["ignore"].astype(bool)
        L[void] = -1
        return L
    g = np.asarray(Image.open((S44.VOC_SEG if s == "voc" else S44.CTX_SEG) / f"{img}.png")).astype(np.int64)
    g[g == 255] = -1
    return g


def _score_photo(job):
    s, img, its, o = job; o = Path(o)
    if o.exists():
        return
    import torch
    torch.set_num_threads(1)
    from PIL import Image
    import jc_d166 as D66
    import jc_score44 as S44
    import jc_ours44 as O44
    st = S44.st; K = len(all_items_cache()["classes"][s])
    L = label_map(s, img, its)
    path = O44.COCO / its[0]["path"] if s == "coco" else ROOT / its[0]["path"]
    rgb = np.asarray(Image.open(path).convert("RGB"), np.uint8); assert rgb.shape[:2] == L.shape, (rgb.shape, L.shape)
    gt_cls = set(np.unique(L[L > 0]).tolist())
    if not gt_cls <= {x["k"] for x in its}:
        print(f"  note {s} {img}: classes in the label map without an item {sorted(gt_cls - {x['k'] for x in its})}", flush=True)
    C = np.zeros((len(ARMS), len(THRS), K + 1, 2), np.int64); v = L >= 0
    for ai, arm in enumerate(ARMS):
        P = []
        for x in its:
            z = np.load(x["f"]); rn = [str(n) for n in z["names"]]
            P.append(D66.guided(st.up(st.mm(z["maps"][rn.index(arm)].astype(np.float32)), L.shape), rgb))
        P = np.stack(P); ks = np.array([x["k"] for x in its]); top = P.argmax(0); mx = P.max(0)
        for ti, th in enumerate(THRS):
            pred = np.where(mx >= th, ks[top], 0)
            for c in [0] + sorted({x["k"] for x in its} | gt_cls):
                p_, g_ = (pred == c) & v, (L == c) & v
                C[ai, ti, c] = ((p_ & g_).sum(), (p_ | g_).sum())
    tmp = o.with_name(o.stem + ".tmp.npz"); np.savez(tmp, c=C); os.replace(tmp, o)


_I = None


def all_items_cache():
    global _I
    if _I is None:
        _I = all_items()
    return _I


def photos(s):
    I = all_items_cache(); K = {c: i + 1 for i, c in enumerate(I["classes"][s])}; by = defaultdict(list)
    for x in I[s]:
        f = (W94E if x["primary"] else W / "sd15") / f"cap_real_{s}" / f"{x['id']}.npz"
        by[str(x["img"])].append(dict(x, k=K[x["cls"]], f=str(f)))
    return by


def score(a):
    from multiprocessing import get_context
    by = photos(a.src); od = W / "sd15" / f"sem_{a.src}"; od.mkdir(parents=True, exist_ok=True)
    miss = [x["f"] for its in by.values() for x in its if not Path(x["f"]).exists()]
    if a.limit:                                    # smoke: only photos whose maps all exist
        by = {k: v for k, v in by.items() if all(Path(x["f"]).exists() for x in v)}
    else:
        assert not miss, f"{len(miss)} maps missing, e.g. {miss[:3]}"
    jobs = [(a.src, img, its, str(od / f"{img}.npz")) for img, its in sorted(by.items())][: a.limit or None]
    with get_context("fork").Pool(a.workers) as p:
        for i, _ in enumerate(p.imap_unordered(_score_photo, jobs, chunksize=4)):
            if i % 500 == 0:
                print(f"[r100:score:{a.src}] {i + 1} / {len(jobs)}", flush=True)
    print(f"[r100:score:{a.src}] {len(jobs)} photos", flush=True)


# ---------------------------------------------------------------- report (CPU)
def miou(C, fg_only=False):
    """C [..., K+1, 2] summed over photos -> mean IoU over classes with union > 0."""
    i, u = C[..., 0].astype(float), C[..., 1].astype(float)
    if fg_only:
        i, u = i[..., 1:], u[..., 1:]
    iou = np.where(u > 0, i / np.maximum(u, 1), np.nan)
    return np.nanmean(iou, -1)


def report(a):
    rng = np.random.default_rng(SEED); names = {"voc": "PASCAL VOC", "context": "PASCAL Context", "coco": "COCO-Object"}
    R = {}
    for s in SETS:
        d = W / "sd15" / f"sem_{s}"; fs = sorted(f for f in d.glob("*.npz") if ".tmp" not in f.name) if d.exists() else []
        if not fs:
            continue
        Z = np.stack([np.load(f)["c"] for f in fs])               # [photos, arms, thr, K+1, 2]
        tot = Z.sum(0); B = []
        for _ in range(a.boot):
            B.append(Z[rng.integers(0, len(Z), len(Z))].sum(0))
        B = np.stack(B)
        R[s] = dict(n=len(fs), all=miou(tot), fg=miou(tot, True), Ball=miou(B), Bfg=miou(B, True))
    L = ["# Run 100, part A: SD 1.5 (paper 2 settings) in the scaling paper's setting (`PLAN.md`)\n",
         "Every present class given (from the label map); one map per class from our pipeline (one pass per word, R2 walk, "
         "guided filter); per-pixel argmax over the photo's classes, background where the top map is below the threshold; "
         "semantic mIoU over the classes plus background, pixels summed over the set, void excluded. Photo bootstrap "
         f"({a.boot}).\n",
         "| | " + " | ".join(f"{names[s]} ({R[s]['n']} photos)" for s in R) + " |", "|---|" + "---:|" * len(R)]

    def cell(s, ai, ti, fg=False):
        v = R[s]["fg" if fg else "all"][ai, ti]; b = R[s]["Bfg" if fg else "Ball"][:, ai, ti]
        return f"{100 * v:.1f} [{100 * np.percentile(b, 2.5):.1f}, {100 * np.percentile(b, 97.5):.1f}]"

    for ai, arm in enumerate(ARMS):
        lab = "NEGATE" if arm.startswith("new-g") else "no gate"
        L.append(f"| Ours SD 1.5, {lab}, threshold 0.55 (fixed) | " + " | ".join(cell(s, ai, I55) for s in R) + " |")
        best = {s: int(np.argmax(R[s]["all"][ai])) for s in R}
        L.append(f"| Ours SD 1.5, {lab}, best threshold per set (uses labels, as GoCA's sweep) | " +
                 " | ".join(f"{cell(s, ai, best[s])} (thr {THRS[best[s]]:g})" for s in R) + " |")
    for k, v in GOCA.items():
        L.append(f"| GoCA {k} (their paper, their photos and protocol) | " + " | ".join(f"{x:.1f}" for x, s in zip(v, SETS) if s in R) + " |")
    L += ["\n## Gate − no gate (same capture), threshold 0.55\n", "| | " + " | ".join(names[s] for s in R) + " |", "|---|" + "---:|" * len(R)]
    d = [f"{100 * (R[s]['all'][1, I55] - R[s]['all'][0, I55]):+.1f} [{100 * np.percentile(R[s]['Ball'][:, 1, I55] - R[s]['Ball'][:, 0, I55], 2.5):+.1f}, "
         f"{100 * np.percentile(R[s]['Ball'][:, 1, I55] - R[s]['Ball'][:, 0, I55], 97.5):+.1f}]" for s in R]
    L.append("| mIoU incl. background | " + " | ".join(d) + " |")
    L += ["\n## Foreground classes only (background excluded from the mean), threshold 0.55\n",
          "| | " + " | ".join(names[s] for s in R) + " |", "|---|" + "---:|" * len(R)]
    for ai, arm in enumerate(ARMS):
        L.append(f"| {'NEGATE' if arm.startswith('new-g') else 'no gate'} | " + " | ".join(cell(s, ai, I55, True) for s in R) + " |")
    L += ["\n## mIoU (incl. background) at every threshold\n", "| Arm | Set | " + " | ".join(f"{t:g}" for t in THRS) + " |",
          "|---|---|" + "---:|" * len(THRS)]
    for ai, arm in enumerate(ARMS):
        for s in R:
            L.append(f"| {arm} | {s} | " + " | ".join(f"{100 * v:.1f}" for v in R[s]["all"][ai]) + " |")
    txt = "\n".join(L) + "\n"; print(txt); OUT.mkdir(parents=True, exist_ok=True); (OUT / "result_sd15.md").write_text(txt)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("cap", "score", "report"))
    ap.add_argument("--src", choices=SETS); ap.add_argument("--shard", type=int, default=0); ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args(); {"cap": cap, "score": score, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
