#!/usr/bin/env python3
"""Run 72 (paper 2 component table, descriptive): one capture per item with three seeds.

Seeds (uniform module weights throughout):
  u-  no gate
  uM  per-module gate: each module gated by its own negative-contrast gate (MK4, gamma 1; no consensus)
  uL  low-resolution consensus gate (MK4-LR, gamma 1; paper 2's method)
Propagation from the same pass / generation (run 66's code, unchanged):
  V0 two self-attention steps; D1 one walk; R2 walk + two re-seeding rounds.
  Real photos: one t = 100 pass (run 66). Generated: the generation-time graph (run 66, paper 2's Table 2).
Scoring is run 66's jc_d166.score with D166_WORK=<this work dir> D166_GUIDED=V0,R2 D166_CRF=R2 D166_CRF_SEEDS=uL.

capture-real --set voc|coco ; capture-gen --set voc|coco ; report
"""
from __future__ import annotations

import argparse, json, math, os, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("D166_WORK", "/home/shafa/sg_comp/jc_d172")
import jc_d166 as D66  # noqa: E402

W = D66.W
OUT = ROOT / "runs/72_components"
UP = D66.UP
SEEDS = ("u-", "uM", "uL")
PROPS = ("seed", "V0", "D1", "R2")
VOC20 = {"aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow", "dining table", "dog", "horse",
         "motorbike", "person", "potted plant", "sheep", "sofa", "train", "tv"}


def save(o, maps, **extra):
    arr = np.stack([maps[p][i].float().cpu().numpy().reshape(64, 64) for i in range(len(SEEDS)) for p in PROPS])
    assert np.isfinite(arr).all()
    tmp = o.with_name(o.stem + ".tmp.npz")
    np.savez(tmp, maps=arr.astype(np.float16), names=np.array([f"{s}|{p}" for s in SEEDS for p in PROPS]), **extra)
    os.replace(tmp, o)


def check(o_ref, maps, tag):
    """First item: the uL arm against run 66's capture of the same item."""
    if not o_ref.exists():
        print(f"check {tag}: no run 66 file", flush=True); return
    z = np.load(o_ref); n = [str(x) for x in z["names"]]
    for p in ("seed", "R2"):
        d = np.abs(z["maps"][n.index(f"uL|{p}")].astype(np.float32).reshape(-1) - maps[p][SEEDS.index("uL")].float().cpu().numpy()).max()
        print(f"check {tag} uL|{p} vs run 66: max |diff| {d:.1e}", flush=True)


# ---------------------------------------------------------------- capture: real (run 66's capture_real + uM)
def capture_real(a):
    import torch
    from PIL import Image
    from src.segmentation.sg25_sa import _attention, _apply
    import jc_ours44 as O44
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
            S = torch.stack([R.make_seed(rec, w_u, None).float().reshape(-1),
                             R.make_seed(rec, w_u, R37.powered(base, Q, 1.0)).float().reshape(-1),
                             R.make_seed(rec, w_u, R37.powered(L, Q, 1.0)).float().reshape(-1)])
            S = D66.mmb(S); H64 = _attention(rec.grid_qk[64], 64)
            V0 = torch.stack([_apply(H64, _apply(H64, s)).mean(0).reshape(-1) for s in S])
            G = D66.graph([rec.pair_qk[m] for m in UP]); D1, R2 = D66.d1_r2(G, S); del G
            maps = {"seed": S, "V0": V0, "D1": D1, "R2": R2}
            if not checked:
                check(Path("/home/shafa/sg_comp/jc_d166") / f"cap_real_{a.set}" / f"{x['id']}.npz", maps, x["id"]); checked = True
            save(o, maps, cls=x["cls"], miss=len(Q) - len(base), area=float(x["area"]))
            print(f"[d172:{a.set}] {x['id']} {x['cls']} {time.perf_counter() - t0:.1f}s", flush=True)
            rec.clear(); del H64; torch.cuda.empty_cache()


# ---------------------------------------------------------------- capture: generated (run 66's capture_gen + uM)
def capture_gen(a):
    import torch
    import jc_d158 as D
    E = D.E; G38, G36, T, J, AB, M = E.G38, E.G36, E.T, E.J, E.AB, E.M
    rt = J.make_runtime(G36.MODEL); md = rt["modules"]; assert md[64] == UP[2]
    rt["recorder_class"].extra_sa = (md[16], md[32], UP[0], UP[1])
    FIT = torch.load(E.WORK / "fit.pt", weights_only=False); Sp = E.load_split("")
    out = W / f"cap_gen_{a.set}"; out.mkdir(parents=True, exist_ok=True); checked = False
    rows = [r for r in E.nr.rows(a.set) if r["image_id"] in Sp][a.shard::a.num_shards]
    rows = rows[:a.limit] if a.limit else rows
    with torch.no_grad():
        for row in rows:
            iid = row["image_id"]; o = out / f"{iid}.npz"
            if o.exists():
                continue
            t0 = time.perf_counter(); x = Sp[iid]; rec, sample = J.generate(rt, row, a.set); lab = AB.label(row)
            sa = {16: rec.multiscale_qk[md[16]], 32: rec.multiscale_qk[md[32]], 64: rec.sa_qk}
            pairs = list(rec.multiscale_qk[UP[0]]) + list(rec.multiscale_qk[UP[1]]) + list(rec.sa_qk); assert len(pairs) == 33
            Q = {m: q.to(E.DEV) for m, q in T.qbar(rec).items()}; Tw, Tu = G38.tsums(rec)
            mres = {m: math.isqrt(q.shape[0]) for m, q in Q.items()}; base = {}
            for m, q in Q.items():
                mo, C = E.profile_for(FIT, "H", iid, x, lab, m)
                if mo is not None and C is not None:
                    base[m] = M.g_multi(q, mo.to(E.DEV), C.to(E.DEV))
            lr = G36.consensus(base, {m: (1.0 if mres[m] < 64 else 0.0) for m in base})
            seeds = torch.stack([G38.make_seed(Tu), G38.make_seed(Tu, G38.powered(base, Q, E.GAMMA)),
                                 G38.make_seed(Tu, G38.powered(lr, Q, E.GAMMA))]).float()
            V0, _ = G38.propagate(sa, seeds); S = D66.mmb(seeds.reshape(len(SEEDS), -1))
            G = D66.graph(pairs); D1, R2 = D66.d1_r2(G, S); del G
            maps = {"seed": S, "V0": V0.reshape(len(SEEDS), -1), "D1": D1, "R2": R2}
            if not checked:
                check(Path("/home/shafa/sg_comp/jc_d166") / f"cap_gen_{a.set}" / f"{iid}.npz", maps, iid); checked = True
            save(o, maps, cls=lab, truth=np.asarray(sample.target_mask, bool), image=np.asarray(sample.generated_image, np.uint8),
                 half=x["half"], wi=x["wi"])
            print(f"[d172:gen-{a.set}] {iid} {lab} {time.perf_counter() - t0:.1f}s", flush=True)
            J.cleanup(rt, rec, sample); del pairs, sa; torch.cuda.empty_cache()


# ---------------------------------------------------------------- report
ROWS = [("Cross-attention seed", "u-|seed|raw"), ("+ re-seeded walk", "u-|R2|raw"), ("+ per-module gate", "uM|R2|raw"),
        ("+ low-res. consensus", "uL|R2|raw"), ("+ edge-aware filter (method)", "uL|R2|g"), ("DenseCRF instead of filter", "uL|R2|crf"),
        ("two self-attention steps", "uL|V0|raw"), ("walk without re-seeding", "uL|D1|raw"), ("two steps + edge-aware filter", "uL|V0|g")]
CONTRASTS = [("re-seeded walk − seed (no gate)", "u-|R2|raw", "u-|seed|raw"), ("per-module gate − no gate", "uM|R2|raw", "u-|R2|raw"),
             ("consensus − per-module gate", "uL|R2|raw", "uM|R2|raw"), ("filter − none", "uL|R2|g", "uL|R2|raw"),
             ("DenseCRF − filter", "uL|R2|crf", "uL|R2|g"), ("re-seeded walk − two steps", "uL|R2|raw", "uL|V0|raw"),
             ("re-seeded walk − one walk", "uL|R2|raw", "uL|D1|raw"), ("method − two steps + filter", "uL|R2|g", "uL|V0|g")]


def report(a):
    import jc_score44 as S44
    from jc_ladder70 import Set
    T55 = S44.T55; at = lambda v: v[T55] if v.ndim == 2 else v
    cols = []
    for dom, s, nm, sub in (("gen", "voc", "VOC-Sim", None), ("gen", "coco", "COCO-Cap", None), ("real", "coco", "COCO, VOC classes", True),
                            ("real", "coco", "COCO, other 60", False), ("real", "voc", "VOC val", None)):
        fs = sorted(f for f in (W / f"scores_{dom}_{s}").glob("*.npz") if ".tmp" not in f.name)
        Z = [np.load(f) for f in fs]
        if sub is not None:
            Z = [z for z in Z if (str(z["cls"]) in VOC20) == sub]
        if not Z: continue
        S = Set(np.array([str(z["cls"]) for z in Z]), np.array([str(z["img"]) for z in Z]), a.boot)
        get = lambda k, Z=Z: np.stack([at(z[k]) for z in Z]) if k in Z[0].files else None
        cols.append((nm, S, get, len(Z), len(set(str(z["cls"]) for z in Z))))
    hdr = "| | " + " | ".join(c[0] for c in cols) + " |"; sep = "|---|" + "---:|" * len(cols)
    L = ["# Run 72: paper 2 component table (`PLAN.md`)\n",
         f"Class-macro mIoU at 0.55; paired image / photo bootstrap ({a.boot}). One capture per item; every row of a column is from it. "
         + "; ".join(f"{c[0]}: {c[3]} items, {c[4]} classes" for c in cols) + ".\n", "## 1. mIoU\n", hdr, sep]
    for lab, k in ROWS:
        L.append(f"| {lab} | " + " | ".join(f"{S.miou(get(k)):.3f}" if get(k) is not None else "—" for _, S, get, _, _ in cols) + " |")
    L += ["\n## 2. Differences [95%]\n", hdr, sep]
    for lab, k1, k2 in CONTRASTS:
        cells = []
        for _, S, get, _, _ in cols:
            v1, v2 = get(k1), get(k2)
            cells.append("{:+.3f} [{:+.3f}, {:+.3f}]".format(*S.delta(v1, v2)) if v1 is not None and v2 is not None else "—")
        L.append(f"| {lab} | " + " | ".join(cells) + " |")
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"result{a.tag}.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    for c in ("capture-real", "capture-gen"):
        p = sp.add_parser(c); p.add_argument("--set", required=True, choices=["voc", "coco"])
        p.add_argument("--shard", type=int, default=0); p.add_argument("--num-shards", type=int, default=1); p.add_argument("--limit", type=int, default=0)
    p = sp.add_parser("report"); p.add_argument("--boot", type=int, default=2000); p.add_argument("--tag", default="")
    a = ap.parse_args(); {"capture-real": capture_real, "capture-gen": capture_gen, "report": report}[a.cmd](a)
