#!/usr/bin/env python3
"""Run 57: run 54's D1 (confirmed in run 56) on the real benchmarks of run 44 (runs/57_d1_real/PREREG.md; env trdp).

Same items, profiles, pass and seed as run 44's ours (jc_ours44.capture). From the same pass, both spreading steps:
  V0    ours (frozen): two head-wise steps x <- H x on the 64 x 64 self-attention, head mean
  D1    run 54's D1 (frozen): G = mean over up_blocks.3.attentions.0/1/2 attn1 of softmax(q k^T / (0.6 sqrt(d)));
        r = sum_{n=1..60} 0.9^n G^n s, head-wise, head mean
Seeds u- (no gate) and uL (MK4-LR, gamma 1). Read-out min-max, fixed 0.55 (raw primary); DenseCRF R2 at 0.55 for uL.

capture (GPU) --set voc|context|coco [--shard k --num-shards n]  -> <W>/cap_<set>/<item id>.npz
score   (CPU) --set ...                                            -> <W>/scores_<set>/<item id>.npz
report  (CPU)                                                      -> runs/57_d1_real/result.md
"""
from __future__ import annotations

import argparse, json, math, os, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import jc_ours44 as O44  # noqa: E402
from jc_real44 import WORK as W44, VOC20  # noqa: E402

W = Path(os.environ.get("D157_WORK", str(W44 / "d157")))
OUT = ROOT / "runs/57_d1_real"
TAU, ALPHA, NIT = 0.6, 0.9, 60
UP = [f"up_blocks.3.attentions.{i}.transformer_blocks.0.attn1" for i in range(3)]
SEEDS = ("u-", "uL")
MAPS = tuple(f"{s}|{p}" for s in SEEDS for p in ("seed", "V0", "D1"))
SMALL = 0.05
COLS = [("voc", "PASCAL VOC (20)"), ("context", "PASCAL Context (59)"), ("coco", "COCO-Object (80)")]


def d1(pair, s):
    import torch
    H = 0
    for m in UP:
        q, k = (t.float() for t in pair[m])
        H = H + torch.softmax(torch.bmm(q, k.transpose(1, 2)) / (TAU * math.sqrt(q.shape[-1])), dim=-1)
    H = H / len(UP)
    x = s.float().reshape(1, -1).expand(H.shape[0], -1).contiguous(); r = torch.zeros_like(x)
    for n in range(1, NIT + 1):
        x = torch.bmm(H, x.unsqueeze(-1)).squeeze(-1); r += (ALPHA ** n) * x
    return r.mean(0).reshape(64, 64)


def capture(a):
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from src.segmentation.sg25_sa import _attention, _apply
    R, R37, G36, M, DEV = O44.R, O44.R37, O44.G36, O44.M, O44.DEV
    pipe, rec = R.load(); Wm = R.word_map()
    P42 = torch.load(O44.O.WORK / "fit.pt", weights_only=False)["fit"]["20"]
    P44 = torch.load(O44.WORK / "fit44.pt", weights_only=False)["fit"] if a.set == "context" else {"mo": {}, "neg": {}}
    P = M.to_dev({"mo": {**P42["mo"], **P44["mo"]}, "neg": {**P42["neg"], **P44["neg"]}})
    it = [x for x in json.loads((W44 / "items.json").read_text())[a.set] if x["primary"]][a.shard::a.num_shards]
    if a.limit:
        it = it[:a.limit]
    out = W / f"cap_{a.set}"; out.mkdir(parents=True, exist_ok=True); checked = False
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
            B = {"M": base, "L": G36.consensus(base, {m: (1.0 if res[m] < 64 else 0.0) for m in base}) if base else {}}
            H64 = _attention(rec.grid_qk[64], 64); maps = {}
            for nm in SEEDS:
                gd = None if nm == "u-" else R37.powered(B[nm[1:]], Q, 1.0)
                s = R.make_seed(rec, w_u, gd); u = _apply(H64, s.float().reshape(-1))
                maps[f"{nm}|seed"] = s; maps[f"{nm}|V0"] = _apply(H64, u).mean(0).reshape(64, 64)
                maps[f"{nm}|D1"] = d1(rec.pair_qk, s)
            if not checked:
                f44 = O44.WORK / f"cap_{a.set}" / f"{x['id']}.npz"
                if f44.exists():
                    z = np.load(f44); n44 = [str(n) for n in z["names"]]
                    d = float(np.abs(z["maps"][n44.index("uL|V0")].astype(np.float32) - maps["uL|V0"].float().cpu().numpy()).max())
                    print(f"check {x['id']}: uL|V0 vs run 44's saved map, max |diff| {d:.1e} (run 44's GPU may differ)", flush=True)
                # D1 at temperature 1 with alpha -> its first two terms reproduces V0's direction (sanity of the recursion)
                q, k = rec.grid_qk[64]; Hq = torch.softmax(torch.bmm(q.float(), k.float().transpose(1, 2)) / math.sqrt(q.shape[-1]), -1)
                dh = float((Hq - H64).abs().max()); print(f"check: temperature-1 attention vs _attention, max |diff| {dh:.1e}", flush=True)
                assert dh < 1e-5; del Hq; checked = True
            arr = np.stack([maps[k].float().cpu().numpy() for k in MAPS])
            if not np.isfinite(arr).all():
                raise ValueError(f"non-finite map for {x['id']}")
            tmp = o.with_name(o.stem + ".tmp.npz")
            np.savez(tmp, maps=arr.astype(np.float16), names=np.array(MAPS), cls=x["cls"], key=key, word=word,
                     miss=len(Q) - len(base), area=float(x["area"]))
            os.replace(tmp, o)
            print(f"[d157:{a.set}] {x['id']} {x['cls']} miss {len(Q) - len(base)} {time.perf_counter() - t0:.1f}s", flush=True)
            rec.clear(); del H64
            torch.cuda.empty_cache()


def score_one(job):
    s, x, o = job; o = Path(o)
    if o.exists():
        return
    import torch
    torch.set_num_threads(1)
    import jc_score44 as S44
    from PIL import Image
    from src.segmentation.ovam_full import _import_densecrf, apply_ovam_densecrf
    st, cc, THR, T55 = S44.st, S44.cc, S44.THR, S44.T55
    truth, valid, other = S44.truth_of(s, x); hw = truth.shape; res = {"cls": x["cls"], "img": str(x["img"]), "area": x["area"]}
    p = ROOT / "datasets/coco2017" / x["path"] if s == "coco" else ROOT / x["path"]
    rgb = None
    z = np.load(W / f"cap_{s}" / f"{x['id']}.npz")
    for i, nm in enumerate(str(n) for n in z["names"]):
        v = st.up(st.mm(z["maps"][i].astype(np.float32)), hw)
        res[f"{nm}|raw"] = cc.counts(v[None] >= THR[:, None, None], truth, valid, other)
        if nm in ("uL|V0", "uL|D1"):
            _import_densecrf(st.CRF_SITE)
            if rgb is None:
                rgb = np.asarray(Image.open(p).convert("RGB"), np.uint8)
            res[f"{nm}|crf"] = cc.counts(apply_ovam_densecrf(rgb, v >= THR[T55], st.CRF_SITE).astype(bool)[None], truth, valid, other)[0]
    tmp = o.with_name(o.stem + ".tmp.npz"); np.savez(tmp, **res); os.replace(tmp, o)


def score(a):
    from multiprocessing import get_context
    X = [x for x in json.loads((W44 / "items.json").read_text())[a.set] if x["primary"]]
    X = [x for x in X if (W / f"cap_{a.set}" / f"{x['id']}.npz").exists()]
    out = W / f"scores_{a.set}"; out.mkdir(parents=True, exist_ok=True)
    jobs = [(a.set, x, str(out / f"{x['id']}.npz")) for x in X][a.shard::a.num_shards]
    if a.limit:
        jobs = jobs[:a.limit]
    with get_context("fork").Pool(a.workers) as p:
        for _ in p.imap_unordered(score_one, jobs, chunksize=8):
            pass
    print(f"scored {len(jobs)} items of {a.set}", flush=True)


def load(s, tag):
    fs = sorted(f for f in (W / f"scores_{s}").glob("*.npz") if not f.stem.endswith(".tmp")); Z = [np.load(f) for f in fs]
    S = {"id": np.array([f.stem for f in fs]), "cls": np.array([str(z["cls"]) for z in Z]), "grp": np.array([str(z["img"]) for z in Z]),
         "area": np.array([float(z["area"]) for z in Z])}
    for k in sorted({k for z in Z for k in z.files if "|" in k}):
        S[k] = np.stack([z[k] for z in Z])
    # run 44's baselines on the same items (descriptive)
    S44 = {}
    for i, xid in enumerate(S["id"]):
        f = W44 / f"scores_{s}" / f"{xid}.npz"
        if f.exists():
            z = np.load(f)
            for k in ("nerve|own", "iseg|own", "ours:uL|V0|raw"):
                if k in z.files:
                    S44.setdefault(k, {})[i] = z[k]
    for k, d in S44.items():
        if len(d) == len(S["id"]):
            S[f"r44:{k}"] = np.stack([d[i] for i in range(len(S["id"]))])
    return S


def report(a):
    import jc_score44 as S44
    O, T55 = S44.O, S44.T55
    L = []; w = L.append
    f3 = lambda d: f"{d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]"
    sub = lambda S, sel: {k: (v[sel] if isinstance(v, np.ndarray) and len(v) == len(sel) else v) for k, v in S.items()}
    P = lambda S, k: S[k][:, T55] if S[k].ndim == 3 else S[k]
    E = {}
    for s, _ in COLS:
        S = load(s, a.tag); n = sum(x["primary"] for x in json.loads((W44 / "items.json").read_text())[s])
        if not a.tag and len(S["id"]) != n:
            raise SystemExit(f"{s}: {len(S['id'])} scored of {n}")
        E[s] = S
    def dif(S, x, y, B=None):
        if len(S["id"]) == 0:
            return (float("nan"),) * 3
        B = B or O.Boot(S, a.boot); A, C = B.stat(P(S, x)), B.stat(P(S, y))
        return A[0] - C[0], float(np.percentile(A[1] - C[1], 2.5)), float(np.percentile(A[1] - C[1], 97.5))
    w("# Run 57: run 54's D1 on the real benchmarks (`PREREG.md`)\n")
    w("Run 44's items, profiles and pass; V0 and D1 from the same pass. Class-macro mIoU at 0.55 (raw), 95% paired photo "
      f"bootstrap ({a.boot}). " + ", ".join(f"{n}: {len(E[s]['id'])} items ({len(set(E[s]['grp']))} photos)" for s, n in COLS) + ".\n")
    w("## 1. Primary: D1 − V0 (uL, raw 0.55)\n")
    w("| Column | V0 | D1 | Δ [95%] | small (< 5%) | not small | reading |\n|---|---:|---:|---|---|---|---|")
    verdict = []
    for s, nm in COLS:
        S = E[s]; B = O.Boot(S, a.boot); d = dif(S, "uL|D1|raw", "uL|V0|raw", B)
        sm, ns = S["area"] < SMALL, S["area"] >= SMALL
        ds = dif(sub(S, sm), "uL|D1|raw", "uL|V0|raw") if sm.any() else (np.nan,) * 3
        dn = dif(sub(S, ns), "uL|D1|raw", "uL|V0|raw") if ns.any() else (np.nan,) * 3
        rd = "**helps**" if d[1] > 0 else "**hurts**" if d[2] < 0 else "not resolved"; verdict.append(rd)
        w(f"| {nm} | {B.stat(P(S, 'uL|V0|raw'))[0]:.3f} | {B.stat(P(S, 'uL|D1|raw'))[0]:.3f} | {f3(d)} | {f3(ds)} | {f3(dn)} | {rd} |")
    nh = sum(v == "**helps**" for v in verdict); nb = sum(v == "**hurts**" for v in verdict)
    w(f"\n**Decision (PREREG 4): {'TRANSFERS' if nh >= 2 and nb == 0 else 'does not transfer'}** ({nh} of 3 columns help, {nb} hurt).\n")
    w("## 2. Secondary and descriptive\n")
    w("| Contrast | " + " | ".join(n for _, n in COLS) + " |\n|---|" + "---|" * len(COLS))
    rows = [("D1 − V0, + DenseCRF (uL)", "uL|D1|crf", "uL|V0|crf"), ("D1 − V0, no gate", "u-|D1|raw", "u-|V0|raw"),
            ("gate with D1 (uL − u-)", "uL|D1|raw", "u-|D1|raw"), ("D1 − NERVE", "uL|D1|raw", "r44:nerve|own"),
            ("D1 − iSeg", "uL|D1|raw", "r44:iseg|own"), ("V0 here − V0 in run 44", "uL|V0|raw", "r44:ours:uL|V0|raw")]
    for lab, x, y in rows:
        w(f"| {lab} | " + " | ".join(f3(dif(E[s], x, y)) if x in E[s] and y in E[s] else "—" for s, _ in COLS) + " |")
    w("\n## 3. mIoU\n")
    w("| Map | " + " | ".join(n for _, n in COLS) + " |\n|---|" + "---:|" * len(COLS))
    for k in ("uL|V0|raw", "uL|D1|raw", "uL|V0|crf", "uL|D1|crf", "u-|V0|raw", "u-|D1|raw", "uL|seed|raw",
              "r44:nerve|own", "r44:iseg|own"):
        w(f"| {k} | " + " | ".join(f"{O.Boot(E[s], 1).stat(P(E[s], k))[0]:.3f}" if k in E[s] else "—" for s, _ in COLS) + " |")
    w("\n## 4. Subsets (descriptive): D1 − V0 (uL, raw)\n")
    for s, nm, f in (("context", "Context, 20 VOC classes", lambda c: c in VOC20), ("context", "Context, other 39", lambda c: c not in VOC20),
                     ("coco", "COCO-Object, 20 VOC classes", lambda c: c in VOC20), ("coco", "COCO-Object, other 60", lambda c: c not in VOC20)):
        sel = np.array([f(c) for c in E[s]["cls"]])
        w(f"- {nm} ({int(sel.sum())} items): {f3(dif(sub(E[s], sel), 'uL|D1|raw', 'uL|V0|raw'))}")
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"result{a.tag}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    for c in ("capture", "score"):
        p = sp.add_parser(c); p.add_argument("--set", required=True, choices=["voc", "context", "coco"])
        p.add_argument("--shard", type=int, default=0); p.add_argument("--num-shards", type=int, default=1)
        p.add_argument("--limit", type=int, default=0); p.add_argument("--workers", type=int, default=16)
    p = sp.add_parser("report"); p.add_argument("--boot", type=int, default=2000); p.add_argument("--tag", default="")
    a = ap.parse_args(); {"capture": capture, "score": score, "report": report}[a.cmd](a)
