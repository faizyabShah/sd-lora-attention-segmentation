#!/usr/bin/env python3
"""Run 82 (env trdp): our SD 1.5 consensus gate on the released CLIP segmentors (runs/82_clip_released_gate/PLAN.md).

prep   (CPU) per column: photos (run 44 order) with their primary items and each method's class label -> <W>/items_<set>.json
gate   (GPU) [--shard k --num-shards n] per primary item: one SD 1.5 pass as NEGATE (t = 100, "A photograph of a <word>"),
       consensus gate G (mean of the bilinear-upsampled gates of the modules below 64 x 64, clamped to [0, 1]) -> <W>/gate/<set>/<id>.npz
[jc_clip82.py run in env clipseg: released pipelines, ungated and gated item masks]
score  (CPU) per item: tp / fp / fn / tn of <r>|own (ungated, this run), <r>|gate, <r>|run44   -> <W>/scores_<set>/<id>.npz
report (CPU)                                                                                   -> runs/82_clip_released_gate/result.md
--photos N (prep): only the first N photos per column (smoke).
"""
from __future__ import annotations

import argparse, json, math, os, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
W = Path(os.environ.get("LAB82_WORK", "/home/shafa/sg_comp/jc_clip82"))
OUT = ROOT / "runs/82_clip_released_gate"
SETS = ("voc", "context", "coco")
CLIPS = ("sclip", "clearclip", "naclip", "proxyclip")
NAMES = {"sclip": "SCLIP", "clearclip": "ClearCLIP", "naclip": "NACLIP", "proxyclip": "ProxyCLIP"}
COLS = {"voc": "PASCAL VOC (20)", "context": "PASCAL Context (59)", "coco": "COCO-Object (80)"}
TABLE2 = {"voc": 74.9, "context": 47.2, "coco": 52.8}        # NEGATE, paper Table 2 (different capture; reference only)


def prep(a):
    import jc_score44 as S44
    from jc_real44 import WORK as W44
    X = json.loads((W44 / "items.json").read_text()); W.mkdir(parents=True, exist_ok=True)
    for s in SETS:
        tabs = S44.names_tables(s); assert all(r in tabs for r in CLIPS), (s, list(tabs))
        ph = {}
        for x in X[s]:
            if x["primary"]:
                ph.setdefault(str(x["img"]), {"img": str(x["img"]), "path": str(ROOT / "datasets/coco2017" / x["path"]) if s == "coco" else str(ROOT / x["path"]),
                                              "items": []})["items"].append({"id": x["id"], "cls": x["cls"], "label": {r: S44.label_of(tabs[r], s, x["cls"]) for r in CLIPS}})
        P = [ph[k] for k in sorted(ph)][: a.photos or None]          # run 44 order (jc_clip44.photos sorts by key)
        (W / f"items_{s}.json").write_text(json.dumps(P))
        print(f"prep {s}: {len(P)} photos, {sum(len(p['items']) for p in P)} items", flush=True)


def gate(a):
    import torch
    import torch.nn.functional as F
    from PIL import Image
    import jc_ours44 as O44
    R, R37, M, DEV = O44.R, O44.R37, O44.M, O44.DEV
    pipe, rec = R.load(); Wm = R.word_map()
    P42 = torch.load(O44.O.WORK / "fit.pt", weights_only=False)["fit"]["20"]
    P44 = torch.load(O44.WORK / "fit44.pt", weights_only=False)["fit"] if a.set == "context" else {"mo": {}, "neg": {}}
    P = M.to_dev({"mo": {**P42["mo"], **P44["mo"]}, "neg": {**P42["neg"], **P44["neg"]}})
    Ph = json.loads((W / f"items_{a.set}.json").read_text())
    it = [(p, x) for p in Ph for x in p["items"]][a.shard::a.num_shards]
    out = W / "gate" / a.set; out.mkdir(parents=True, exist_ok=True); nmiss = 0
    with torch.no_grad():
        for p, x in it:
            o = out / f"{x['id']}.npz"
            if o.exists():
                continue
            t0 = time.perf_counter(); key, word = O44.keyword(a.set, x["cls"], Wm)
            R.one_pass(pipe, rec, np.asarray(Image.open(p["path"]).convert("RGB")), f"A photograph of a {word}", word)
            Q = R.qbar(rec); res = {m: math.isqrt(q.shape[0]) for m, q in Q.items()}
            base = {m: g for m, q in Q.items() if (g := R37.g_mk4(P, key, m, q)) is not None}
            low = [m for m in base if res[m] < 64]
            if low:
                G = (sum(F.interpolate(base[m].float().view(1, 1, res[m], res[m]), size=(64, 64), mode="bilinear", align_corners=False)[0, 0]
                         for m in low) / len(low)).clamp(0, 1).cpu().numpy()
            else:
                G = np.ones((64, 64), np.float32); nmiss += 1
            assert np.isfinite(G).all()
            tmp = o.with_name(o.stem + ".tmp.npz"); np.savez(tmp, g=G.astype(np.float16), nlow=len(low), word=word); os.replace(tmp, o)
            print(f"[gate82:{a.set}] {x['id']} {x['cls']} low {len(low)} mean {G.mean():.3f} {time.perf_counter() - t0:.2f}s", flush=True)
            rec.clear()
    print(f"[gate82:{a.set}] done shard {a.shard}; items without a gate: {nmiss}", flush=True)


def score_one(job):
    s, x, x44, img, o = job
    o = Path(o)
    if o.exists():
        return
    import jc_score44 as S44
    from jc_real44 import WORK as W44
    truth, valid, other = S44.truth_of(s, x44); cc = S44.cc
    cnt = lambda m: cc.counts(np.asarray(m, bool)[None], truth, valid, other)[0]
    res = {"cls": x["cls"], "img": img}
    for r in CLIPS:
        f = W / f"clip_{r}" / s / f"{img}.npz"
        if not f.exists():
            continue
        z = np.load(f); lab = x["label"][r]; pred = z["pred"]; k = [str(i) for i in z["ids"]].index(x["id"])
        H, Wd = pred.shape; g = np.unpackbits(z["gmask"][k])[: H * Wd].reshape(H, Wd).astype(bool)
        own = pred == lab; res[f"{r}|own"] = cnt(own); res[f"{r}|gate"] = cnt(g)
        f44 = W44 / f"clip_{r}" / s / f"{img}.npz"
        if f44.exists():
            p44 = np.load(f44)["pred"] == lab; res[f"{r}|run44"] = cnt(p44); res[f"{r}|same44"] = np.array(bool((p44 == own).all())); res[f"{r}|diff44"] = np.array(float((p44 != own).mean()))
        res[f"{r}|exact"] = np.array(bool(z["exact"]))
    tmp = o.with_name(o.stem + ".tmp.npz"); np.savez(tmp, **res); os.replace(tmp, o)


def score(a):
    from multiprocessing import get_context
    from jc_real44 import WORK as W44
    X44 = {x["id"]: x for v in json.loads((W44 / "items.json").read_text()).values() if isinstance(v, list) for x in v}
    for s in SETS:
        Ph = json.loads((W / f"items_{s}.json").read_text()); out = W / f"scores_{s}"; out.mkdir(parents=True, exist_ok=True)
        jobs = [(s, x, X44[x["id"]], p["img"], str(out / f"{x['id']}.npz")) for p in Ph for x in p["items"]]
        with get_context("fork").Pool(a.workers) as pool:
            for _ in pool.imap_unordered(score_one, jobs, chunksize=8):
                pass
        print(f"scored {len(jobs)} {s} items", flush=True)


def report(a):
    import jc_ov42 as O
    from jc_real44 import VOC20
    L = []; w = L.append
    f3 = lambda d: f"{d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]"
    rd = lambda d: "helps" if d[1] > 0 else "hurts" if d[2] < 0 else "not resolved"
    E = {}
    for s in SETS:
        Ph = json.loads((W / f"items_{s}.json").read_text()); n = sum(len(p["items"]) for p in Ph)
        fs = sorted(f for f in (W / f"scores_{s}").glob("*.npz") if not f.stem.endswith(".tmp")); Z = [np.load(f) for f in fs]
        if len(Z) != n:
            raise SystemExit(f"{s}: {len(Z)} scored of {n}")
        S = {"cls": np.array([str(z["cls"]) for z in Z]), "grp": np.array([str(z["img"]) for z in Z])}
        for k in sorted({k for z in Z for k in z.files if "|" in k}):
            if not all(k in z.files for z in Z):
                raise SystemExit(f"{s}: {k} missing on {sum(k not in z.files for z in Z)} items")
            S[k] = np.stack([z[k] for z in Z])
        E[s] = S
    def block(S, B):
        st = lambda k: B.stat(S[k])
        def dif(x, y):
            A, C = st(x), st(y); return A[0] - C[0], float(np.percentile(A[1] - C[1], 2.5)), float(np.percentile(A[1] - C[1], 97.5))
        return st, dif
    w("# Run 82: our gate on the released CLIP segmentors (`PLAN.md`)\n")
    w("Run 44's real-photo items. Each method runs as released; **gated** = only the queried class's probability map multiplied by "
      "the SD 1.5 low-resolution consensus gate, then the released post-processing. Ungated and gated from the same forward pass. "
      f"Class-macro mIoU; 95% paired photo bootstrap ({a.boot} samples). Items: "
      + ", ".join(f"{COLS[s]} {len(E[s]['cls'])} ({len(set(E[s]['grp']))} photos)" for s in SETS) + ".\n")
    w("## 1. Gated − ungated\n")
    w("| Method | " + " | ".join(f"{COLS[s]}" for s in SETS) + " |\n|---|" + "---|" * len(SETS))
    rows = {}
    for s in SETS:
        B = O.Boot(E[s], a.boot); rows[s] = block(E[s], B)
    for r in CLIPS:
        w(f"| {NAMES[r]} | " + " | ".join(f"{rows[s][0](f'{r}|own')[0]:.3f} → {rows[s][0](f'{r}|gate')[0]:.3f}: {f3(rows[s][1](f'{r}|gate', f'{r}|own'))} {rd(rows[s][1](f'{r}|gate', f'{r}|own'))}"
                                    for s in SETS) + " |")
    w(f"| NEGATE (paper Table 2, other capture; reference) | " + " | ".join(f"{TABLE2[s] / 100:.3f}" for s in SETS) + " |")
    w("\n## 2. Subsets (descriptive)\n")
    w("| Method | Subset | items | ungated | gated | Δ [95%] |\n|---|---|---:|---:|---:|---|")
    for s, nm, fn in (("context", "Context, 20 VOC classes", lambda c: c in VOC20), ("context", "Context, other 39", lambda c: c not in VOC20),
                      ("coco", "COCO, 20 VOC classes", lambda c: c in VOC20), ("coco", "COCO, other 60", lambda c: c not in VOC20)):
        S = E[s]; sel = np.array([fn(c) for c in S["cls"]])
        S2 = {k: (v[sel] if isinstance(v, np.ndarray) and len(v) == len(sel) else v) for k, v in S.items()}
        st, dif = block(S2, O.Boot(S2, a.boot))
        for r in CLIPS:
            w(f"| {NAMES[r]} | {nm} | {int(sel.sum())} | {st(f'{r}|own')[0]:.3f} | {st(f'{r}|gate')[0]:.3f} | {f3(dif(f'{r}|gate', f'{r}|own'))} |")
    w("\n## 3. Checks\n")
    w("| Method | Column | exact released post-processing (photos) | ungated mIoU, this run | run 44 | items identical to run 44 | mean pixels differing |\n|---|---|---|---:|---:|---:|---:|")
    for s in SETS:
        S = E[s]
        for r in CLIPS:
            ex = S[f"{r}|exact"]; same = S[f"{r}|same44"] if f"{r}|same44" in S else None
            w(f"| {NAMES[r]} | {COLS[s]} | {int(ex.sum())}/{len(ex)} items | {rows[s][0](f'{r}|own')[0]:.3f} | "
              f"{rows[s][0](f'{r}|run44')[0]:.3f} | {'—' if same is None else f'{same.mean():.3f}'} | {'%.2e' % S[r + '|diff44'].mean() if r + '|diff44' in S else '—'} |")
    Ph = {s: json.loads((W / f"items_{s}.json").read_text()) for s in SETS}
    miss = {s: sum(int(np.load(W / "gate" / s / f"{x['id']}.npz")["nlow"]) == 0 for p in Ph[s] for x in p["items"]) for s in SETS}
    w(f"\nItems without a gate (G = 1): {miss}.")
    w("\nNothing here is promoted into NEGATE; this measures the gate as a plug-in.")
    o = OUT / ("result.md" if not a.tag else f"result{a.tag}.md"); o.write_text("\n".join(L) + "\n"); print("wrote", o)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("prep"); p.add_argument("--photos", type=int, default=0)
    p = sp.add_parser("gate"); p.add_argument("--set", required=True, choices=SETS); p.add_argument("--shard", type=int, default=0); p.add_argument("--num-shards", type=int, default=1)
    p = sp.add_parser("score"); p.add_argument("--workers", type=int, default=8)
    p = sp.add_parser("report"); p.add_argument("--boot", type=int, default=2000); p.add_argument("--tag", default="")
    a = ap.parse_args(); {"prep": prep, "gate": gate, "score": score, "report": report}[a.cmd](a)
