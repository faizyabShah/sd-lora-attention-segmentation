#!/usr/bin/env python3
"""Run 118 (runs/118_caption_fix_full/PLAN.md): run 114's full SD 1.5 table pipeline with the run 117 reference photos
(corrected caption rules), plus an `old` arm (the method with the run 93 / 94 profiles) in the same capture.

Run 114's code (jc_d114) with the reference-photo paths redirected to <REF> = jc_ref117:
  run 92 profile queries, run 93 fits (head p5q1F from run 117; head p5q1N and raw p5q1F added here as s3_m*.pt),
  context-negative dump and 100-photo positives over the new photos, 5 / 100-photo profiles from the new ranks.
fit3    (GPU) --mods        head p5q1N + raw p5q1F fits on the new photos (noF / nohead arms)  -> <REF>/sd15/t100/fit/s3_m*.pt
ctxdump / prof100 / fit     as run 114, new photos                                             -> <W>/ctx, p100, fit
eval    (GPU) --src         run 114 arms + `old`                                               -> <W>/cap_<dom>_<set>/
score:  run 66's scorer, D166_WORK=<W> D166_GUIDED=V0,R2 D166_CRF=V0,R2 D166_CRF_SEEDS=ours
report  (CPU)               run 114 tables (new photos) + the registered primary new − old     -> OUT/result.md
"""
from __future__ import annotations

import argparse, os, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import jc_d114 as D                                                       # noqa: E402
import jc_sd92 as S92                                                     # noqa: E402
import jc_sd93 as S93                                                     # noqa: E402

CACHE = Path("/home/shafa/sg_comp")
REF = Path(os.environ.get("REF117_WORK", str(CACHE / "jc_ref117")))
W = Path(os.environ.get("D118_WORK", str(CACHE / "jc_d118")))
OLD93, OLD92 = S93.W, S93.W92
D.W = W; D.OUT = ROOT / "runs/118_caption_fix_full"; D.W92 = REF; S92.W90 = REF; S93.W = REF; S93.W92 = REF
D.REAL_ARMS = D.REAL_ARMS + ("old",); D.FULL_PROPS = D.FULL_PROPS + ("old",)
BB, T, FIT = D.BB, D.T, D.FIT
COLS5 = ("VOC-Sim", "COCO-Cap", "VOC val", "Context", "COCO")


class _RefWork:                                   # run 42's ranked-photo file -> the run 117 one, inside prof100 / fit only
    def __enter__(self):
        import jc_ov42 as O
        self.O, self.w = O, O.WORK; O.WORK = REF

    def __exit__(self, *e):
        self.O.WORK = self.w


def fit3(a):
    S93.fit_list = lambda bb, stage: [("head", "p5q1N"), ("raw", "p5q1F")]
    a.stage = 3; a.bb = BB; S93.fit(a)


def prof100(a):
    with _RefWork():
        D.prof100(a)


def fit(a):
    with _RefWork():
        D.fit(a)


class Fits118(D.Fits114):
    def __init__(self):
        super().__init__()
        S93.W, S93.W92 = OLD93, OLD92
        try:
            self.old = S93.Fits(BB, {(T, "head", FIT)})[(T, "head", FIT)]
        finally:
            S93.W, S93.W92 = REF, REF
        assert any(not __import__("torch").equal(self.old["mo"][k], self.head["mo"][k]) for k in list(self.head["mo"])[:20] if k in self.old["mo"])


_gates = D.gates


def gates(fits, arm, key, low, U, H):
    if arm != "old":
        return _gates(fits, arm, key, low, U, H)
    h = fits.head; fits.head = fits.old
    try:
        return _gates(fits, "ours", key, low, U, H)
    finally:
        fits.head = h


D.gates = gates


def eval_(a):
    """run 114's eval loop; Context gets n / ours / old; identity checks: n and old seeds vs run 94's capture."""
    import torch
    import jc_realvoc as R
    pipe, rec = S93.backbone(BB); fits = Fits118(); Wm = R.word_map()
    dom = "real" if a.src in ("voc", "coco", "context") else "gen"; s = a.src if dom == "real" else a.src[1:]
    arms = ("n", "ours", "old") if a.src == "context" else D.REAL_ARMS + (D.TOK_ARMS if dom == "gen" else ())
    released = np.load(D.TOKENS, allow_pickle=True).item() if dom == "gen" else None
    if released is not None:
        with torch.inference_mode():
            empty = pipe.tokenizer("", return_tensors="pt").input_ids.to(pipe.device); sot = pipe.text_encoder(empty)[0][0, 0].float()
    out = W / f"cap_{dom}_{s}"; out.mkdir(parents=True, exist_ok=True); ref = D.W94 / BB / "eval" / f"cap_{dom}_{s}"; nchk = 0
    for x in S92.eval_items(a):
        o = out / f"{x['id']}.npz"
        if o.exists():
            continue
        t0 = time.perf_counter(); img, key, word, cls = S92.eval_image(a.src, x, Wm); tok = None
        if released is not None:
            tk = released.get(cls.replace(" ", "-"))
            assert tk is not None, cls
            tok = torch.stack((sot, torch.from_numpy(np.asarray(tk, np.float32)).to(pipe.device)))[None]
        res = D.compute(pipe, rec, fits, img, key, word, arms, tok)
        names = [f"{k}|{p}" for k in arms for p in ("seed", "V0", "D1", "R2") if p in res[k]]
        arr = np.stack([res[n.split("|")[0]][n.split("|")[1]].float().cpu().numpy().reshape(64, 64) for n in names]); assert np.isfinite(arr).all()
        extra = {"cls": cls, "nogate": np.array(res["_nogate"], dtype="U8")}
        if dom == "real":
            extra["area"] = float(x["area"])
        else:
            z = np.load(x["gen"]); extra.update(truth=z["truth"], image=z["image"], half=z["half"], wi=z["wi"])
        if nchk < 5 and (ref / f"{x['id']}.npz").exists():
            zr = np.load(ref / f"{x['id']}.npz"); rn = [str(v) for v in zr["names"]]
            for mine, theirs in (("n|seed", "new-n|seed"), ("old|seed", "new-g|seed")):
                d_ = float(np.abs(arr[names.index(mine)] - zr["maps"][rn.index(theirs)].astype(np.float32)).max())
                print(f"  check {mine} vs run 94 {theirs}: {d_:.1e}", flush=True); assert d_ < 0.05
            d_ = float(np.abs(arr[names.index("ours|seed")] - arr[names.index("old|seed")]).max())
            print(f"  ours|seed vs old|seed (should differ): {d_:.1e}", flush=True)
            nchk += 1
        tmp = o.with_name(o.stem + ".tmp.npz")
        np.savez(tmp, maps=arr.astype(np.float16), names=np.array(names), **extra); os.replace(tmp, o)
        print(f"[d118:{a.src}] {x['id']} {cls} {time.perf_counter() - t0:.1f}s" + (f" ungated: {res['_nogate']}" if res["_nogate"] else ""), flush=True)


def report(a):
    """run 114's tables on the new photos, then the registered primary: ours (new) − old at R2 + filter, 0.55."""
    import jc_score44 as S44
    from jc_ladder70 import Set
    from jc_real44 import VOC20
    D.report(a)
    th = [round(float(v), 3) for v in S44.THR].index(0.55)
    rows, boots = [], []
    for dom, s, nm in (("gen", "voc", "VOC-Sim"), ("gen", "coco", "COCO-Cap"), ("real", "voc", "VOC val"), ("real", "context", "Context"), ("real", "coco", "COCO")):
        d = W / f"scores_{dom}_{s}"; fs = sorted(f for f in d.glob("*.npz") if ".tmp" not in f.name)
        Z = {f.stem: np.load(f) for f in fs}; ids = sorted(Z)
        cls = np.array([str(Z[i]["cls"]) for i in ids]); grp = np.array([str(Z[i]["img"]) for i in ids])
        V = {k: np.stack([Z[i][k] if Z[i][k].ndim == 1 else Z[i][k][th] for i in ids]) for k in ("ours|R2|g", "old|R2|g", "n|R2|g")}
        subs = [(nm, np.ones(len(ids), bool))] + ([("COCO other 60", ~np.isin(cls, VOC20))] if nm == "COCO" else [])
        for lab, sl in subs:
            S = Set(cls[sl], grp[sl], a.boot, seed=118); v = {k: x[sl] for k, x in V.items()}
            b = S.boot(v["ours|R2|g"]) - S.boot(v["old|R2|g"])
            rows.append((lab, 100 * S.miou(v["n|R2|g"]), 100 * S.miou(v["old|R2|g"]), 100 * S.miou(v["ours|R2|g"]),
                         100 * (S.miou(v["ours|R2|g"]) - S.miou(v["old|R2|g"])), 100 * np.nanpercentile(b, 2.5), 100 * np.nanpercentile(b, 97.5)))
            if lab in COLS5:
                boots.append(100 * b)
    L = ["\n## Registered primary (PLAN.md): new reference photos − old, same capture\n",
         "| benchmark | no gate | old photos | new photos | new − old [95%] |", "|---|---:|---:|---:|---|"]
    L += [f"| {r[0]} | {r[1]:.1f} | {r[2]:.1f} | {r[3]:.1f} | {r[4]:+.1f} [{r[5]:+.1f}, {r[6]:+.1f}] |" for r in rows]
    m5 = [r[4] for r in rows if r[0] in COLS5]; mb = np.nanmean(np.stack(boots), 0); lo, hi = np.nanpercentile(mb, [2.5, 97.5])
    ok = lo > 0 and min(m5) >= -0.5
    L.append(f"\n**Primary: mean over the five benchmarks {np.mean(m5):+.2f} [{lo:+.2f}, {hi:+.2f}], worst {min(m5):+.1f} → {'PASSED' if ok else 'FAILED'}**\n")
    txt = "\n".join(L) + "\n"; print(txt)
    with open(D.OUT / f"result{a.tag}.md", "a") as f:
        f.write(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    for c_ in ("fit3", "ctxdump", "prof100", "fit", "eval", "report"):
        p = sp.add_parser(c_); p.add_argument("--src", choices=["voc", "coco", "context", "gvoc", "gcoco"], default="voc")
        p.add_argument("--shard", type=int, default=0); p.add_argument("--num-shards", type=int, default=1); p.add_argument("--limit", type=int, default=0)
        p.add_argument("--mods", default=""); p.add_argument("--smoke", action="store_true"); p.add_argument("--boot", type=int, default=2000)
        p.add_argument("--tag", default="")
    a = ap.parse_args()
    {"fit3": fit3, "ctxdump": D.ctxdump, "prof100": prof100, "fit": fit, "eval": eval_, "report": report}[a.cmd](a)
