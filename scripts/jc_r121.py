#!/usr/bin/env python3
"""Run 121 (runs/121_half_split_gate/PLAN.md, exploratory): the adopted method on VOC-Sim and COCO-Cap with gate profiles
built from the other half of the same generated set (run 43's halves), against the same method with the real-photo
(run 117 reference photos) profiles, in one capture per image.

prof  (GPU) one t100 pass per generated image ("A photograph of a <word>", the eval pass): at the four gate modules,
            the top 5 % queries by the own word's attention (positives) and the top 1 % for every other VOC word that the
            generation prompt does not mention (false activations)                         -> <W>/prof/<set>/<id>.npz
fit   (GPU) per (set, half): head-feature fits from the images of the other half, the method's recipe (p5q1F: object
            profile = mean of positives; negatives F-filtered at the median positive cosine; 4 centroids)
                                                                                           -> <W>/fit/<set>_<half>.pt
eval  (GPU) one t100 pass per image; arms n (no gate), ours (real-photo profiles = run 118's NEGATE), half (other-half
            profiles); R2 walk                                                             -> <W>/cap_gen_<set>/
score       run 66's scorer: D166_WORK=<W> D166_GUIDED=R2 D166_CRF=none
report(CPU)                                                                                -> OUT/result.md
"""
from __future__ import annotations

import argparse, json, os, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import jc_d118 as D18                                                     # noqa: E402  (redirects run 114 code to the run 117 photos)

D, S92, S93 = D18.D, D18.S92, D18.S93
CACHE = Path("/home/shafa/sg_comp")
W = Path(os.environ.get("R121_WORK", str(CACHE / "jc_r121"))); OUT = ROOT / "runs/121_half_split_gate"
CAP = CACHE / "jc_d118"; SPLIT = CACHE / "jc_eval43" / "split.json"
SETS = {"gvoc": "voc", "gcoco": "coco"}
BB, T, SEED, GATE_MI = D.BB, D.T, 121, D.GATE_MI
ARMS = ("n", "ours", "half")
TOP_POS, TOP_NEG = 0.05, 0.01


def jload(p):
    return json.loads(Path(p).read_text())


def items(src, a):
    X = [{"id": f.stem, "gen": str(f)} for f in sorted((CAP / f"cap_gen_{SETS[src]}").glob("*.npz")) if ".tmp" not in f.name]
    X = X[a.shard::a.num_shards]
    return X[:a.limit] if a.limit else X


def other(h):
    return {"H1": "H2", "H2": "H1"}[h]


# ---------------------------------------------------------------- pass 1: profile dump
def prof(a):
    import torch
    import torch.nn.functional as F
    import jc_lab76 as L76
    import jc_mneg as M
    import jc_ov42 as O, jc_ours44 as O44, jc_trio as Tr
    import jc_realvoc as R
    import jc_bb87 as L87
    pipe, rec = S93.backbone(BB); Wm = R.word_map(); Sp = jload(SPLIT); CL = list(M.CLASSES)
    assert sorted(CL) == sorted({x["cls"] for x in Sp.values()}), CL
    key_of = {c: O44.keyword("voc", c, Wm)[0] for c in CL}
    out = W / "prof" / SETS[a.src]; out.mkdir(parents=True, exist_ok=True); low = None; K = None
    with torch.no_grad():
        for x in items(a.src, a):
            o = out / f"{x['id']}.npz"
            if o.exists():
                continue
            t0 = time.perf_counter(); img, key, word, cls = L87.image_word(a.src, x, Wm); s = Sp[x["id"]]
            assert s["cls"] == cls and key == key_of[cls], (x["id"], s["cls"], cls, key)
            rec.pair = set(); L76.one_pass(BB, pipe, rec, img, f"A photograph of a {word}", word, T, S92.PX)
            if low is None:
                low = [m for m in rec.ca_order if S92.side_of(m) < 64]; assert len(low) == 11
                K = Tr.class_keys({"pipe": pipe, "ca_modules": low}, sorted(set(key_of.values())))
            negw = [key_of[c] for i, c in enumerate(CL) if c != cls and not s["mention"][i]]
            d = {"modules": np.array(low), "key": key, "half": s["half"], "negw": np.array(negw)}
            for mi in GATE_MI:
                m = low[mi]; q = F.normalize(rec.q[m].permute(1, 0, 2).reshape(rec.q[m].shape[1], -1), dim=-1); N = q.shape[0]
                d[f"p.{mi:02d}"] = q[O.word_attn(rec, K, key, m).topk(max(1, round(TOP_POS * N))).indices].cpu().numpy().astype(np.float16)
                for v in negw:
                    d[f"n.{v}.{mi:02d}"] = q[O.word_attn(rec, K, v, m).topk(max(1, round(TOP_NEG * N))).indices].cpu().numpy().astype(np.float16)
            rec.clear()
            tmp = o.with_name(o.stem + ".tmp.npz"); np.savez(tmp, **d); os.replace(tmp, o)
            print(f"[r121:prof:{a.src}] {x['id']} {cls} {s['half']} neg words {len(negw)} {time.perf_counter() - t0:.1f}s", flush=True)


# ---------------------------------------------------------------- half-split fits
def fit(a):
    import torch
    import torch.nn.functional as F
    import jc_mneg as M
    dev = "cuda" if torch.cuda.is_available() else "cpu"; od = W / "fit"; od.mkdir(parents=True, exist_ok=True)
    for s in SETS.values():
        fs = sorted(f for f in (W / "prof" / s).glob("*.npz") if ".tmp" not in f.name)
        n_exp = len(list((CAP / f"cap_gen_{s}").glob("*.npz")))
        assert a.smoke or len(fs) == n_exp, (s, len(fs), n_exp)
        Z = [np.load(f) for f in fs]; mods = [str(v) for v in Z[0]["modules"]]
        for hh in ("H1", "H2"):                                           # fit used by images of half hh = images of the other half
            o = od / f"{s}_{hh}.pt"
            if o.exists():
                continue
            pool = [z for z in Z if str(z["half"]) == other(hh)]; res = {"mo": {}, "neg": {}, "n": {}, "pool": len(pool)}
            for mi in GATE_MI:
                m = mods[mi]; torch.manual_seed(SEED); np.random.seed(SEED)
                pos = defaultdict(list); neg = defaultdict(list)
                for z in pool:
                    pos[str(z["key"])].append(z[f"p.{mi:02d}"])
                    for v in z["negw"]:
                        neg[str(v)].append(z[f"n.{v}.{mi:02d}"])
                hf = lambda L: S93.heads_split(torch.from_numpy(np.concatenate(L).astype(np.float32)).to(dev), 8)
                for v in sorted(pos):
                    Pf = hf(pos[v]); mo = Pf.mean(0); mon = F.normalize(mo, dim=0); res["mo"][(v, m)] = mo.cpu()
                    if v not in neg:
                        continue
                    X = F.normalize(hf(neg[v]), dim=1); n0 = X.shape[0]; tau = float((F.normalize(Pf, dim=1) @ mon).median())
                    kk = (X @ mon) < tau; X = X[kk] if int(kk.sum()) > 0 else X
                    res["neg"][(v, m)] = {4: M.cluster(X, 4)[0].cpu()}; res["n"][(v, m)] = (len(pos[v]), len(neg[v]), n0, int(X.shape[0]))
            tmp = o.with_name(o.stem + ".tmp.pt"); torch.save(res, tmp); os.replace(tmp, o)
            npos = sorted({v[0] for v in res["n"].values()}) or [0]
            print(f"[r121:fit] {s} {hh} (from {other(hh)}, {len(pool)} images): {len(res['mo'])} profiles, {len(res['neg'])} with negatives; "
                  f"positive images per word {npos[0]}..{npos[-1]}", flush=True)


# ---------------------------------------------------------------- pass 2: eval (n / ours / half in one capture)
_gates = D.gates


def gates(fits, arm, key, low, U, H):
    if arm != "half":
        return _gates(fits, arm, key, low, U, H)
    h = fits.head; fits.head = fits.cur_half
    try:
        return _gates(fits, "ours", key, low, U, H)
    finally:
        fits.head = h


D.gates = gates


def eval_(a):
    import torch
    import jc_realvoc as R
    import jc_bb87 as L87
    import jc_mneg as M
    pipe, rec = S93.backbone(BB); fits = D.Fits114(); Wm = R.word_map(); s = SETS[a.src]
    HF = {hh: torch.load(W / "fit" / f"{s}_{hh}.pt", weights_only=False) for hh in ("H1", "H2")}
    for hh in HF:
        HF[hh]["mo"] = {k: v.to(M.DEV) for k, v in HF[hh]["mo"].items()}
        HF[hh]["neg"] = {k: {4: v[4].to(M.DEV)} for k, v in HF[hh]["neg"].items()}
    out = W / f"cap_gen_{s}"; out.mkdir(parents=True, exist_ok=True); nchk = 0
    for x in items(a.src, a):
        o = out / f"{x['id']}.npz"
        if o.exists():
            continue
        t0 = time.perf_counter(); img, key, word, cls = L87.image_word(a.src, x, Wm); z = np.load(x["gen"]); hh = str(z["half"])
        fits.cur_half = HF[hh]
        res = D.compute(pipe, rec, fits, img, key, word, ARMS)
        names = [f"{k}|{p}" for k in ARMS for p in ("seed", "V0", "D1", "R2") if p in res[k]]
        arr = np.stack([res[n.split("|")[0]][n.split("|")[1]].float().cpu().numpy().reshape(64, 64) for n in names]); assert np.isfinite(arr).all()
        if nchk < 5:                                                       # n / ours must reproduce run 118's capture (seeds)
            zr = np.load(x["gen"]); rn = [str(v) for v in zr["names"]]
            for nm in ("n|seed", "ours|seed"):
                d_ = float(np.abs(arr[names.index(nm)] - zr["maps"][rn.index(nm)].astype(np.float32)).max())
                print(f"  check {nm} vs run 118: {d_:.1e}", flush=True); assert d_ < 0.05
            nchk += 1
        tmp = o.with_name(o.stem + ".tmp.npz")
        np.savez(tmp, maps=arr.astype(np.float16), names=np.array(names), cls=cls, nogate=np.array(res["_nogate"], dtype="U8"),
                 truth=z["truth"], image=z["image"], half=z["half"], wi=z["wi"])
        os.replace(tmp, o)
        print(f"[r121:{a.src}] {x['id']} {cls} {hh} {time.perf_counter() - t0:.1f}s" + (f" ungated: {res['_nogate']}" if res["_nogate"] else ""), flush=True)


# ---------------------------------------------------------------- report
def report(a):
    from jc_score44 import O, T55
    P = lambda S, k: S[k][:, T55] if S[k].ndim == 3 else S[k]
    sub = lambda S, sel: {k: (v[sel] if isinstance(v, np.ndarray) and len(v) == len(sel) else v) for k, v in S.items()}
    ci = lambda A, B: f"{100 * (A[0] - B[0]):+.1f} [{100 * np.percentile(A[1] - B[1], 2.5):+.1f}, {100 * np.percentile(A[1] - B[1], 97.5):+.1f}]"

    def load(d):
        fs = sorted(f for f in d.glob("*.npz") if ".tmp" not in f.name); Z = [np.load(f) for f in fs]
        S = {"id": np.array([f.stem for f in fs]), "cls": np.array([str(z["cls"]) for z in Z]), "grp": np.array([str(z["img"]) for z in Z]),
             "wi": np.array([bool(z["wi"]) for z in Z])}
        for k in ("n|R2|g", "ours|R2|g", "half|R2|g"):
            S[k] = np.stack([z[k] for z in Z])
        return S
    L = ["# Run 121: half-split gate profiles on the generated sets (`PLAN.md`, exploratory)\n",
         f"Class-macro mIoU (%), threshold 0.55, R2 + guided filter; paired image bootstrap ({a.boot}). One capture per image: "
         "`n` no gate, `ours` real-photo profiles (NEGATE), `half` profiles from the other half of the same set.\n"]
    cols = []
    for s, nm in (("voc", "VOC-Sim"), ("coco", "COCO-Cap")):
        S = load(W / f"scores_gen_{s}"); cols.append((nm, S))
        if s == "coco":
            cols += [("COCO-Cap, word in prompt", sub(S, S["wi"])), ("COCO-Cap, word not in prompt", sub(S, ~S["wi"]))]
    B = {nm: O.Boot(S, a.boot) for nm, S in cols}
    L += ["| Arm | " + " | ".join(nm for nm, _ in cols) + " |", "|---|" + "---:|" * len(cols)]
    for lab, k in (("No gate", "n|R2|g"), ("Real-photo profiles (NEGATE)", "ours|R2|g"), ("Half-split profiles", "half|R2|g")):
        L.append(f"| {lab} | " + " | ".join(f"{100 * B[nm].stat(P(S, k))[0]:.1f}" for nm, S in cols) + " |")
    L += ["\n| Contrast [95%] | " + " | ".join(nm for nm, _ in cols) + " |", "|---|" + "---|" * len(cols)]
    for lab, x, y in (("half − real-photo", "half|R2|g", "ours|R2|g"), ("half − no gate", "half|R2|g", "n|R2|g"),
                      ("real-photo − no gate", "ours|R2|g", "n|R2|g")):
        L.append(f"| {lab} | " + " | ".join(ci(B[nm].stat(P(S, x)), B[nm].stat(P(S, y))) for nm, S in cols) + " |")
    chk = []
    for s, nm in (("voc", "VOC-Sim"), ("coco", "COCO-Cap")):
        S = dict(cols)[nm]; R18 = {f.stem: np.load(f) for f in sorted((CAP / f"scores_gen_{s}").glob("*.npz")) if ".tmp" not in f.name}
        assert set(R18) == set(S["id"]), s
        R = {"id": S["id"], "cls": S["cls"], "grp": S["grp"], "ours|R2|g": np.stack([R18[i]["ours|R2|g"] for i in S["id"]])}
        chk.append(f"{nm} run 118 NEGATE {100 * O.Boot(R, a.boot).stat(P(R, 'ours|R2|g'))[0]:.1f} vs this capture "
                   f"{100 * B[nm].stat(P(S, 'ours|R2|g'))[0]:.1f}")
    L.append("\nCheck (real-photo arm vs run 118's capture): " + "; ".join(chk) + ".")
    txt = "\n".join(L) + "\n"; print(txt); OUT.mkdir(parents=True, exist_ok=True); (OUT / f"result{a.tag}.md").write_text(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    for c in ("prof", "eval"):
        p = sp.add_parser(c); p.add_argument("--src", required=True, choices=list(SETS))
        p.add_argument("--shard", type=int, default=0); p.add_argument("--num-shards", type=int, default=1); p.add_argument("--limit", type=int, default=0)
    p = sp.add_parser("fit"); p.add_argument("--smoke", action="store_true")
    p = sp.add_parser("report"); p.add_argument("--boot", type=int, default=2000); p.add_argument("--tag", default="")
    a = ap.parse_args()
    {"prof": prof, "fit": fit, "eval": eval_, "report": report}[a.cmd](a)
