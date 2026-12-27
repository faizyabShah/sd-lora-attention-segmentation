"""Run 109: object-coherent gate for SD 2.1 and SDXL vs SD 1.5 NEGATE (runs/109_coherent_gate/PLAN.md).

Diagnosis (saved run 94 / 107 / 108 test scores, descriptive): without the gate SD 2.1 matches or beats SD 1.5 on all three
real sets (VOC +0.008, Context -0.004, COCO +0.012), but its gate gain on objects > 10 % of the image is about half SD 1.5's
(VOC +0.08 vs +0.18, Context +0.16 vs +0.28) and it leaves more false negatives after gating; SDXL shows the same pattern.
SD 1.5's gate reads 8 x 8 + 16 x 16 queries, SD 2.1's only 16 x 16 (its 8 x 8 collapse), SDXL's 32 x 32: a finer, noisier
gate punches holes into large objects. Lever: make the gate object-coherent before it multiplies the seed.

Gate transforms (on the 64 x 64 consensus gate, before it is applied at the seed):
  pS        area-pool to S x S, bilinear back to 64 (S = 16, 8, 4)
  wN        N steps of the seed-step self-attention graph (head mean, row-stochastic): g <- P g
  fA        floor: A + (1 - A) g
  combos    'p8+f0.25', 'w3+f0.25'; also gate power 2 and half sigmoid gain.
Everything else is each backbone's incumbent (SD 2.1 / SD 1.5: run 94 choice; SDXL: run 107 choice = run 108 C + T5 gate).

dev   (GPU) --bb sd21|sd15|sdxl [--shard --num-shards]   dev94 maps          -> <W>/<bb>/dev/maps
score (CPU) --bb                                          guided-filter counts -> <W>/<bb>/dev/scores
select(CPU) --bb                                          run 94 rule + threshold -> <W>/<bb>/choice.json, OUT/dev_<bb>.md
eval  (GPU) --bb --src voc|context|coco|gvoc|gcoco        inc-n, inc-g, new-g in one capture -> <W>/<bb>/eval/cap_*
report(CPU)                                               tests in PLAN.md -> OUT/result.md
"""
from __future__ import annotations

import argparse, json, math, os, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jc_sd92 as S92                                                     # noqa: E402
import jc_sd93 as S93                                                     # noqa: E402
import jc_sd94 as S4                                                      # noqa: E402
import jc_xl108 as X8                                                     # noqa: E402

ROOT = S92.ROOT; CACHE = Path("/home/shafa/sg_comp")
W = Path(os.environ.get("X109_WORK", str(CACHE / "jc_x109"))); OUT = ROOT / os.environ.get("X109_OUT", "runs/109_coherent_gate")
W94 = CACHE / "jc_sd94"; W107 = CACHE / "jc_xl107"; W108 = CACHE / "jc_xl108"; DEVD = W94 / "dev94"
BBS = ("sd21", "sdxl", "sd15")
SMS = ("none", "p16", "p8", "p4", "w1", "w3", "w10", "f0.25", "f0.5", "p8+f0.25", "w3+f0.25")
HALF = ("none", "w3", "p8")                                               # half sigmoid gain
THRS = S92.THRS; I55 = THRS.index(0.55); MARGIN, GUARD = 0.005, 0.010; SEED = 109


def jload(p):
    return json.loads(Path(p).read_text())


# ---------------------------------------------------------------- arms
def inc(bb):
    if bb == "sdxl":
        return dict(X8.C, gsrc="T5", gpos="seed", gamma=1.0, sm="none")
    a = dict(jload(W94 / bb / "choice2.json")["arm"]); a["tg"] = tuple(a["tg"]); a["sm"] = "none"
    return a


def ungated(bb):
    x = inc(bb)
    return dict(x, gsrc="none") if bb == "sdxl" else dict(x, src="none")


def gated(x):
    return x.get("gsrc", x.get("src")) != "none"


def name(bb, x):
    n = X8.name(x) if bb == "sdxl" else S4.name(x)
    return n + (f"|sm{x['sm']}" if gated(x) and x["sm"] != "none" else "")


def arms(bb):
    """-> [(arm, eligible)]"""
    c = inc(bb); k0 = float(c["gain"]); A = [(ungated(bb), False)]
    A += [(dict(c, sm=s, gamma=g), True) for s in SMS for g in (1.0, 2.0)]
    A += [(dict(c, sm=s, gain=k0 / 2), True) for s in HALF]
    return A


# ---------------------------------------------------------------- gate transform
def smooth(cb, sm, P):
    """cb [4096] gate at 64 x 64 -> transformed gate [4096] in [0, 1]; P [4096, 4096] row-stochastic graph (or None)."""
    import torch.nn.functional as F
    v = cb.float().reshape(-1)
    for tok in sm.split("+"):
        if tok == "none":
            continue
        if tok[0] == "p":
            s = int(tok[1:])
            v = F.interpolate(F.adaptive_avg_pool2d(v.reshape(1, 1, 64, 64), s), size=(64, 64), mode="bilinear",
                              align_corners=False).reshape(-1)
        elif tok[0] == "w":
            for _ in range(int(tok[1:])):
                v = P @ v
        elif tok[0] == "f":
            a = float(tok[1:]); v = a + (1 - a) * v
        else:
            raise ValueError(tok)
    return v.clamp(0, 1)


# ---------------------------------------------------------------- SD 1.5 / 2.1 maps (jc_sd94.compute + transform)
def compute_sd(bb, pipe, rec, img, key, word, A, fits):
    """-> {name: (seed [4096], R2 [4096])}"""
    import torch
    import torch.nn.functional as F
    import jc_lab76 as L76
    out = {}; prompt = f"A photograph of a {word}"; side_of = S92.side_of
    seed_ts = {x["t"] for x in A}; gate_ts = {t for x in A if gated(x) for t in x["tg"]}
    Ut, Ht, CA, PQ = {}, {}, {}, {}
    with torch.no_grad():
        for t in sorted(seed_ts | gate_ts):
            rec.pair = set(S93.L_UP3) if t in seed_ts else set()
            L76.one_pass(bb, pipe, rec, img, prompt, word, t, S92.PX)
            low = [m for m in rec.ca_order if side_of(m) < 64]; order = list(rec.ca_order)
            Ut[t] = {m: F.normalize(rec.q[m].permute(1, 0, 2).reshape(rec.q[m].shape[1], -1), dim=-1) for m in low}
            Ht[t] = {m: rec.q[m].shape[0] for m in low}
            if t in seed_ts:
                CA[t] = {m: rec.ca[m].float().clone() for m in order}; PQ[t] = [rec.pair_qk[m] for m in S93.L_UP3]
            rec.clear()
        low = [m for m in order if side_of(m) < 64]; side = {m: side_of(m) for m in order}
        Gr = {(t, float(x["tau"])): None for x in A for t in [x["t"]]}
        for k in Gr:
            Gr[k] = S92.graph(PQ[k[0]], k[1])
        Pm = {}; gcache = {}; S = []
        for x in A:
            ms = [m for m in order if side[m] in S92.res_set(x["fam"])]; G = None
            if gated(x):
                gk = (x["kind"], float(x["par"]), x.get("fit", ""), float(x["gain"]), tuple(x["tg"]))
                if gk not in gcache:
                    per = {}
                    for m in low:
                        gs = [S4.gate_one(fits, x, t, key, m, Ut[t][m], Ht[t][m]) for t in x["tg"]]
                        if all(g is not None for g in gs):
                            per[m] = sum(gs) / len(gs)
                    gcache[gk] = per
                per = gcache[gk]; sel = [m for m in S4.sel_modules(x["src"], low) if m in per]
                if sel:
                    cb = sum(F.interpolate(per[m].float().view(1, 1, math.isqrt(per[m].numel()), -1), size=(64, 64),
                                           mode="bilinear", align_corners=False) for m in sel) / len(sel)
                    gk2 = (x["t"], float(x["tau"]))
                    if "w" in x["sm"] and gk2 not in Pm:
                        Pm[gk2] = Gr[gk2].mean(0)
                    cb = smooth(cb.reshape(-1), x["sm"], Pm.get(gk2)).reshape(1, 1, 64, 64)
                    G = {m: (cb if side[m] == 64 else F.interpolate(cb, size=(side[m], side[m]), mode="area")).reshape(-1).clamp(0, 1)
                         for m in ms}
            s = 0
            for m in ms:
                v = CA[x["t"]][m]
                if G is not None:
                    v = v * G[m].clamp(0, 1) ** float(x["gamma"])
                s = s + F.interpolate(v.reshape(1, 1, side[m], side[m]), size=(64, 64), mode="bilinear", align_corners=False)[0, 0]
            S.append(S92.mm((s / len(ms)).reshape(-1)))
        S = torch.stack(S); del Pm
        for (t, tau), Gm in Gr.items():
            for al in sorted({float(x["alpha"]) for x in A if x["t"] == t and float(x["tau"]) == tau}):
                idx = [i for i, x in enumerate(A) if x["t"] == t and float(x["tau"]) == tau and float(x["alpha"]) == al]
                R = S92.r2(Gm, S[idx], al)
                for j, i in enumerate(idx):
                    out[name(bb, A[i])] = (S[i], R[j])
        del Gr
    torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------- SDXL maps (jc_xl108.compute for C-type arms + transform)
def compute_xl(pipe, st, img, key, word, A, FO):
    """A: arms differing from X8.C only in gsrc (none / T5), gamma, gain, sm. -> {name: (seed [R*R], R2 [R*R])}"""
    import torch
    for x in A:
        assert all(x[k] == X8.C[k] for k in X8.C if k not in ("gsrc", "gamma", "gain")) and x["gsrc"] in ("none", "T5") \
            and x["gpos"] == "seed", x
    c = X8.C; px, R = c["px"], c["px"] // 16
    with torch.no_grad():
        tss = {"we": ("w", "e")}[c["tok"]]
        st.need = {(c["enc"], ts) for ts in tss}; st.goca = c["head"] == "goca"; st.ca = set(X8.LOW)
        st.qm = set(X8.GSRC["T5"]); st.sa = set(X8.G_ALL); st.fx = set()
        X8.one_pass(pipe, st, img, word, c["gt"], px, 0, "base")
        s0 = X8.mm(X8.rs(X8.seed_native(st, dict(tok=c["tok"], enc=c["enc"], head=c["head"], fam=c["fam"]), None), R))
        Gm = S92.graph([st.sak[m] for m in X8.G_ALL], float(c["tau"]))
        Q = {c["gt"]: {m: st.q[m] for m in st.q}}
        st.clear()
        P = None; cbs = {}; S = []
        for x in A:
            s = s0
            if x["gsrc"] != "none":
                kk = float(x["gain"])
                if kk not in cbs:
                    cbs[kk] = X8.cb_of(Q, FO, None, key, X8.GSRC["T5"], kk)
                cb = cbs[kk]
                if cb is not None:
                    if "w" in x["sm"] and P is None:
                        P = Gm.mean(0)
                    cb = smooth(cb, x["sm"], P)
                    s = X8.mm(s * (X8.rs(cb, R).clamp(0, 1) ** float(x["gamma"])))
            S.append(s)
        S = torch.stack(S); del P
        Rr = S92.r2(Gm, S, float(c["alpha"]))
        out = {name("sdxl", x): (S[i], Rr[i]) for i, x in enumerate(A)}
        del Gm, Q
    torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------- backbone wrapper
class BB:
    def __init__(self, bb, A):
        self.bb = bb
        if bb == "sdxl":
            X8.check_c(); self.pipe, self.st = X8.load(); self.FO = X8.fits_old()
        else:
            self.pipe, self.rec = S93.backbone(bb); self.fits = S4.Fits(bb, A)

    def __call__(self, img, key, word, A):
        if self.bb == "sdxl":
            return compute_xl(self.pipe, self.st, img, key, word, A, self.FO)
        return compute_sd(self.bb, self.pipe, self.rec, img, key, word, A, self.fits)


def ref_dev(bb):
    """stored dev94 map of the incumbent (run 94 s2 / run 108 sB) for the identity check."""
    if bb == "sdxl":
        return W108 / "sB" / "maps", X8.name(dict(X8.C, gsrc="T5", gpos="seed", gamma=1.0))
    return W94 / bb / "s2" / "maps", S4.name(inc(bb))


# ---------------------------------------------------------------- dev
def dev(a):
    from PIL import Image
    import jc_ours44 as O44
    import jc_realvoc as R
    A = [x for x, _ in arms(a.bb)]; B = BB(a.bb, A); Wm = R.word_map()
    out = W / a.bb / "dev" / "maps"; out.mkdir(parents=True, exist_ok=True)
    X = jload(DEVD / "items.json")[a.shard::a.num_shards][: a.limit or None]; rd, rk = ref_dev(a.bb); nchk = 0
    print(f"[x109:dev:{a.bb}] {len(A)} arms: " + ", ".join(name(a.bb, x) for x in A), flush=True)
    for x in X:
        o = out / f"{x['id']}.npz"
        if o.exists():
            continue
        t0 = time.perf_counter(); key, word = O44.keyword({"coco60d": "coco"}.get(x["col"], x["col"]), x["name"], Wm)
        img = np.asarray(Image.open(ROOT / x["path"]).convert("RGB"))
        res = B(img, key, word, A)
        d = {k: v[1].reshape(math.isqrt(v[1].numel()), -1).float().cpu().numpy().astype(np.float16) for k, v in res.items()}
        assert all(np.isfinite(v).all() for v in d.values()) and len(d) == len(A)
        if nchk < 3 and (rd / o.name).exists():
            z = np.load(rd / o.name); dm = float(np.abs(d[name(a.bb, inc(a.bb))].astype(np.float32) - z[rk].astype(np.float32)).max())
            print(f"  check incumbent vs stored dev map: max |diff| {dm:.1e}", flush=True); nchk += 1
            assert dm < 0.05, "incumbent does not reproduce the stored dev map"
        tmp = o.with_name(o.stem + ".tmp.npz"); np.savez(tmp, **d); os.replace(tmp, o)
        print(f"[x109:dev:{a.bb}] {x['id']} {x['name']} ({word}) {time.perf_counter() - t0:.1f}s", flush=True)


def score(a):
    from multiprocessing import get_context
    X = {x["id"]: x for x in jload(DEVD / "items.json")}; sd = W / a.bb / "dev"; od = sd / "scores"; od.mkdir(parents=True, exist_ok=True)
    jobs = [(str(f), str(ROOT / X[f.stem]["path"]), str(DEVD / "masks" / f.name), str(od / f.name))
            for f in sorted((sd / "maps").glob("*.npz")) if ".tmp" not in f.name]
    with get_context("fork").Pool(a.workers) as p:
        for i, _ in enumerate(p.imap_unordered(S92._score_one, jobs, chunksize=4)):
            if i % 500 == 0:
                print(f"scored {i + 1} / {len(jobs)}", flush=True)
    print(f"scored {len(jobs)} map files ({a.bb})", flush=True)


def select(a):
    X = jload(DEVD / "items.json"); sd = W / a.bb / "dev"; per = {}
    for f in sorted((sd / "scores").glob("*.npz")):
        if ".tmp" not in f.name:
            z = np.load(f); per[f.stem] = {str(k): c for k, c in zip(z["keys"], z["c"])}
    it = [x for x in X if x["id"] in per]; keys = sorted(set.intersection(*[set(per[x["id"]]) for x in it]))
    C = {k: np.stack([per[x["id"]][k] for x in it]) for k in keys}; E = S4.Cols(it, a.boot)
    AE = arms(a.bb); arm_of = {name(a.bb, x): x for x, _ in AE}; elig = {name(a.bb, x) for x, e in AE if e}
    ki = name(a.bb, inc(a.bb)); kn = name(a.bb, ungated(a.bb))
    assert ki in C and set(arm_of) == set(C), (ki, sorted(set(arm_of) ^ set(C))[:5])
    sc = {k: E.score(v[:, I55]) for k, v in C.items()}; cl = {k: E.cols(v[:, I55]) for k, v in C.items()}
    bi = E.boot(C[ki][:, I55]); lb = {k: float(np.percentile(E.boot(C[k][:, I55]) - bi, 2.5)) for k in C}
    ok = {k for k in elig if all(cl[k][c] >= cl[ki][c] - GUARD for c in cl[ki])}
    adoptable = {k for k in ok if k != ki and sc[k] >= sc[ki] + MARGIN and lb[k] > 0}
    win = max(adoptable, key=lambda k: sc[k]) if adoptable else ki
    ts = {th: E.score(C[win][:, i]) for i, th in enumerate(THRS)}; bt = max(ts, key=lambda th: (ts[th], th == 0.55))
    thr = bt if ts[bt] >= ts[0.55] + MARGIN else 0.55
    res = {"arm": dict(arm_of[win], tg=list(arm_of[win]["tg"])) if "tg" in arm_of[win] else arm_of[win], "name": win,
           "score": sc[win], "incumbent": ki, "inc_score": sc[ki], "adopted": win != ki, "thr": thr, "thr_scores": ts,
           "items": len(it), "items_all": len(X)}
    L = [f"# Run 109 dev ({a.bb}): object-coherent gate\n",
         f"dev94, {len(it)} of {len(X)} items; guided filter; class-macro mIoU at 0.55, mean of the columns "
         f"({', '.join(f'{c} {len(E.ix[c])}' for c in E.S)}). Rule: an eligible gated arm replaces the incumbent if ≥ {MARGIN} "
         f"better, bootstrap 95% lower bound > 0, and no column more than {GUARD} below; then the threshold (≥ {MARGIN} over 0.55).\n",
         f"Incumbent `{ki}` {sc[ki]:.4f} (no gate {sc[kn]:.4f}); chosen `{win}` {sc[win]:.4f}; "
         f"**{'adopted' if win != ki else 'incumbent kept'}**.\n",
         "Threshold on the chosen arm: " + ", ".join(f"{th:g} {v:.4f}" for th, v in ts.items()) + f" → **{thr:g}**\n",
         "| Arm | Score | − inc. [LB] | " + " | ".join(E.S) + " | eligible | guard |", "|---|---:|---:|" + "---:|" * len(E.S) + "---|---|"]
    for k in sorted(sc, key=lambda k: -sc[k]):
        L.append(f"| `{k}`{' (incumbent)' if k == ki else ''} | {sc[k]:.4f} | {sc[k] - sc[ki]:+.4f} [{lb[k]:+.4f}] | " +
                 " | ".join(f"{cl[k][c]:.4f}" for c in E.S) + f" | {'yes' if k in elig else 'no'} | {'ok' if k in ok else '—' if k not in elig else 'fails'} |")
    txt = "\n".join(L) + "\n"; print(txt)
    (W / a.bb).mkdir(parents=True, exist_ok=True); (W / a.bb / "choice.json").write_text(json.dumps(res, indent=1))
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"dev_{a.bb}{a.tag}.md").write_text(txt)


def choice(bb):
    c = jload(W / bb / "choice.json"); x = dict(c["arm"])
    if "tg" in x:
        x["tg"] = tuple(x["tg"])
    return c, x


# ---------------------------------------------------------------- evaluation
def eval_arms(bb):
    _, n = choice(bb)
    return {"inc-n": ungated(bb), "inc-g": inc(bb), "new-g": n}


def ref_eval(bb):
    """(stored capture dir pattern, stored name of the incumbent gated arm)"""
    if bb == "sdxl":
        return W108 / "eval", "r107-g|R2"
    return W94 / bb / "eval", "new-g|R2"


def eval_(a):
    import jc_realvoc as R
    c, _ = choice(a.bb)
    if a.bb == "sd15" and not c["adopted"]:
        print("[x109:eval:sd15] SD 1.5 incumbent kept: no SD 1.5 capture needed (report uses run 94's)", flush=True); return
    E = eval_arms(a.bb); U = list({name(a.bb, v): v for v in E.values()}.values()); B = BB(a.bb, U); Wm = R.word_map()
    dom = "real" if a.src in ("voc", "context", "coco") else "gen"; s = a.src if dom == "real" else a.src[1:]
    out = W / a.bb / "eval" / f"cap_{dom}_{s}"; out.mkdir(parents=True, exist_ok=True)
    rdir, rk = ref_eval(a.bb); ref = rdir / f"cap_{dom}_{s}"; nchk = 0
    print(f"[x109:eval:{a.bb}:{a.src}] " + "; ".join(f"{k} {name(a.bb, v)}" for k, v in E.items()), flush=True)
    for x in S92.eval_items(a):
        o = out / f"{x['id']}.npz"
        if o.exists():
            continue
        t0 = time.perf_counter(); img, key, word, cls = S92.eval_image(a.src, x, Wm)
        res = B(img, key, word, U); nm = list(E)
        arr = [X8.rs(res[name(a.bb, E[n])][0], 64) for n in nm] + [X8.rs(res[name(a.bb, E[n])][1], 64) for n in nm]
        arr = np.stack([v.float().cpu().numpy() for v in arr]).reshape(-1, 64, 64); assert np.isfinite(arr).all()
        extra = {"cls": cls}
        if dom == "real":
            extra["area"] = float(x["area"])
        else:
            z = np.load(x["gen"]); extra.update(truth=z["truth"], image=z["image"], half=z["half"], wi=z["wi"])
        if nchk < 5 and (ref / f"{x['id']}.npz").exists():
            zr = np.load(ref / f"{x['id']}.npz"); rn = [str(v) for v in zr["names"]]
            if rk in rn:
                dm = float(np.abs(arr[len(nm) + nm.index("inc-g")] - zr["maps"][rn.index(rk)].astype(np.float32)).max())
                print(f"  check inc-g vs stored capture ({rk}): {dm:.1e}", flush=True); nchk += 1
        tmp = o.with_name(o.stem + ".tmp.npz")
        np.savez(tmp, maps=arr.astype(np.float16), names=np.array([f"{n}|seed" for n in nm] + [f"{n}|R2" for n in nm]), **extra)
        os.replace(tmp, o)
        print(f"[x109:eval:{a.bb}:{a.src}] {x['id']} {cls} {time.perf_counter() - t0:.1f}s", flush=True)


# ---------------------------------------------------------------- report
def report(a):
    import jc_score44 as S44
    from jc_ladder70 import Set
    from jc_real44 import VOC20
    D30, H30 = S93.split30(); THRG = [round(float(v), 3) for v in S44.THR]
    sets = [("real", "voc", "PASCAL VOC"), ("real", "context", "PASCAL Context"), ("real", "coco", "COCO-Object"),
            ("gen", "voc", "VOC-Sim"), ("gen", "coco", "COCO-Cap")]
    ch = {bb: choice(bb)[0] for bb in BBS if (W / bb / "choice.json").exists()}
    s15new = "sd15" in ch and ch["sd15"]["adopted"]
    thr94 = jload(W94 / "sd15" / "choice2.json").get("thr", 0.55)
    src = {"sd21": W / "sd21" / "eval", "sdxl": W / "sdxl" / "eval", "sd15r94": W94 / "sd15" / "eval"}
    if s15new:
        src["sd15"] = W / "sd15" / "eval"

    def ld(k, dom, s):
        d = src[k] / f"scores_{dom}_{s}"
        fs = sorted(f for f in d.glob("*.npz") if ".tmp" not in f.name) if d.exists() else []
        return {f.stem: np.load(f) for f in fs} if fs else None
    D = {}
    for dom, s, nm in sets:
        Zs = {k: ld(k, dom, s) for k in src}
        if any(z is None for z in Zs.values()):
            print(f"skip {nm}: missing " + ", ".join(k for k, z in Zs.items() if z is None)); continue
        ids = sorted(set.intersection(*[set(z) for z in Zs.values()]))
        z0 = Zs["sd15r94"]; cls = np.array([str(z0[i]["cls"]) for i in ids]); grp = np.array([str(z0[i]["img"]) for i in ids])
        area = np.array([float(z0[i]["area"]) for i in ids]) if dom == "real" else None
        val = {}
        for k in ("sd21", "sdxl") + (("sd15",) if s15new else ()):
            for n in ("inc-n", "inc-g", "new-g"):
                th = ch[k]["thr"] if n == "new-g" else (jload(W94 / k / "choice2.json").get("thr", 0.55) if k != "sdxl"
                                                        else jload(W107 / "choice3.json").get("thr", 0.55))
                val[f"{k}:{n}"] = np.stack([Zs[k][i][f"{n}|R2|g"][THRG.index(th)] for i in ids])
        for n in ("new-n", "new-g"):
            val[f"sd15r94:{n}"] = np.stack([Zs["sd15r94"][i][f"{n}|R2|g"][THRG.index(thr94)] for i in ids])
        subs = [(nm, np.ones(len(ids), bool))]
        if nm in ("COCO-Object", "PASCAL Context"):
            pre = "COCO" if nm == "COCO-Object" else "Context"
            subs += [(f"{pre}, 20 VOC classes", np.isin(cls, VOC20)), (f"{pre}, 30 dev classes", np.isin(cls, D30)),
                     (f"{pre}, 30 held-out classes", np.isin(cls, H30))]
        for lab, sel in subs:
            if sel.sum():
                D[lab] = (Set(cls[sel], grp[sel], a.boot, seed=SEED), {k: v[sel] for k, v in val.items()}, int(sel.sum()),
                          None if area is None else area[sel])
    rows = [("SD 1.5, run 94 settings, no gate", "sd15r94:new-n"), ("SD 1.5, run 94 settings, NEGATE", "sd15r94:new-g")]
    if s15new:
        rows += [("SD 1.5, run 109 capture, run 94 NEGATE", "sd15:inc-g"), ("SD 1.5, run 109 NEGATE", "sd15:new-g")]
    rows += [("SD 2.1, no gate", "sd21:inc-n"), ("SD 2.1, run 94 NEGATE", "sd21:inc-g"), ("SD 2.1, run 109 NEGATE", "sd21:new-g"),
             ("SDXL, no gate", "sdxl:inc-n"), ("SDXL, run 107 NEGATE", "sdxl:inc-g"), ("SDXL, run 109 NEGATE", "sdxl:new-g")]
    L = ["# Run 109: object-coherent gate, SD 2.1 and SDXL vs SD 1.5 NEGATE (`PLAN.md`)\n",
         "Class-macro mIoU, guided filter; each backbone's incumbent and run 109 arms share one capture per item; "
         f"SD 1.5 run 94 is its saved capture of the same items; photo / image bootstrap ({a.boot}).",
         *(f"- {bb}: chosen `{c['name']}` ({'adopted' if c['adopted'] else 'incumbent kept'}), threshold {c['thr']:g}" for bb, c in ch.items()), "",
         "| | " + " | ".join(f"{k} ({v[2]})" for k, v in D.items()) + " |", "|---|" + "---:|" * len(D)]
    for lab, k in rows:
        L.append(f"| {lab} | " + " | ".join(f"{S.miou(V[k]):.3f}" for S, V, _, _ in D.values()) + " |")
    comps = [("SD 2.1 run 109 − SD 1.5 run 94 (NEGATE)", "sd21:new-g", "sd15r94:new-g"),
             ("SDXL run 109 − SD 1.5 run 94 (NEGATE)", "sdxl:new-g", "sd15r94:new-g"),
             ("SD 2.1 run 109 − run 94 (NEGATE)", "sd21:new-g", "sd21:inc-g"), ("SDXL run 109 − run 107 (NEGATE)", "sdxl:new-g", "sdxl:inc-g"),
             ("SD 2.1 gate gain, run 109", "sd21:new-g", "sd21:inc-n"), ("SDXL gate gain, run 109", "sdxl:new-g", "sdxl:inc-n"),
             ("SD 1.5 gate gain, run 94", "sd15r94:new-g", "sd15r94:new-n"), ("SD 2.1 − SD 1.5 (no gate)", "sd21:inc-n", "sd15r94:new-n")]
    if s15new:
        comps += [("SD 1.5 run 109 − run 94 (NEGATE, same capture)", "sd15:new-g", "sd15:inc-g"),
                  ("SD 2.1 run 109 − SD 1.5 run 109 (NEGATE)", "sd21:new-g", "sd15:new-g")]
    L += ["\n## Differences [95%]\n", "| | " + " | ".join(D) + " |", "|---|" + "---|" * len(D)]
    for lab, x, y in comps:
        c = []
        for S, V, _, _ in D.values():
            d = S.boot(V[x]) - S.boot(V[y]); c.append(f"{S.miou(V[x]) - S.miou(V[y]):+.3f} [{np.nanpercentile(d, 2.5):+.3f}, {np.nanpercentile(d, 97.5):+.3f}]")
        L.append(f"| {lab} | " + " | ".join(c) + " |")
    # gate gain by object size (item IoU, descriptive)
    L += ["\n## Gate gain by object size (mean item IoU change, descriptive)\n", "| Set | area | n | SD 1.5 run 94 | SD 2.1 run 94 | SD 2.1 run 109 | SDXL run 107 | SDXL run 109 |",
          "|---|---|---:|---:|---:|---:|---:|---:|"]
    iou = lambda v: v[:, 0] / np.maximum(v[:, :3].sum(1), 1)
    for lab in ("PASCAL VOC", "PASCAL Context", "COCO-Object"):
        if lab not in D:
            continue
        _, V, _, ar = D[lab]
        for lo, hi in ((0, .02), (.02, .1), (.1, .3), (.3, 1.01)):
            m = (ar >= lo) & (ar < hi)
            g = lambda x, y: float((iou(V[x][m]) - iou(V[y][m])).mean())
            L.append(f"| {lab} | {lo}–{min(hi, 1)} | {int(m.sum())} | {g('sd15r94:new-g', 'sd15r94:new-n'):+.3f} | {g('sd21:inc-g', 'sd21:inc-n'):+.3f} | "
                     f"{g('sd21:new-g', 'sd21:inc-n'):+.3f} | {g('sdxl:inc-g', 'sdxl:inc-n'):+.3f} | {g('sdxl:new-g', 'sdxl:inc-n'):+.3f} |")
    real = [k for k in ("PASCAL VOC", "PASCAL Context", "COCO-Object") if k in D]

    def mean3(x, y, q):
        pt = np.mean([D[k][0].miou(D[k][1][x]) - D[k][0].miou(D[k][1][y]) for k in real])
        bd = np.mean([D[k][0].boot(D[k][1][x]) - D[k][0].boot(D[k][1][y]) for k in real], 0)
        return pt, np.nanpercentile(bd, q), np.nanpercentile(bd, 100 - q)
    if len(real) == 3:
        tests = [("Primary A: SD 2.1 NEGATE (run 109) − SD 1.5 NEGATE (run 94)", "sd21:new-g", "sd15r94:new-g", -0.010, 1.25, "non-inferiority, Bonferroni 97.5%"),
                 ("Primary B: SDXL NEGATE (run 109) − SD 1.5 NEGATE (run 94)", "sdxl:new-g", "sd15r94:new-g", -0.010, 1.25, "non-inferiority, Bonferroni 97.5%"),
                 ("Secondary 1: SD 2.1 run 109 − run 94 (NEGATE, same capture)", "sd21:new-g", "sd21:inc-g", 0.0, 2.5, "improvement"),
                 ("Secondary 2: SDXL run 109 − run 107 (NEGATE, same capture)", "sdxl:new-g", "sdxl:inc-g", 0.0, 2.5, "improvement"),
                 ("Secondary 3: SD 2.1 gate gain (run 109)", "sd21:new-g", "sd21:inc-n", 0.0, 2.5, "gain"),
                 ("Secondary 4: SDXL gate gain (run 109)", "sdxl:new-g", "sdxl:inc-n", 0.0, 2.5, "gain")]
        if s15new:
            tests.append(("Descriptive: SD 2.1 run 109 − SD 1.5 run 109 (NEGATE)", "sd21:new-g", "sd15:new-g", -0.010, 2.5, "non-inferiority"))
        for lab, x, y, bar, q, kind in tests:
            pt, lo, hi = mean3(x, y, q)
            L.append(f"\n**{lab}, mean over the three real sets = {pt:+.3f} [{lo:+.3f}, {hi:+.3f}] → {'PASSED' if lo > bar else 'FAILED'}** "
                     f"({kind}: lower bound must be > {bar:+.3f})")
    txt = "\n".join(L) + "\n"; print(txt); OUT.mkdir(parents=True, exist_ok=True); (OUT / f"result{a.tag}.md").write_text(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    for c in ("dev", "score", "select", "eval", "report"):
        p = sp.add_parser(c); p.add_argument("--bb", choices=list(BBS), default="sd21")
        p.add_argument("--src", choices=["voc", "context", "coco", "gvoc", "gcoco"], default="voc")
        p.add_argument("--shard", type=int, default=0); p.add_argument("--num-shards", type=int, default=1)
        p.add_argument("--limit", type=int, default=0); p.add_argument("--workers", type=int, default=16)
        p.add_argument("--boot", type=int, default=2000); p.add_argument("--tag", default="")
    a = ap.parse_args()
    {"dev": dev, "score": score, "select": select, "eval": eval_, "report": report}[a.cmd](a)
