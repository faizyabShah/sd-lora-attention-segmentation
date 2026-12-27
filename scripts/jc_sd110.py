"""Run 110: SD 2.1 gate on richer UNet features (runs/110_sd21_feature_gate/PLAN.md).

Runs 93-94 and 109: ungated SD 2.1 matches SD 1.5 on the three real sets, but its gate adds about half of SD 1.5's gain, mostly
on large objects; smoothing the gate (run 109) does not help, so the gate's features separate true from false activations
less well. The SD 2.1 gate reads cross-attention queries of up_blocks.1 (16 x 16; its 8 x 8 queries collapse). Correspondence
work on SD 2.1 (DIFT) finds the most semantic features in the *output* of up_blocks.1 at t ~ 261, averaged over noise draws.
Here the same MK4 profile gate (p5 / q1, F filter, 4 negative clusters, sigmoid gain 4) is fitted on other feature points:

  Q16   cross-attention queries of up_blocks.1 (the incumbent's features; refitted from new profiles as a check)
  X16   input of those cross-attentions (normed hidden state, before the query projection)
  R16   output of the three up_blocks.1 transformers (residual stream, 16 x 16)
  D32   output of up_blocks.1 after its upsampler (32 x 32; DIFT's SD 2.1 feature)
  M8    output of the mid block (8 x 8 residual stream; its queries collapse)
  and R16+D32, X16+M8, Q16+D32 (gates averaged, as the incumbent's consensus)
Normalisation: g = each 64-channel group unit-normalised (as the incumbent's head features); c = global profile mean
subtracted first. Gate step 200 (the seed step) or 261 (DIFT); 1 or 4 noise draws averaged (4 only for Q16, D32, R16+D32, g).
Seed, walk and threshold stay at SD 2.1's run 94 choice. Profiles: run 90's 2260 profile photos (as runs 92-94).

prof   (GPU) --shard --num-shards     profile tokens per feature point, t 200 / 261      -> <W>/prof/<img>.npz
fit    (CPU)                          MK4 per point x t x norm                           -> <W>/fit/<P>_t<t>_<n>.pt
dev    (GPU) --shard --num-shards     dev94 R2 maps of every arm                         -> <W>/dev/maps
score / select (CPU)                  run 94 rule + threshold                            -> <W>/choice.json, OUT/dev.md
eval   (GPU) --src                    inc-n, inc-g, new-g in one capture                 -> <W>/eval/cap_*
report (CPU)                                                                             -> OUT/result.md
"""
from __future__ import annotations

import argparse, json, math, os, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jc_sd92 as S92                                                     # noqa: E402
import jc_sd93 as S93                                                     # noqa: E402
import jc_sd94 as S4                                                      # noqa: E402

ROOT = S92.ROOT; CACHE = Path("/home/shafa/sg_comp")
W = Path(os.environ.get("SD110_WORK", str(CACHE / "jc_sd110"))); OUT = ROOT / os.environ.get("SD110_OUT", "runs/110_sd21_feature_gate")
W94 = CACHE / "jc_sd94"; DEVD = W94 / "dev94"; BB = "sd21"
TS = (200, 261); KP, KQ = 0.05, 0.01; GAIN = 4.0
UP1 = [f"up_blocks.1.attentions.{i}" for i in range(3)]
CA1 = [f"{p}.transformer_blocks.0.attn2" for p in UP1]
CA2 = [f"up_blocks.2.attentions.{i}.transformer_blocks.0.attn2" for i in range(3)]
CAM = ["mid_block.attentions.0.transformer_blocks.0.attn2"]
# feature point -> (word-attention modules at the same side, side)
PTS = {**{f"Q{i}": ([CA1[i]], 16) for i in range(3)}, **{f"X{i}": ([CA1[i]], 16) for i in range(3)},
       **{f"R{i}": ([CA1[i]], 16) for i in range(3)}, "D": (CA2, 32), "M": (CAM, 8)}
SRC = {"Q16": ["Q0", "Q1", "Q2"], "X16": ["X0", "X1", "X2"], "R16": ["R0", "R1", "R2"], "D32": ["D"], "M8": ["M"],
       "R16+D32": ["R0", "R1", "R2", "D"], "X16+M8": ["X0", "X1", "X2", "M"], "Q16+D32": ["Q0", "Q1", "Q2", "D"]}
NS4 = ("Q16", "D32", "R16+D32")
THRS = S92.THRS; I55 = THRS.index(0.55); MARGIN, GUARD = 0.005, 0.010; SEED = 110


def jload(p):
    return json.loads(Path(p).read_text())


# ---------------------------------------------------------------- arms
def inc():
    a = dict(jload(W94 / BB / "choice2.json")["arm"]); a["tg"] = tuple(a["tg"])
    assert a["src"] == "up16" and a["kind"] == "mk4" and a["tg"] == (200,) and a["t"] == 200, a
    return a


def ungated():
    return dict(inc(), src="none")


def name(x):
    n = S4.name(x)
    return n + (f"|F{x['fs']}|{x['fn']}|t{x['ft']}|n{x['ns']}" if "fs" in x else "")


def arms():
    """-> [(arm, eligible)]"""
    c = inc(); A = [(ungated(), False), (c, True)]
    for fs in SRC:
        for fn in ("g", "c"):
            for ft in TS:
                A.append((dict(c, fs=fs, fn=fn, ft=ft, ns=1), True))
    A += [(dict(c, fs=fs, fn="g", ft=ft, ns=4), True) for fs in NS4 for ft in TS]
    return A


# ---------------------------------------------------------------- features
class Hooks:
    """records X (attn2 input), R (transformer output), D (up_blocks.1 output), M (mid output) as [N, C] float."""

    def __init__(self, unet):
        self.f = {}; self.on = False
        for i, m in enumerate(CA1):
            unet.get_submodule(m).register_forward_pre_hook(self._pre(f"X{i}"), with_kwargs=True)
        for i, m in enumerate(UP1):
            unet.get_submodule(m).register_forward_hook(self._post(f"R{i}"))
        unet.get_submodule("up_blocks.1").register_forward_hook(self._post("D"))
        unet.get_submodule("mid_block").register_forward_hook(self._post("M"))

    def _pre(self, k):
        def h(mod, args, kwargs):
            if self.on:
                hs = args[0] if args else kwargs["hidden_states"]
                assert hs.shape[0] == 1 and hs.dim() == 3
                self.f[k] = hs[0].detach().float()
        return h

    def _post(self, k):
        def h(mod, args, out):
            if self.on:
                o = out[0] if isinstance(out, (tuple, list)) else getattr(out, "sample", out)
                assert o.shape[0] == 1 and o.dim() == 4
                self.f[k] = o[0].detach().float().flatten(1).T.contiguous()
        return h


def feats(rec, hk):
    """-> {point: [N, C]} raw features after a pass (Q: unit concat queries, as runs 92-94)."""
    import torch.nn.functional as F
    f = dict(hk.f)
    for i, m in enumerate(CA1):
        q = rec.q[m]; f[f"Q{i}"] = F.normalize(q.permute(1, 0, 2).reshape(q.shape[1], -1), dim=-1)
    for k, (_, s) in PTS.items():
        assert f[k].shape[0] == s * s, (k, f[k].shape)
    return f


def featurize(x, fn, mu):
    """g: 64-channel groups unit-normalised, concat / sqrt(H); c: profile mean subtracted first."""
    import torch.nn.functional as F
    H = x.shape[1] // 64
    if fn == "c":
        x = x - mu
    return S93.heads_split(F.normalize(x, dim=-1), H)


def load(bb=BB):
    pipe, rec = S93.backbone(bb); hk = Hooks(pipe.unet)
    return pipe, rec, hk


def run_pass(pipe, rec, hk, img, word, t, seed, pair):
    import jc_lab76 as L76
    import jc_realvoc as R
    old = R.NOISE_SEED; R.NOISE_SEED = seed; rec.pair = set(S93.L_UP3) if pair else set(); hk.f = {}; hk.on = True
    try:
        L76.one_pass(BB, pipe, rec, img, f"A photograph of a {word}", word, t, S92.PX)
    finally:
        R.NOISE_SEED = old; hk.on = False


# ---------------------------------------------------------------- profiles
def prof(a):
    import torch
    from PIL import Image
    import jc_ov42 as O, jc_ours44 as O44, jc_trio as T
    import jc_realvoc as R
    pipe, rec, hk = load(); Wm = R.word_map()
    low = [m for m in rec.ca_order if S92.side_of(m) < 64]
    words = sorted(set(O.CLS80) | set(O44.NEW))
    K = T.class_keys({"pipe": pipe, "ca_modules": low}, words)
    out = W / "prof"; out.mkdir(parents=True, exist_ok=True)
    J = S92.prof_jobs(argparse.Namespace(smoke=False, shard=0, num_shards=1, limit=0))
    J = (J[:a.limit] if a.limit else J)[a.shard::a.num_shards]
    with torch.no_grad():
        for x in J:
            o = out / f"{x['img']}.npz"
            if o.exists():
                continue
            t0 = time.perf_counter(); w = x["own"]; pw = w if w in O44.SYN44 else O.pword(w, Wm)
            img = np.asarray(Image.open(O.COCO / x["path"]).convert("RGB")); d = {}
            for t in TS:
                run_pass(pipe, rec, hk, img, pw, t, 0, False); f = feats(rec, hk)
                for kind, vs, frac in (("p", [v for v in (x["pos42"], x["pos44"]) if v], KP), ("n", x["neg42"] + x["neg44"], KQ)):
                    for v in vs:
                        wa = {}
                        for P, (mods, s) in PTS.items():
                            key = tuple(mods)
                            if key not in wa:
                                wa[key] = sum(O.word_attn(rec, K, v, m) for m in mods) / len(mods)
                            idx = wa[key].topk(max(1, round(frac * s * s))).indices
                            d[f"{kind}.{v}.{P}.{t}"] = f[P][idx].cpu().numpy().astype(np.float16)
                rec.clear()
            tmp = o.with_name(o.stem + ".tmp.npz"); np.savez(tmp, **d); os.replace(tmp, o)
            print(f"[sd110:prof] {x['img']} own {w} neg {len(x['neg42'])}+{len(x['neg44'])} {time.perf_counter() - t0:.1f}s", flush=True)


def fit(a):
    """MK4 per point x t x norm from the profile tokens (run 92-94 recipe: positive mean, F filter at the median positive
    similarity, 4 spherical k-means clusters of the negatives)."""
    import torch
    import torch.nn.functional as F
    import jc_mneg as M
    torch.manual_seed(SEED)
    J = S92.prof_jobs(argparse.Namespace(smoke=False, shard=0, num_shards=1, limit=0))
    J = J[:a.limit] if a.limit else J
    fs = [W / "prof" / f"{x['img']}.npz" for x in J]; miss = [f for f in fs if not f.exists()]
    assert not miss, f"{len(miss)} profile files missing, e.g. {miss[:2]}"
    od = W / "fit"; od.mkdir(parents=True, exist_ok=True)
    for t in TS:
        for P in PTS:
            if all((od / f"{P}_t{t}_{fn}.pt").exists() for fn in ("g", "c")):
                continue
            t0 = time.perf_counter(); pos = defaultdict(list); neg = defaultdict(list); suf = f".{P}.{t}"
            for f in fs:
                z = np.load(f)
                for k in z.files:
                    if k.endswith(suf):
                        kind, v = k.split(".")[:2]
                        (pos if kind == "p" else neg)[v].append(z[k])
            T = lambda L: torch.from_numpy(np.concatenate(L).astype(np.float32))
            Pr = {v: T(L) for v, L in pos.items()}; Nr = {v: T(L) for v, L in neg.items()}
            mu = torch.cat(list(Pr.values()) + list(Nr.values())).mean(0)
            for fn in ("g", "c"):
                res = {"mo": {}, "neg": {}, "mu": mu, "point": P, "t": t, "fn": fn}
                for v in sorted(Pr):
                    Pf = featurize(Pr[v], fn, mu); mo = Pf.mean(0); res["mo"][v] = mo
                    if v not in Nr:
                        continue
                    X = F.normalize(featurize(Nr[v], fn, mu), dim=1); mon = F.normalize(mo, dim=0)
                    tau = float((F.normalize(Pf, dim=1) @ mon).median()); kk = (X @ mon) < tau
                    X = X[kk] if int(kk.sum()) > 0 else X
                    C4, _, _ = M.cluster(X, 4); res["neg"][v] = C4
                torch.save(res, od / f"{P}_t{t}_{fn}.pt")
                print(f"[sd110:fit] {P} t{t} {fn}: {len(res['mo'])} profiles, {len(res['neg'])} with negatives "
                      f"({time.perf_counter() - t0:.0f}s)", flush=True)


class Fits:
    def __init__(self, A):
        import torch
        import jc_realvoc as R
        need = {(P, x["ft"], x["fn"]) for x in A if "fs" in x for P in SRC[x["fs"]]}
        self.f = {}
        for P, t, fn in need:
            z = torch.load(W / "fit" / f"{P}_t{t}_{fn}.pt", weights_only=False)
            self.f[(P, t, fn)] = ({k: v.to(R.DEV) for k, v in z["mo"].items()}, {k: v.to(R.DEV) for k, v in z["neg"].items()},
                                  z["mu"].to(R.DEV))
        self.inc = S4.Fits(BB, [x for x in A if "fs" not in x])

    def gate(self, P, t, fn, key, x):
        mo, neg, mu = self.f[(P, t, fn)]
        if key not in mo or key not in neg:
            return None
        return S93.g_multi(featurize(x, fn, mu), mo[key], neg[key], GAIN)


# ---------------------------------------------------------------- maps
def compute(pipe, rec, hk, img, key, word, A, fits):
    """-> {name: (seed [4096], R2 [4096])}. Seed pass (t 200, noise 0) records CA, graph and features."""
    import torch
    import torch.nn.functional as F
    side_of = S92.side_of; c = inc(); t0 = c["t"]
    for x in A:
        assert x["t"] == t0 and float(x["tau"]) == float(c["tau"]) and float(x["alpha"]) == float(c["alpha"])
    need = {(x["ft"], s) for x in A if "fs" in x for s in range(x["ns"])}
    Fx = {}
    with torch.no_grad():
        run_pass(pipe, rec, hk, img, word, t0, 0, True)
        order = list(rec.ca_order); low = [m for m in order if side_of(m) < 64]; side = {m: side_of(m) for m in order}
        CA = {m: rec.ca[m].float().clone() for m in order}; PQ = [rec.pair_qk[m] for m in S93.L_UP3]
        U = {m: F.normalize(rec.q[m].permute(1, 0, 2).reshape(rec.q[m].shape[1], -1), dim=-1) for m in low}
        Hh = {m: rec.q[m].shape[0] for m in low}
        if (t0, 0) in need:
            Fx[(t0, 0)] = feats(rec, hk)
        rec.clear()
        for t, s in sorted(need - {(t0, 0)}):
            run_pass(pipe, rec, hk, img, word, t, s, False); Fx[(t, s)] = feats(rec, hk); rec.clear()
        gc = {}; S = []
        for x in A:
            ms = [m for m in order if side[m] in S92.res_set(x["fam"])]; gates = []
            if "fs" in x:
                for P in SRC[x["fs"]]:
                    gs = []
                    for s in range(x["ns"]):
                        k = (P, x["ft"], x["fn"], s)
                        if k not in gc:
                            gc[k] = fits.gate(P, x["ft"], x["fn"], key, Fx[(x["ft"], s)][P])
                        gs.append(gc[k])
                    if all(g is not None for g in gs):
                        gates.append(sum(gs) / len(gs))
            elif x["src"] != "none":
                for m in S4.sel_modules(x["src"], low):
                    g = S4.gate_one(fits.inc, x, t0, key, m, U[m], Hh[m])
                    if g is not None:
                        gates.append(g)
            G = None
            if gates:
                cb = sum(F.interpolate(g.float().view(1, 1, math.isqrt(g.numel()), -1), size=(64, 64), mode="bilinear",
                                       align_corners=False) for g in gates) / len(gates)
                G = {m: (cb if side[m] == 64 else F.interpolate(cb, size=(side[m], side[m]), mode="area")).reshape(-1).clamp(0, 1)
                     for m in ms}
            v = 0
            for m in ms:
                a_ = CA[m] if G is None else CA[m] * G[m] ** float(x["gamma"])
                v = v + F.interpolate(a_.reshape(1, 1, side[m], side[m]), size=(64, 64), mode="bilinear", align_corners=False)[0, 0]
            S.append(S92.mm((v / len(ms)).reshape(-1)))
        S = torch.stack(S); Gm = S92.graph(PQ, float(c["tau"])); Rr = S92.r2(Gm, S, float(c["alpha"]))
        out = {name(x): (S[i], Rr[i]) for i, x in enumerate(A)}
        del Gm, Fx
    torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------- dev
def dev(a):
    from PIL import Image
    import jc_ours44 as O44
    import jc_realvoc as R
    A = [x for x, _ in arms()]; pipe, rec, hk = load(); fits = Fits(A); Wm = R.word_map()
    out = W / "dev" / "maps"; out.mkdir(parents=True, exist_ok=True)
    X = jload(DEVD / "items.json")[a.shard::a.num_shards][: a.limit or None]
    rd, rk = W94 / BB / "s2" / "maps", S4.name(inc()); nchk = 0
    print(f"[sd110:dev] {len(A)} arms: " + ", ".join(name(x) for x in A), flush=True)
    for x in X:
        o = out / f"{x['id']}.npz"
        if o.exists():
            continue
        t0 = time.perf_counter(); key, word = O44.keyword({"coco60d": "coco"}.get(x["col"], x["col"]), x["name"], Wm)
        img = np.asarray(Image.open(ROOT / x["path"]).convert("RGB"))
        res = compute(pipe, rec, hk, img, key, word, A, fits)
        d = {k: v[1].reshape(64, 64).float().cpu().numpy().astype(np.float16) for k, v in res.items()}
        assert all(np.isfinite(v).all() for v in d.values()) and len(d) == len(A)
        if nchk < 3 and (rd / o.name).exists():
            z = np.load(rd / o.name); dm = float(np.abs(d[rk].astype(np.float32) - z[rk].astype(np.float32)).max())
            q = name(dict(inc(), fs="Q16", fn="g", ft=200, ns=1))
            dq = float(np.abs(d[q].astype(np.float32) - d[rk].astype(np.float32)).max())
            print(f"  check incumbent vs stored dev map: {dm:.1e}; refitted Q16|g|t200 vs incumbent: {dq:.1e}", flush=True); nchk += 1
            assert dm < 0.05, "incumbent does not reproduce the stored dev map"
        tmp = o.with_name(o.stem + ".tmp.npz"); np.savez(tmp, **d); os.replace(tmp, o)
        print(f"[sd110:dev] {x['id']} {x['name']} ({word}) {time.perf_counter() - t0:.1f}s", flush=True)


def score(a):
    from multiprocessing import get_context
    X = {x["id"]: x for x in jload(DEVD / "items.json")}; sd = W / "dev"; od = sd / "scores"; od.mkdir(parents=True, exist_ok=True)
    jobs = [(str(f), str(ROOT / X[f.stem]["path"]), str(DEVD / "masks" / f.name), str(od / f.name))
            for f in sorted((sd / "maps").glob("*.npz")) if ".tmp" not in f.name]
    with get_context("fork").Pool(a.workers) as p:
        for i, _ in enumerate(p.imap_unordered(S92._score_one, jobs, chunksize=4)):
            if i % 500 == 0:
                print(f"scored {i + 1} / {len(jobs)}", flush=True)
    print(f"scored {len(jobs)} map files", flush=True)


def select(a):
    X = jload(DEVD / "items.json"); sd = W / "dev"; per = {}
    for f in sorted((sd / "scores").glob("*.npz")):
        if ".tmp" not in f.name:
            z = np.load(f); per[f.stem] = {str(k): c for k, c in zip(z["keys"], z["c"])}
    it = [x for x in X if x["id"] in per]; keys = sorted(set.intersection(*[set(per[x["id"]]) for x in it]))
    C = {k: np.stack([per[x["id"]][k] for x in it]) for k in keys}; E = S4.Cols(it, a.boot)
    AE = arms(); arm_of = {name(x): x for x, _ in AE}; elig = {name(x) for x, e in AE if e}
    ki = name(inc()); kn = name(ungated())
    assert ki in C and set(arm_of) == set(C), (ki, sorted(set(arm_of) ^ set(C))[:5])
    sc = {k: E.score(v[:, I55]) for k, v in C.items()}; cl = {k: E.cols(v[:, I55]) for k, v in C.items()}
    bi = E.boot(C[ki][:, I55]); lb = {k: float(np.percentile(E.boot(C[k][:, I55]) - bi, 2.5)) for k in C}
    ok = {k for k in elig if all(cl[k][c] >= cl[ki][c] - GUARD for c in cl[ki])}
    adoptable = {k for k in ok if k != ki and sc[k] >= sc[ki] + MARGIN and lb[k] > 0}
    win = max(adoptable, key=lambda k: sc[k]) if adoptable else ki
    if os.environ.get("SD110_SMOKE_ADOPT"):                      # smoke only: exercise the new-arm eval path
        win = max((k for k in elig if k != ki and "|F" in k), key=lambda k: sc[k])
    ts = {th: E.score(C[win][:, i]) for i, th in enumerate(THRS)}; bt = max(ts, key=lambda th: (ts[th], th == 0.55))
    thr = bt if ts[bt] >= ts[0.55] + MARGIN else 0.55
    ar = dict(arm_of[win]); ar["tg"] = list(ar["tg"])
    res = {"arm": ar, "name": win, "score": sc[win], "incumbent": ki, "inc_score": sc[ki], "adopted": win != ki, "thr": thr,
           "thr_scores": ts, "items": len(it), "items_all": len(X)}
    L = ["# Run 110 dev (SD 2.1): gate on richer UNet features\n",
         f"dev94, {len(it)} of {len(X)} items; guided filter; class-macro mIoU at 0.55, mean of the columns "
         f"({', '.join(f'{c} {len(E.ix[c])}' for c in E.S)}). Rule: an eligible gated arm replaces the incumbent if ≥ {MARGIN} "
         f"better, bootstrap 95% lower bound > 0, and no column more than {GUARD} below; then the threshold (≥ {MARGIN} over 0.55).\n",
         f"Incumbent `{ki}` {sc[ki]:.4f} (no gate {sc[kn]:.4f}); chosen `{win}` {sc[win]:.4f}; "
         f"**{'adopted' if win != ki else 'incumbent kept'}**.\n",
         "Threshold on the chosen arm: " + ", ".join(f"{th:g} {v:.4f}" for th, v in ts.items()) + f" → **{thr:g}**\n",
         "| Arm | Score | − inc. [LB] | " + " | ".join(E.S) + " | eligible | guard |", "|---|---:|---:|" + "---:|" * len(E.S) + "---|---|"]
    for k in sorted(sc, key=lambda k: -sc[k]):
        L.append(f"| `{k.replace(ki, 'inc')}`{' (incumbent)' if k == ki else ''} | {sc[k]:.4f} | {sc[k] - sc[ki]:+.4f} [{lb[k]:+.4f}] | " +
                 " | ".join(f"{cl[k][c]:.4f}" for c in E.S) + f" | {'yes' if k in elig else 'no'} | {'ok' if k in ok else '—' if k not in elig else 'fails'} |")
    txt = "\n".join(L) + "\n"; print(txt)
    W.mkdir(parents=True, exist_ok=True); (W / "choice.json").write_text(json.dumps(res, indent=1))
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"dev{a.tag}.md").write_text(txt)


def choice():
    c = jload(W / "choice.json"); x = dict(c["arm"]); x["tg"] = tuple(x["tg"])
    return c, x


# ---------------------------------------------------------------- evaluation
def eval_(a):
    import jc_realvoc as R
    c, n = choice()
    if not c["adopted"]:
        print("[sd110:eval] incumbent kept: no capture (report uses run 94's SD 2.1 capture)", flush=True); return
    E = {"inc-n": ungated(), "inc-g": inc(), "new-g": n}; U = list(E.values())
    pipe, rec, hk = load(); fits = Fits(U); Wm = R.word_map()
    dom = "real" if a.src in ("voc", "context", "coco") else "gen"; s = a.src if dom == "real" else a.src[1:]
    out = W / "eval" / f"cap_{dom}_{s}"; out.mkdir(parents=True, exist_ok=True)
    ref = W94 / BB / "eval" / f"cap_{dom}_{s}"; rk = "new-g|R2"; nchk = 0
    print(f"[sd110:eval:{a.src}] " + "; ".join(f"{k} {name(v)}" for k, v in E.items()), flush=True)
    for x in S92.eval_items(a):
        o = out / f"{x['id']}.npz"
        if o.exists():
            continue
        t0 = time.perf_counter(); img, key, word, cls = S92.eval_image(a.src, x, Wm)
        res = compute(pipe, rec, hk, img, key, word, U, fits); nm = list(E)
        arr = [res[name(E[k])][0] for k in nm] + [res[name(E[k])][1] for k in nm]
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
                print(f"  check inc-g vs stored run 94 capture: {dm:.1e}", flush=True); nchk += 1
        tmp = o.with_name(o.stem + ".tmp.npz")
        np.savez(tmp, maps=arr.astype(np.float16), names=np.array([f"{k}|seed" for k in nm] + [f"{k}|R2" for k in nm]), **extra)
        os.replace(tmp, o)
        print(f"[sd110:eval:{a.src}] {x['id']} {cls} {time.perf_counter() - t0:.1f}s", flush=True)


# ---------------------------------------------------------------- report
def report(a):
    import jc_score44 as S44
    from jc_ladder70 import Set
    from jc_real44 import VOC20
    D30, H30 = S93.split30(); THRG = [round(float(v), 3) for v in S44.THR]
    sets = [("real", "voc", "PASCAL VOC"), ("real", "context", "PASCAL Context"), ("real", "coco", "COCO-Object"),
            ("gen", "voc", "VOC-Sim"), ("gen", "coco", "COCO-Cap")]
    c, _ = choice(); adopted = c["adopted"]
    thr15 = jload(W94 / "sd15" / "choice2.json").get("thr", 0.55); thr21 = jload(W94 / BB / "choice2.json").get("thr", 0.55)
    src = {"sd21": W / "eval" if adopted else W94 / BB / "eval", "sd15": W94 / "sd15" / "eval"}
    kmap = {"inc-n": "inc-n", "inc-g": "inc-g", "new-g": "new-g"} if adopted else {"inc-n": "new-n", "inc-g": "new-g", "new-g": "new-g"}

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
        z0 = Zs["sd15"]; cls = np.array([str(z0[i]["cls"]) for i in ids]); grp = np.array([str(z0[i]["img"]) for i in ids])
        area = np.array([float(z0[i]["area"]) for i in ids]) if dom == "real" else None
        val = {}
        for n in ("inc-n", "inc-g", "new-g"):
            th = c["thr"] if n == "new-g" else thr21
            val[f"sd21:{n}"] = np.stack([Zs["sd21"][i][f"{kmap[n]}|R2|g"][THRG.index(th)] for i in ids])
        for n in ("new-n", "new-g"):
            val[f"sd15:{n}"] = np.stack([Zs["sd15"][i][f"{n}|R2|g"][THRG.index(thr15)] for i in ids])
        subs = [(nm, np.ones(len(ids), bool))]
        if nm in ("COCO-Object", "PASCAL Context"):
            pre = "COCO" if nm == "COCO-Object" else "Context"
            subs += [(f"{pre}, 20 VOC classes", np.isin(cls, VOC20)), (f"{pre}, 30 dev classes", np.isin(cls, D30)),
                     (f"{pre}, 30 held-out classes", np.isin(cls, H30))]
        for lab, sel in subs:
            if sel.sum():
                D[lab] = (Set(cls[sel], grp[sel], a.boot, seed=SEED), {k: v[sel] for k, v in val.items()}, int(sel.sum()),
                          None if area is None else area[sel])
    rows = [("SD 1.5, run 94, no gate", "sd15:new-n"), ("SD 1.5, run 94 NEGATE", "sd15:new-g"),
            ("SD 2.1, no gate", "sd21:inc-n"), ("SD 2.1, run 94 NEGATE", "sd21:inc-g"), ("SD 2.1, run 110 NEGATE", "sd21:new-g")]
    L = ["# Run 110: SD 2.1 gate on richer UNet features vs SD 1.5 NEGATE (`PLAN.md`)\n",
         f"Class-macro mIoU, guided filter; SD 2.1 arms share one capture per item ({'run 110' if adopted else 'run 94: incumbent kept'}); "
         f"SD 1.5 run 94 is its saved capture of the same items; photo / image bootstrap ({a.boot}).",
         f"- chosen `{c['name']}` ({'adopted' if adopted else 'incumbent kept'}), threshold {c['thr']:g}", "",
         "| | " + " | ".join(f"{k} ({v[2]})" for k, v in D.items()) + " |", "|---|" + "---:|" * len(D)]
    for lab, k in rows:
        L.append(f"| {lab} | " + " | ".join(f"{S.miou(V[k]):.3f}" for S, V, _, _ in D.values()) + " |")
    comps = [("SD 2.1 run 110 − SD 1.5 run 94 (NEGATE)", "sd21:new-g", "sd15:new-g"), ("SD 2.1 run 110 − run 94 (NEGATE)", "sd21:new-g", "sd21:inc-g"),
             ("SD 2.1 gate gain, run 110", "sd21:new-g", "sd21:inc-n"), ("SD 2.1 gate gain, run 94", "sd21:inc-g", "sd21:inc-n"),
             ("SD 1.5 gate gain, run 94", "sd15:new-g", "sd15:new-n"), ("SD 2.1 − SD 1.5 (no gate)", "sd21:inc-n", "sd15:new-n")]
    L += ["\n## Differences [95%]\n", "| | " + " | ".join(D) + " |", "|---|" + "---|" * len(D)]
    for lab, x, y in comps:
        cc = []
        for S, V, _, _ in D.values():
            d = S.boot(V[x]) - S.boot(V[y]); cc.append(f"{S.miou(V[x]) - S.miou(V[y]):+.3f} [{np.nanpercentile(d, 2.5):+.3f}, {np.nanpercentile(d, 97.5):+.3f}]")
        L.append(f"| {lab} | " + " | ".join(cc) + " |")
    L += ["\n## Gate gain by object size (mean item IoU change, descriptive)\n", "| Set | area | n | SD 1.5 run 94 | SD 2.1 run 94 | SD 2.1 run 110 |",
          "|---|---|---:|---:|---:|---:|"]
    iou = lambda v: v[:, 0] / np.maximum(v[:, :3].sum(1), 1)
    for lab in ("PASCAL VOC", "PASCAL Context", "COCO-Object"):
        if lab not in D:
            continue
        _, V, _, ar = D[lab]
        for lo, hi in ((0, .02), (.02, .1), (.1, .3), (.3, 1.01)):
            m = (ar >= lo) & (ar < hi)
            g = lambda x, y: float((iou(V[x][m]) - iou(V[y][m])).mean())
            L.append(f"| {lab} | {lo}–{min(hi, 1)} | {int(m.sum())} | {g('sd15:new-g', 'sd15:new-n'):+.3f} | "
                     f"{g('sd21:inc-g', 'sd21:inc-n'):+.3f} | {g('sd21:new-g', 'sd21:inc-n'):+.3f} |")
    real = [k for k in ("PASCAL VOC", "PASCAL Context", "COCO-Object") if k in D]
    gen = [k for k in ("VOC-Sim", "COCO-Cap") if k in D]

    def mean_(ks, x, y):
        pt = np.mean([D[k][0].miou(D[k][1][x]) - D[k][0].miou(D[k][1][y]) for k in ks])
        bd = np.mean([D[k][0].boot(D[k][1][x]) - D[k][0].boot(D[k][1][y]) for k in ks], 0)
        return pt, np.nanpercentile(bd, 2.5), np.nanpercentile(bd, 97.5)
    tests = []
    if len(real) == 3:
        tests += [("Primary: SD 2.1 NEGATE (run 110) − SD 1.5 NEGATE (run 94), mean over the three real sets", real, "sd21:new-g", "sd15:new-g", -0.010, "non-inferiority"),
                  ("Secondary 1: SD 2.1 run 110 − run 94 (NEGATE, same capture), mean over the three real sets", real, "sd21:new-g", "sd21:inc-g", 0.0, "improvement")]
    if len(gen) == 2:
        tests += [("Secondary 2: SD 2.1 NEGATE (run 110) − SD 1.5 NEGATE (run 94), mean over VOC-Sim and COCO-Cap", gen, "sd21:new-g", "sd15:new-g", -0.010, "non-inferiority")]
    for lab, ks, x, y, bar, kind in tests:
        pt, lo, hi = mean_(ks, x, y)
        L.append(f"\n**{lab} = {pt:+.3f} [{lo:+.3f}, {hi:+.3f}] → {'PASSED' if lo > bar else 'FAILED'}** ({kind}: lower bound must be > {bar:+.3f})")
    txt = "\n".join(L) + "\n"; print(txt); OUT.mkdir(parents=True, exist_ok=True); (OUT / f"result{a.tag}.md").write_text(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    for c in ("prof", "fit", "dev", "score", "select", "eval", "report"):
        p = sp.add_parser(c)
        p.add_argument("--src", choices=["voc", "context", "coco", "gvoc", "gcoco"], default="voc")
        p.add_argument("--shard", type=int, default=0); p.add_argument("--num-shards", type=int, default=1)
        p.add_argument("--limit", type=int, default=0); p.add_argument("--workers", type=int, default=16)
        p.add_argument("--boot", type=int, default=2000); p.add_argument("--tag", default="")
    a = ap.parse_args()
    {"prof": prof, "fit": fit, "dev": dev, "score": score, "select": select, "eval": eval_, "report": report}[a.cmd](a)
