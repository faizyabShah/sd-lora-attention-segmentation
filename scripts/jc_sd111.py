"""Run 111: where SD 2.1's gate is weak (diagnostic; runs/111_sd21_gate_diag/PLAN.md).

Runs 94, 109, 110: SD 2.1 NEGATE stays 0.030 below SD 1.5 because its gate adds about half of SD 1.5's gain; the gate's design,
spatial smoothing and feature point were ruled out. This run asks which part is weak, on dev94, for SD 2.1 and SD 1.5 with each
backbone's run 94 choice. Ground truth is used only here, to build oracle parts; nothing is selected or promoted.

Gate variants (same MK4 formula, same modules, same consensus; only the parts change):
  inc   profile positive mean + profile negative clusters (the method)
  oP    oracle positive (mean feature of this photo's in-mask tokens) + profile negatives
  oN    profile positive + oracle negatives (this photo's out-of-mask tokens among the word's top-20% attention, 4 clusters)
  oPN   both oracle: how well the features can separate object from false activation at best (per photo, in-sample)
  orc   perfect gate (mask fraction) — headroom
  none  ungated
Per-module pixel AUC (in-mask vs out-of-mask; all tokens and the word's top-30% "active" tokens) of inc and oPN at every
module below 64 x 64, and of each consensus gate at 64 x 64.

dev   (GPU) --bb --shard --num-shards   maps + AUCs -> <W>/<bb>/maps, <W>/<bb>/auc
score (CPU) --bb                         guided-filter counts -> <W>/<bb>/scores
report(CPU)                              -> OUT/result.md
"""
from __future__ import annotations

import argparse, json, math, os, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jc_sd92 as S92                                                     # noqa: E402
import jc_sd93 as S93                                                     # noqa: E402
import jc_sd94 as S4                                                      # noqa: E402

ROOT = S92.ROOT; CACHE = Path("/home/shafa/sg_comp")
W = Path(os.environ.get("SD111_WORK", str(CACHE / "jc_sd111"))); OUT = ROOT / os.environ.get("SD111_OUT", "runs/111_sd21_gate_diag")
W94 = CACHE / "jc_sd94"; DEVD = W94 / "dev94"; BBS = ("sd21", "sd15")
ARMS = ("none", "inc", "oP", "oN", "oPN", "orc"); GAIN = 4.0; I55 = S92.THRS.index(0.55); SEED = 111


def jload(p):
    return json.loads(Path(p).read_text())


def inc(bb):
    a = dict(jload(W94 / bb / "choice2.json")["arm"]); a["tg"] = tuple(a["tg"])
    assert a["kind"] == "mk4" and a["tg"] == (a["t"],), a
    return a


def auc(s, y):
    """Mann-Whitney AUC of scores s for labels y (bool); nan if a class is empty."""
    import torch
    n1 = int(y.sum()); n0 = int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = torch.empty_like(s); r[s.argsort()] = torch.arange(1, s.numel() + 1, device=s.device, dtype=s.dtype)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def frac_at(T, V, s):
    """mask fraction and valid fraction at side s (image squashed to a square, as the UNet input)."""
    import torch.nn.functional as F
    return F.adaptive_avg_pool2d(T[None, None], s).reshape(-1), F.adaptive_avg_pool2d(V[None, None], s).reshape(-1)


def compute(bb, pipe, rec, fits, img, key, word, mk):
    import torch
    import torch.nn.functional as F
    import jc_lab76 as L76
    import jc_mneg as M
    import jc_realvoc as R
    c = inc(bb); t = c["t"]; side_of = S92.side_of
    T = torch.from_numpy(mk["truth"].astype(np.float32)).to(R.DEV); V = torch.from_numpy((~mk["ignore"].astype(bool)).astype(np.float32)).to(R.DEV)
    with torch.no_grad():
        rec.pair = set(S93.L_UP3)
        L76.one_pass(bb, pipe, rec, img, f"A photograph of a {word}", word, t, S92.PX)
        order = list(rec.ca_order); low = [m for m in order if side_of(m) < 64]; side = {m: side_of(m) for m in order}
        CA = {m: rec.ca[m].float().clone() for m in order}; PQ = [rec.pair_qk[m] for m in S93.L_UP3]
        Hf = {m: S93.heads_split(F.normalize(rec.q[m].permute(1, 0, 2).reshape(rec.q[m].shape[1], -1), dim=-1), rec.q[m].shape[0]) for m in low}
        rec.clear()
        mk4 = fits.D[t][0]; fr = {s: frac_at(T, V, s) for s in {side[m] for m in order}}
        G = {a: {} for a in ("inc", "oP", "oN", "oPN")}; aucs = {}
        for m in low:
            h = Hf[m]; f, v = fr[side[m]]; pin = (f > 0.5) & (v > 0.5); pout = (f < 0.1) & (v > 0.5)
            ip = pin if int(pin.sum()) else (f == f.max())
            mo_o = h[ip].mean(0)
            ca = CA[m]; act = ca >= torch.quantile(ca, 0.8)
            cand = pout & act
            if int(cand.sum()) == 0:
                cand = pout & (ca >= torch.quantile(ca, 0.5))
            C_o = None
            if int(cand.sum()):
                C_o = M.cluster(F.normalize(h[cand], dim=1), 4)[0]
            mo_p, ng = mk4["mo"].get((key, m)), mk4["neg"].get((key, m))
            C_p = None if ng is None else ng[4]
            if mo_p is not None and C_p is not None:
                G["inc"][m] = S93.g_multi(h, mo_p, C_p, GAIN); G["oP"][m] = S93.g_multi(h, mo_o, C_p, GAIN)
            if C_o is not None:
                G["oPN"][m] = S93.g_multi(h, mo_o, C_o, GAIN)
                if mo_p is not None:
                    G["oN"][m] = S93.g_multi(h, mo_p, C_o, GAIN)
            act3 = ca >= torch.quantile(ca, 0.7); lab = pin; keep = pin | pout
            for a in ("inc", "oPN"):
                if m in G[a]:
                    g = G[a][m]
                    aucs[f"{a}|{m}|all"] = auc(g[keep], lab[keep]); aucs[f"{a}|{m}|act"] = auc(g[keep & act3], lab[keep & act3])
        ms = [m for m in order if side[m] in S92.res_set(c["fam"])]; sel = S4.sel_modules(c["src"], low)
        f64, v64 = fr.get(64, frac_at(T, V, 64)); pin64 = (f64 > 0.5) & (v64 > 0.5); keep64 = pin64 | ((f64 < 0.1) & (v64 > 0.5))
        S = []; seed0 = None
        for a in ARMS:
            Gm = None
            if a == "orc":
                Gm = {m: frac_at(T, V, side[m])[0].clamp(0, 1) for m in ms}
            elif a != "none":
                ss = [m for m in sel if m in G[a]]
                if ss:
                    Gm = L76.consensus(G[a], ss, {m: side[m] for m in ms} | {"_64": 64}, 64)
                    aucs[f"{a}|cons64|all"] = auc(Gm["_64"][keep64], pin64[keep64])
            s = 0
            for m in ms:
                vv = CA[m] if Gm is None else CA[m] * Gm[m] ** float(c["gamma"])
                s = s + F.interpolate(vv.reshape(1, 1, side[m], side[m]), size=(64, 64), mode="bilinear", align_corners=False)[0, 0]
            S.append(S92.mm((s / len(ms)).reshape(-1)))
            if a == "none":
                seed0 = S[-1]
        act64 = seed0 >= torch.quantile(seed0, 0.7)
        for a in ("inc", "oP", "oN", "oPN"):
            ss = [m for m in sel if m in G[a]]
            if ss:
                g64 = L76.consensus(G[a], ss, {"_64": 64}, 64)["_64"]
                aucs[f"{a}|cons64|act"] = auc(g64[keep64 & act64], pin64[keep64 & act64])
        S = torch.stack(S); Gr = S92.graph(PQ, float(c["tau"])); Rr = S92.r2(Gr, S, float(c["alpha"]))
        del Gr
    torch.cuda.empty_cache()
    return {a: Rr[i] for i, a in enumerate(ARMS)}, aucs


def dev(a):
    from PIL import Image
    import jc_ours44 as O44
    import jc_realvoc as R
    c = inc(a.bb); pipe, rec = S93.backbone(a.bb); fits = S4.Fits(a.bb, [c]); Wm = R.word_map()
    md = W / a.bb / "maps"; ad = W / a.bb / "auc"; md.mkdir(parents=True, exist_ok=True); ad.mkdir(parents=True, exist_ok=True)
    X = jload(DEVD / "items.json")[a.shard::a.num_shards][: a.limit or None]; rd = W94 / a.bb / "s2" / "maps"; rk = S4.name(c); nchk = 0
    for x in X:
        o = md / f"{x['id']}.npz"
        if o.exists():
            continue
        t0 = time.perf_counter(); key, word = O44.keyword({"coco60d": "coco"}.get(x["col"], x["col"]), x["name"], Wm)
        img = np.asarray(Image.open(ROOT / x["path"]).convert("RGB")); mk = np.load(DEVD / "masks" / f"{x['id']}.npz")
        res, au = compute(a.bb, pipe, rec, fits, img, key, word, mk)
        d = {k: v.reshape(64, 64).float().cpu().numpy().astype(np.float16) for k, v in res.items()}
        assert all(np.isfinite(v).all() for v in d.values())
        if nchk < 3 and (rd / o.name).exists():
            dm = float(np.abs(d["inc"].astype(np.float32) - np.load(rd / o.name)[rk].astype(np.float32)).max()); nchk += 1
            print(f"  check inc vs stored run 94 dev map: {dm:.1e}", flush=True); assert dm < 0.05
        np.savez(ad / f"{x['id']}.npz", names=np.array(list(au)), vals=np.array(list(au.values()), np.float64))
        tmp = o.with_name(o.stem + ".tmp.npz"); np.savez(tmp, **d); os.replace(tmp, o)
        print(f"[sd111:dev:{a.bb}] {x['id']} {x['name']} {time.perf_counter() - t0:.1f}s", flush=True)


def score(a):
    from multiprocessing import get_context
    X = {x["id"]: x for x in jload(DEVD / "items.json")}; od = W / a.bb / "scores"; od.mkdir(parents=True, exist_ok=True)
    jobs = [(str(f), str(ROOT / X[f.stem]["path"]), str(DEVD / "masks" / f.name), str(od / f.name))
            for f in sorted((W / a.bb / "maps").glob("*.npz")) if ".tmp" not in f.name]
    with get_context("fork").Pool(a.workers) as p:
        list(p.imap_unordered(S92._score_one, jobs, chunksize=4))
    print(f"scored {len(jobs)} ({a.bb})", flush=True)


def report(a):
    from collections import defaultdict
    X = jload(DEVD / "items.json"); L = ["# Run 111: where SD 2.1's gate is weak (diagnostic, dev94; `PLAN.md`)\n",
                                         "Oracle parts use ground truth (diagnostic only). Class-macro mIoU at 0.55, guided filter, mean of the dev columns; "
                                         "pixel AUC in-mask (> 50 %) vs out-of-mask (< 10 %) tokens, mean over items.\n"]
    sc = {}; A = {}
    for bb in BBS:
        per = {}
        for f in sorted((W / bb / "scores").glob("*.npz")):
            if ".tmp" not in f.name:
                z = np.load(f); per[f.stem] = {str(k): c for k, c in zip(z["keys"], z["c"])}
        it = [x for x in X if x["id"] in per]
        if not it:
            continue
        E = S4.Cols(it, a.boot); C = {k: np.stack([per[x["id"]][k] for x in it]) for k in ARMS}
        bi = E.boot(C["inc"][:, I55])
        sc[bb] = {k: (E.score(C[k][:, I55]), E.cols(C[k][:, I55]), np.percentile(E.boot(C[k][:, I55]) - bi, [2.5, 97.5])) for k in ARMS}
        acc = defaultdict(list)
        for x in it:
            p = W / bb / "auc" / f"{x['id']}.npz"
            if p.exists():
                z = np.load(p)
                for n, v in zip(z["names"], z["vals"]):
                    if np.isfinite(v):
                        acc[str(n)].append(float(v))
        A[bb] = {k: (float(np.mean(v)), len(v)) for k, v in acc.items()}
        sc[bb]["_n"] = len(it)
    nm = {"none": "no gate", "inc": "profile gate (method)", "oP": "oracle positive + profile negatives",
          "oN": "profile positive + oracle negatives", "oPN": "oracle positive + oracle negatives", "orc": "perfect gate (mask)"}
    L += ["## Dev mIoU by gate variant\n", "| Gate | " + " | ".join(f"{bb} ({sc[bb]['_n']})" for bb in sc) + " | " +
          " | ".join(f"{bb} − method [95%]" for bb in sc) + " |", "|---|" + "---:|" * (2 * len(sc))]
    for k in ARMS:
        L.append(f"| {nm[k]} | " + " | ".join(f"{sc[bb][k][0]:.4f}" for bb in sc) + " | " +
                 " | ".join(f"{sc[bb][k][0] - sc[bb]['inc'][0]:+.4f} [{sc[bb][k][2][0]:+.4f}, {sc[bb][k][2][1]:+.4f}]" for bb in sc) + " |")
    L += ["\nShare of the perfect-gate headroom (variant − no gate) / (perfect − no gate):\n", "| Gate | " + " | ".join(sc) + " |", "|---|" + "---:|" * len(sc)]
    for k in ("inc", "oP", "oN", "oPN"):
        L.append(f"| {nm[k]} | " + " | ".join(f"{(sc[bb][k][0] - sc[bb]['none'][0]) / max(sc[bb]['orc'][0] - sc[bb]['none'][0], 1e-9):.2f}" for bb in sc) + " |")
    cols = list(next(iter(sc.values()))["inc"][1])
    L += ["\nBy dev column:\n", "| Gate | " + " | ".join(f"{bb} {c}" for bb in sc for c in cols) + " |", "|---|" + "---:|" * (len(sc) * len(cols))]
    for k in ARMS:
        L.append(f"| {nm[k]} | " + " | ".join(f"{sc[bb][k][1][c]:.3f}" for bb in sc for c in cols) + " |")
    L += ["\n## Consensus gate AUC (64 x 64, the incumbent's modules)\n", "| Gate | " + " | ".join(f"{bb} all | {bb} active" for bb in A) + " |",
          "|---|" + "---:|" * (2 * len(A))]
    for k in ("inc", "oP", "oN", "oPN"):
        L.append(f"| {nm[k]} | " + " | ".join(f"{A[bb].get(f'{k}|cons64|all', (np.nan,))[0]:.3f} | {A[bb].get(f'{k}|cons64|act', (np.nan,))[0]:.3f}" for bb in A) + " |")
    for bb in A:
        mods = sorted({n.split("|")[1] for n in A[bb] if n.split("|")[1] != "cons64"}, key=lambda m: (S92.side_of(m), m))
        L += [f"\n## Per-module AUC, {bb} (method gate / oracle-part gate; all tokens, active tokens)\n",
              "| Module | side | method all | method active | oracle all | oracle active |", "|---|---:|---:|---:|---:|---:|"]
        for m in mods:
            g = lambda k: A[bb].get(k, (np.nan,))[0]
            L.append(f"| `{m}` | {S92.side_of(m)} | {g(f'inc|{m}|all'):.3f} | {g(f'inc|{m}|act'):.3f} | {g(f'oPN|{m}|all'):.3f} | {g(f'oPN|{m}|act'):.3f} |")
    txt = "\n".join(L) + "\n"; print(txt); OUT.mkdir(parents=True, exist_ok=True); (OUT / f"result{a.tag}.md").write_text(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    for c in ("dev", "score", "report"):
        p = sp.add_parser(c); p.add_argument("--bb", choices=list(BBS), default="sd21")
        p.add_argument("--shard", type=int, default=0); p.add_argument("--num-shards", type=int, default=1)
        p.add_argument("--limit", type=int, default=0); p.add_argument("--workers", type=int, default=16)
        p.add_argument("--boot", type=int, default=2000); p.add_argument("--tag", default="")
    a = ap.parse_args()
    {"dev": dev, "score": score, "report": report}[a.cmd](a)
