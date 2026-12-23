#!/usr/bin/env python3
"""Run 104 (runs/104_flux_negatives/PLAN.md): are the gate's negatives the problem on Flux? Exploratory, label-using, dev94[::2].

Per gate layer: AUC among high-seed tokens (object vs not) of MK4 scores with positives {L: leave-one-out true object mean,
P: label-free profile} x negatives {none, FA: leave-one-out real false-activation mean, AW: the profile's absent-word
centroids}; plus cos(FA, nearest AW), cos(L, FA), cos(P, L).

fx   (GPU, renyi) Flux: run 103 blocks (q, o; seed / walk; F / N) and run 101 blocks (q raw; N / F) -> <W>/fx/<id>.npz
sd   (GPU)        SD 1.5: 8 / 16 modules, run 94 head MK4 fits, run 102's feature dump              -> <W>/sd.npz
report (CPU)                                                                                         -> <OUT>/result.md
"""
from __future__ import annotations

import argparse, json, os, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import jc_flux100 as B                                                    # noqa: E402
import jc_d102 as D2                                                      # noqa: E402

CACHE = Path("/home/shafa/sg_comp")
W = Path(os.environ.get("D104_WORK", str(CACHE / "jc_d104")))
OUT = ROOT / os.environ.get("D104_OUT", "runs/104_flux_negatives")
W102, W103, W101 = D2.W, CACHE / "jc_flux103", CACHE / "jc_flux101"
GAIN = 4.0
CELLS = ("L", "L+FA", "L+AW", "P", "P+FA", "P+AW")
SIMS = ("cos(FA,AW)", "cos(L,FA)", "cos(P,L)")
V103 = [(b, f, p, fi) for b in ("d14", "d16", "d18", "s0") for f in ("q", "o") for p in ("seed", "walk") for fi in ("F", "N")]
V101 = [(b, "q", "r101", fi) for b in ("d3", "d8", "d13", "d18", "s9", "s28") for fi in ("N", "F")]
GATE103 = [("s0", "q", "walk", "F")]                                      # run 103's chosen gate
GATE101 = [(b, "q", "r101", "N") for b in ("d3", "d8", "d13", "d18", "s9", "s28")]   # run 101's chosen gate


def cells(u, obj, fa, hi, L, FA, P, AW):
    """u: unit features [N, D]; L, FA, P: [D] (means); AW: [K, D] -> 6 AUCs + 3 cosines."""
    import torch.nn.functional as F
    import jc_sd93 as S93
    pos, neg = obj & hi, hi & ~obj
    a = lambda s: D2.auc(s[pos], s[neg])
    out = [a(u @ F.normalize(L, dim=0)), a(S93.g_multi(u, L, FA[None], GAIN)), a(S93.g_multi(u, L, AW, GAIN)),
           a(u @ F.normalize(P, dim=0)), a(S93.g_multi(u, P, FA[None], GAIN)), a(S93.g_multi(u, P, AW, GAIN))]
    n = lambda v: F.normalize(v, dim=-1)
    sims = [float((n(AW) @ n(FA)).max()), float(n(L) @ n(FA)), float(n(P) @ n(L))]
    return out + sims


def _fx_fits():
    import torch
    P = {}
    for b in ("d14", "d16", "d18", "s0"):
        for (f, p, fi), d in torch.load(W103 / "fit" / f"{b}.pt", weights_only=False)["fits"].items():
            P[(b, f, p, fi)] = d
    for b in ("d3", "d8", "d13", "d18", "s9", "s28"):
        for (f, fi), d in torch.load(W101 / "fit" / f"{b}.pt", weights_only=False)["fits"].items():
            if f == "raw":
                P[(b, "q", "r101", fi)] = d
    return P


def fx(a):
    """Flux: one forward per dev item with a hook on the needed blocks; LOO sums from run 102's stage 1 (scan1)."""
    import torch
    from PIL import Image
    import jc_realvoc as R
    c = json.loads((W101 / "choice4.json").read_text())["arm"]; Wm = R.word_map(); pipe, rec = D2.load_fx()
    acc = defaultdict(lambda: 0); cnt = defaultdict(lambda: np.zeros(2))
    for f in sorted((W102 / "scan1").glob("*.pt")):
        z = torch.load(f, weights_only=False)
        for k, v in z["acc"].items():
            acc[k] = acc[k] + v
        for k, v in z["cnt"].items():
            cnt[k] += v
    bi = {b: i for i, b in enumerate(D2.FX_BLOCKS)}; fi_ = {f: j for j, f in enumerate(D2.FEATS)}
    FT = _fx_fits(); V = V103 + V101; need = sorted({v[0] for v in V})
    od = W / "fx"; od.mkdir(parents=True, exist_ok=True)
    for x in D2.items(a):
        o = od / f"{x['id']}.npz"
        if o.exists():
            continue
        t0 = time.perf_counter(); key, word = B.key_word(x["col"], x["name"], Wm)
        seed = np.load(W102 / "pfx" / f"{x['id']}.npz")["seed"]; obj, fa, hi, valid = D2._labels(x, seed)
        feats = {}

        def hook(bname, fs):
            if bname in need:
                feats[bname] = {k: fs[k] for k in ("q", "o")}
        rec.scan = hook; rec.on = False
        B.forward(pipe, rec, np.asarray(Image.open(ROOT / x["path"]).convert("RGB")), word, c["sigma"], ())
        rec.scan = None
        res = np.full((len(V), len(CELLS) + len(SIMS)), np.nan, np.float32)
        no, nf = int(obj.sum()), int(fa.sum()); A_ = acc.get(key); C_ = cnt[key]
        for i, (b, f, p, fit) in enumerate(V):
            d = FT.get((b, f, p, fit)); mo = d["mo"].get((key, b)) if d else None; aw = d["neg"].get((key, b)) if d else None
            if A_ is None or mo is None or aw is None or C_[0] - no < 1 or C_[1] - nf < 1:
                continue
            u = feats[b][f]; own = torch.stack([u[obj].sum(0), u[fa].sum(0)]).cpu()
            S = A_[bi[b], fi_[f]] - own
            L = (S[0] / (C_[0] - no)).cuda(); FA = (S[1] / (C_[1] - nf)).cuda()
            res[i] = cells(u, obj, fa, hi, L, FA, mo.cuda().float(), aw.cuda().float())
        np.savez(o, res=res, key=key, nhi=int(hi.sum()))
        rec.clear()
        print(f"[d104:fx] {x['id']} {word} {time.perf_counter() - t0:.1f}s", flush=True)


def sd(a):
    """SD 1.5: run 94 head MK4 (the paper gate) at its first gate step; LOO L / FA in the same head-normalised space."""
    import torch
    import torch.nn.functional as F
    import jc_realvoc as R
    import jc_sd93 as S93, jc_sd94 as S94
    xg = S94.eval_arms("sd15")["new-g"]; fits = S94.Fits("sd15", [xg]); t = xg["tg"][0]; mk4 = fits.D[t][0]
    Wm = R.word_map(); X = [x for x in B.dev_items() if (W102 / "f15" / f"{x['id']}.npz").exists()]
    keys = {x["id"]: B.key_word(x["col"], x["name"], Wm)[0] for x in X}
    first = np.load(W102 / "f15" / f"{X[0]['id']}.npz"); mods = [m for m in first.files if m not in ("seed", "H")]
    Hm = dict(zip(mods, first["H"].tolist()))
    per, acc = {}, defaultdict(lambda: defaultdict(lambda: [0, np.zeros(2)]))
    for x in X:
        z = np.load(W102 / "f15" / f"{x['id']}.npz"); d = {}
        for m in mods:
            u = S93.heads_split(torch.from_numpy(z[m].astype(np.float32)).cuda(), Hm[m]); side = int(round(u.shape[0] ** 0.5))
            obj, fa, hi, _ = D2._labels(x, z["seed"], side); own = torch.stack([u[obj].sum(0), u[fa].sum(0)])
            d[m] = (u, obj, fa, hi, own, np.array([int(obj.sum()), int(fa.sum())]))
            e = acc[keys[x["id"]]][m]; e[0] = e[0] + own; e[1] = e[1] + d[m][5]
        per[x["id"]] = d
    res = np.full((len(X), len(mods), len(CELLS) + len(SIMS)), np.nan, np.float32)
    for i, x in enumerate(X):
        k = keys[x["id"]]
        for j, m in enumerate(mods):
            u, obj, fa, hi, own, n = per[x["id"]][m]; S, C_ = acc[k][m]; S = S - own; C_ = C_ - n
            mo, aw = mk4["mo"].get((k, m)), mk4["neg"].get((k, m))
            if mo is None or aw is None or C_[0] < 1 or C_[1] < 1:
                continue
            res[i, j] = cells(u, obj, fa, hi, S[0] / C_[0], S[1] / C_[1], mo.float().cuda(), aw[4].float().cuda())
    W.mkdir(parents=True, exist_ok=True)
    np.savez(W / "sd.npz", res=res, mods=np.array(mods), ids=np.array([x["id"] for x in X]),
             gate=np.array([m in S94.sel_modules(xg["src"], mods) for m in mods]))
    print(f"[d104:sd] {len(X)} items, {len(mods)} modules", flush=True)


def report(a):
    L = ["# Run 104: are the gate's negatives the problem on Flux? (exploratory, label-using, dev94[::2]; `PLAN.md`)\n",
         "AUC among high-seed tokens (ungated seed ≥ 0.4), object vs not, mean over items (0.5 = chance). L / FA: leave-one-out "
         "true object / real false-activation means; P / AW: the label-free profile / its absent-word centroids. "
         "**P + AW is the gate actually used.**\n",
         "| Backbone | layer | feature | profile | fit | items | " + " | ".join(CELLS + SIMS) + " |", "|---|---|---|---|---|---:|" + "---:|" * (len(CELLS) + len(SIMS))]
    summ = []
    z = np.load(W / "sd.npz"); r = z["res"]; ok = ~np.isnan(r[..., 0])
    for j, m in enumerate(z["mods"]):
        v = np.nanmean(r[:, j], 0); short = str(m).replace(".transformer_blocks.0.attn2", "").replace("attentions.", "a")
        L.append(f"| SD 1.5 | {short}{' (gate)' if z['gate'][j] else ''} | q head | run 94 | F | {int(ok[:, j].sum())} | " + " | ".join(f"{x:.3f}" for x in v) + " |")
    g = z["gate"]; summ.append(("SD 1.5 paper gate (its modules)", np.nanmean(r[:, g].reshape(-1, r.shape[-1]), 0)))
    fs = sorted(f for f in (W / "fx").glob("*.npz"))
    if fs:
        R_ = np.stack([np.load(f)["res"] for f in fs]); V = V103 + V101
        for i, (b, f, p, fi) in enumerate(V):
            n = int((~np.isnan(R_[:, i, 0])).sum())
            L.append(f"| Flux | {b} | {f} | {'run 101' if p == 'r101' else 'run 103 ' + p} | {fi} | {n} | " + " | ".join(f"{x:.3f}" for x in np.nanmean(R_[:, i], 0)) + " |")
        for lab, G in (("Flux run 103 gate (s0 q walk F)", GATE103), ("Flux run 101 gate (6 blocks q N)", GATE101),
                       ("Flux all run 103 variants", V103)):
            ix = [V.index(v) for v in G]; summ.append((lab, np.nanmean(R_[:, ix].reshape(-1, R_.shape[-1]), 0)))
    L += ["\n## Summary (mean over the gate's layers and items)\n", "| | " + " | ".join(CELLS + SIMS) + " | L+FA − L+AW | L+FA − P+FA |",
          "|---|" + "---:|" * (len(CELLS) + len(SIMS) + 2)]
    for lab, v in summ:
        L.append(f"| {lab} | " + " | ".join(f"{x:.3f}" for x in v) + f" | {v[1] - v[2]:+.3f} | {v[1] - v[4]:+.3f} |")
    txt = "\n".join(L) + "\n"; print(txt); OUT.mkdir(parents=True, exist_ok=True); (OUT / "result.md").write_text(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("fx", "sd", "report"))
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(); W.mkdir(parents=True, exist_ok=True)
    {"fx": fx, "sd": sd, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
