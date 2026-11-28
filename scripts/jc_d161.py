#!/usr/bin/env python3
"""runs/61_size_switch/PREREG.md, generated part: capture run 43's half H2 (smoke: 3 H1 images per set) with D1 (tau 0.6),
the tau-1.0 walk, the size-switched S and V0 maps (gated seed); score at 0.55; report Test G.
  capture -> <W>/{set}/<iid>.npz ; report -> runs/61_size_switch/result_generated{suffix}.md
"""
from __future__ import annotations
import argparse, math, os, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import jc_d158 as D  # noqa: E402
E = D.E; G38, G36, T, J, AB, M, R = E.G38, E.G36, E.T, E.J, E.AB, E.M, E.R
A0, THR = 0.20, 0.55
NAMES = ("D1", "tau1", "S", "V0")


def walk(pairs, seed, tau):
    G = 0
    for q, k in pairs:
        q, k = q.to(E.DEV).float(), k.to(E.DEV).float()
        G = G + torch.softmax(torch.bmm(q, k.transpose(1, 2)) / (tau * math.sqrt(q.shape[-1])), dim=-1)
    G = G / len(pairs)
    x = seed.reshape(1, -1).float().T[None].expand(G.shape[0], -1, -1).contiguous(); r = torch.zeros_like(x)
    for n in range(1, 61):
        x = torch.bmm(G, x); r += (0.9 ** n) * x
    del G
    return r.mean(0).T[0].reshape(64, 64)


def mm(x):
    return (x - x.min()) / (x.max() - x.min()).clamp_min(1e-12)


def rows_for(a):
    Sp = E.load_split("")
    rows = [r for r in E.nr.rows(a.set) if r["image_id"] in Sp and Sp[r["image_id"]]["half"] == ("H1" if a.smoke else "H2")]
    rows = sorted(rows, key=lambda r: r["image_id"])
    return rows[:3] if a.smoke else rows[a.shard::a.num_shards]


@torch.no_grad()
def capture(a):
    rt = J.make_runtime(G36.MODEL); md = rt["modules"]; assert md[64] == D.UP[2]
    rt["recorder_class"].extra_sa = (md[16], md[32], D.UP[0], D.UP[1])
    FIT = torch.load(E.WORK / "fit.pt", weights_only=False); Sp = E.load_split("")
    out = a.work / a.set; out.mkdir(parents=True, exist_ok=True)
    for row in rows_for(a):
        iid = row["image_id"]; o = out / f"{iid}.npz"
        if o.exists():
            continue
        t0 = time.perf_counter(); x = Sp[iid]; rec, sample = J.generate(rt, row, a.set); lab = AB.label(row)
        sa = {16: rec.multiscale_qk[md[16]], 32: rec.multiscale_qk[md[32]], 64: rec.sa_qk}
        pairs = list(rec.multiscale_qk[D.UP[0]]) + list(rec.multiscale_qk[D.UP[1]]) + list(rec.sa_qk); assert len(pairs) == 33
        Q = {m: q.to(E.DEV) for m, q in T.qbar(rec).items()}; Tw, Tu = G38.tsums(rec)
        mres = {m: math.isqrt(q.shape[0]) for m, q in Q.items()}; base = {}
        for m, q in Q.items():
            mo, C = E.profile_for(FIT, "H", iid, x, lab, m)
            if mo is not None and C is not None:
                base[m] = M.g_multi(q, mo.to(E.DEV), C.to(E.DEV))
        lr = G36.consensus(base, {m: (1.0 if mres[m] < 64 else 0.0) for m in base})
        seed = G38.make_seed(Tu, G38.powered(lr, Q, E.GAMMA)).float()
        V0, _ = G38.propagate(sa, torch.stack([seed, seed]))
        m6, m1 = mm(walk(pairs, seed, 0.6)), mm(walk(pairs, seed, 1.0)); area = float((m6 >= THR).float().mean())
        maps = torch.stack([m6, m1, m6 if area < A0 else m1, mm(V0[0].float().reshape(64, 64))]).cpu().numpy()
        f58 = D.W / a.set / f"{iid}.npz"; d58 = float("nan")
        if f58.exists():
            z = np.load(f58); n58 = [str(n) for n in z["names"]]; z58 = z["maps"][n58.index("uHL|D1")].astype(np.float32)
            d58 = float(np.abs((z58 - z58.min()) / max(z58.max() - z58.min(), 1e-12) - maps[0]).max())
        tmp = o.with_name(o.stem + ".tmp.npz")
        np.savez(tmp, maps=maps.astype(np.float32), names=np.array(NAMES), area=area, cls=lab, truth=np.asarray(sample.target_mask, bool),
                 wi=x["wi"], half=x["half"], d58=d58)
        os.replace(tmp, o)
        print(f"[d161:{a.set}] {iid} {lab} area {area:.3f} -> {'tau1' if area >= A0 else 'D1'}; D1 vs run 58 {d58:.1e} "
              f"{time.perf_counter() - t0:.1f}s", flush=True)
        J.cleanup(rt, rec, sample); del pairs, sa; torch.cuda.empty_cache()


def load(a, ds):
    fs = sorted(f for f in (a.work / ds).glob("*.npz") if ".tmp" not in f.name); S = {"id": [], "grp": [], "cls": [], "wi": [], "area": [], "d58": []}
    P = {n: [] for n in NAMES}
    for f in fs:
        z = np.load(f); t = torch.from_numpy(z["truth"])
        for i, n in enumerate(str(x) for x in z["names"]):
            m = F.interpolate(torch.from_numpy(z["maps"][i])[None, None], size=t.shape, mode="bilinear", align_corners=False)[0, 0] >= THR
            P[n].append([int((m & t).sum()), int((m & ~t).sum()), int((~m & t).sum())])
        S["id"].append(f.stem); S["grp"].append(f.stem); S["cls"].append(str(z["cls"])); S["wi"].append(bool(z["wi"]))
        S["area"].append(float(z["area"])); S["d58"].append(float(z["d58"]))
    S = {k: np.array(v) for k, v in S.items()}
    for n in NAMES:
        S[n] = np.array(P[n])
    return S


def report(a):
    sub = lambda S, k: {x: (v[k] if isinstance(v, np.ndarray) else v) for x, v in S.items()}
    voc, coco = load(a, "voc"), load(a, "coco")
    if not a.smoke and (len(voc["id"]) != 237 or len(coco["id"]) != 351):
        raise SystemExit(f"incomplete: voc {len(voc['id'])}/237, coco {len(coco['id'])}/351")
    SETS = {"VOC-Sim": voc, "COCO-Cap": coco, "COCO-Cap, word in prompt": sub(coco, coco["wi"]),
            "COCO-Cap, word not in prompt": sub(coco, ~coco["wi"])}
    L = ["# Run 61, generated part: size-switched temperature on half H2 (`PREREG.md`)\n" + ("\n**SMOKE: 3 H1 images per set; numbers not used.**\n" if a.smoke else "")]
    L.append("| Set | n | fires (a ≥ 0.20) | D1 | τ 1.0 | S | V0 | S − D1 [95%] | one-sided p | S − V0 [95%] | τ1 − D1 |\n|---|---:|---:|---:|---:|---:|---:|---|---:|---|---|")
    verdict = {}
    for k, S in SETS.items():
        B = R.Boot(S, a.boot); st = {n: B.stat(S[n]) for n in NAMES}
        d = st["S"][1] - st["D1"][1]; dv = st["S"][1] - st["V0"][1]; p = float(np.mean(d <= 0)); pt = st["S"][0] - st["D1"][0]
        verdict[k] = (pt, p)
        ci = lambda x, y, dd: f"{st[x][0] - st[y][0]:+.3f} [{np.percentile(dd, 2.5):+.3f}, {np.percentile(dd, 97.5):+.3f}]"
        L.append(f"| {k} | {len(S['id'])} | {np.mean(S['area'] >= A0):.2f} | {st['D1'][0]:.3f} | {st['tau1'][0]:.3f} | {st['S'][0]:.3f} | "
                 f"{st['V0'][0]:.3f} | {ci('S', 'D1', d)} | {p:.4f} | {ci('S', 'V0', dv)} | {ci('tau1', 'D1', st['tau1'][1] - st['D1'][1])} |")
    g1 = verdict["VOC-Sim"][1] < 0.025; g2 = verdict["COCO-Cap"][0] >= 0
    L.append(f"\n**Test G:** VOC-Sim one-sided p {verdict['VOC-Sim'][1]:.4f} (< 0.025: {'yes' if g1 else 'no'}); "
             f"COCO-Cap point Δ {verdict['COCO-Cap'][0]:+.3f} (≥ 0: {'yes' if g2 else 'no'}) → **{'PASS' if g1 and g2 else 'FAIL'}**.")
    for k in ("VOC-Sim", "COCO-Cap"):
        S = SETS[k]; L.append(f"\nRegeneration, {k}: D1 here vs run 58's saved D1, max |Δ| of min-max maps: median {np.nanmedian(S['d58']):.1e}, max {np.nanmax(S['d58']):.1e}.")
    txt = "\n".join(L) + "\n"; print(txt)
    (ROOT / "runs/61_size_switch" / f"result_generated{'_smoke' if a.smoke else ''}.md").write_text(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("capture", "report"))
    ap.add_argument("--set", choices=E.SETS, default="voc"); ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args(); a.work = E.WORK / ("d161_smoke" if a.smoke else "d161")
    {"capture": capture, "report": report}[a.cmd](a)
