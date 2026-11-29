#!/usr/bin/env python3
"""runs/64_reseed_confirm/PREREG.md, generated part: capture run 43's half H2 (smoke: 3 H1 images per set) with V0, D1 and
the re-seeding walk R2 (gated seed); score at 0.55; report Test G (non-inferiority of R2 to V0).
  capture -> <W>/{set}/<iid>.npz ; report -> runs/64_reseed_confirm/result_generated.md (smoke -> tmp/r64)
"""
from __future__ import annotations
import argparse, math, os, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import jc_d158 as D  # noqa: E402
E = D.E; G38, G36, T, J, AB, M, R = E.G38, E.G36, E.T, E.J, E.AB, E.M, E.R
THR = 0.55
NAMES = ("D1", "R2", "V0")


def graph(pairs, tau=0.6):
    G = 0
    for q, k in pairs:
        q, k = q.to(E.DEV).float(), k.to(E.DEV).float()
        G = G + torch.softmax(torch.bmm(q, k.transpose(1, 2)) / (tau * math.sqrt(q.shape[-1])), dim=-1)
    return G / len(pairs)


def walk(G, x):
    x = x.reshape(1, -1).float().T[None].expand(G.shape[0], -1, -1).contiguous(); r = torch.zeros_like(x)
    for n in range(1, 61):
        x = torch.bmm(G, x); r += (0.9 ** n) * x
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
        G = graph(pairs); s = mm(seed.reshape(64, 64)); d1 = mm(walk(G, s)); r = d1
        for _ in range(2):
            r = mm(walk(G, torch.maximum(s, (r >= THR).float())))
        del G; area = float(((r >= THR) & ~(d1 >= THR)).float().mean())      # pixels added by the rounds
        maps = torch.stack([d1, r, mm(V0[0].float().reshape(64, 64))]).cpu().numpy()
        f58 = E.WORK / "d161" / a.set / f"{iid}.npz"; d58 = float("nan")    # run 61's D1 on the same image
        if f58.exists():
            z = np.load(f58); n58 = [str(n) for n in z["names"]]; d58 = float(np.abs(z["maps"][n58.index("D1")] - maps[0]).max())
        tmp = o.with_name(o.stem + ".tmp.npz")
        np.savez(tmp, maps=maps.astype(np.float32), names=np.array(NAMES), area=area, cls=lab, truth=np.asarray(sample.target_mask, bool),
                 wi=x["wi"], half=x["half"], d58=d58)
        os.replace(tmp, o)
        print(f"[d164:{a.set}] {iid} {lab} added {area:.3f}; D1 vs run 61 {d58:.1e} "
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
    L = ["# Run 64, generated part: re-seeding walk R2 on half H2 (`PREREG.md`)\n" + ("\n**SMOKE: 3 H1 images per set; numbers not used.**\n" if a.smoke else "")]
    L.append("| Set | n | added by rounds | V0 | D1 | R2 | R2 − V0 [95%] | 5th pct | R2 − D1 [95%] | D1 − V0 |\n|---|---:|---:|---:|---:|---:|---|---:|---|---|")
    lo = {}
    for k, S in SETS.items():
        B = R.Boot(S, a.boot); st = {n: B.stat(S[n]) for n in NAMES}
        ci = lambda x, y: (st[x][0] - st[y][0], st[x][1] - st[y][1])
        f = lambda t: f"{t[0]:+.3f} [{np.percentile(t[1], 2.5):+.3f}, {np.percentile(t[1], 97.5):+.3f}]"
        rv = ci("R2", "V0"); lo[k] = float(np.percentile(rv[1], 5))
        L.append(f"| {k} | {len(S['id'])} | {np.mean(S['area']):.3f} | {st['V0'][0]:.3f} | {st['D1'][0]:.3f} | {st['R2'][0]:.3f} | "
                 f"{f(rv)} | {lo[k]:+.3f} | {f(ci('R2', 'D1'))} | {f(ci('D1', 'V0'))} |")
    ok = lo["VOC-Sim"] > -0.010 and lo["COCO-Cap"] > -0.010
    L.append(f"\n**Test G:** one-sided 95% lower bound of R2 − V0: VOC-Sim {lo['VOC-Sim']:+.3f}, COCO-Cap {lo['COCO-Cap']:+.3f} "
             f"(both > −0.010: {'yes' if ok else 'no'}) → **{'PASS' if ok else 'FAIL'}**.")
    for k in ("VOC-Sim", "COCO-Cap"):
        S = SETS[k]; L.append(f"\nRegeneration, {k}: D1 here vs run 61's D1, max |Δ| of min-max maps: median {np.nanmedian(S['d58']):.1e}, max {np.nanmax(S['d58']):.1e}.")
    txt = "\n".join(L) + "\n"; print(txt)
    out = Path("/home/shafa/sg_comp/tmp/r64/result_generated_smoke.md") if a.smoke else ROOT / "runs/64_reseed_confirm/result_generated.md"
    out.write_text(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("capture", "report"))
    ap.add_argument("--set", choices=E.SETS, default="voc"); ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args(); a.work = E.WORK / ("d164_smoke" if a.smoke else "d164")
    {"capture": capture, "report": report}[a.cmd](a)
