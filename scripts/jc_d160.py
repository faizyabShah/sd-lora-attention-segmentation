#!/usr/bin/env python3
"""Run 60 (exploratory lab): why D1 loses on generated images. Captures a small LAB subset of run 43's half H1
(VOC-Sim 3 / class, COCO-Cap 4 / class, first by image id) with the 64 x 64 decoder self-attention Q/K of
up_blocks.3.attentions.{0,1,2} attn1 at calls 10-20 saved, plus run 58's seeds and V0 (same code path as jc_d158).
H2 stays untouched for any later confirmation.  -> <W>/{set}/<iid>.npz
"""
from __future__ import annotations
import argparse, collections, math, os, sys, time
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import jc_d158 as D  # noqa: E402
E = D.E; G38, G36, T, J, AB, M = E.G38, E.G36, E.T, E.J, E.AB, E.M
W = Path(os.environ.get("D160_WORK", str(E.WORK / "d160")))
PER = {"voc": 3, "coco": 4}


def lab_rows(ds):
    Sp = E.load_split(""); n = collections.Counter(); out = []
    for r in sorted((r for r in E.nr.rows(ds) if r["image_id"] in Sp and Sp[r["image_id"]]["half"] == "H1"), key=lambda r: r["image_id"]):
        c = Sp[r["image_id"]]["cls"]
        if n[c] < PER[ds]:
            n[c] += 1; out.append(r)
    return out


@torch.no_grad()
def capture(a):
    rt = J.make_runtime(G36.MODEL); md = rt["modules"]; assert md[64] == D.UP[2]
    rt["recorder_class"].extra_sa = (md[16], md[32], D.UP[0], D.UP[1])
    FIT = torch.load(E.WORK / "fit.pt", weights_only=False); Sp = E.load_split("")
    out = W / a.set; out.mkdir(parents=True, exist_ok=True)
    rows = lab_rows(a.set)[a.shard::a.num_shards]
    for row in rows:
        iid = row["image_id"]; o = out / f"{iid}.npz"
        if o.exists():
            continue
        t0 = time.perf_counter(); x = Sp[iid]; rec, sample = J.generate(rt, row, a.set); lab = AB.label(row)
        sa = {16: rec.multiscale_qk[md[16]], 32: rec.multiscale_qk[md[32]], 64: rec.sa_qk}
        pairs = list(rec.multiscale_qk[D.UP[0]]) + list(rec.multiscale_qk[D.UP[1]]) + list(rec.sa_qk)
        assert len(pairs) == 33
        Q = {m: q.to(E.DEV) for m, q in T.qbar(rec).items()}; Tw, Tu = G38.tsums(rec)
        mres = {m: math.isqrt(q.shape[0]) for m, q in Q.items()}; base = {}
        for m, q in Q.items():
            mo, C = E.profile_for(FIT, "H", iid, x, lab, m)
            if mo is not None and C is not None:
                base[m] = M.g_multi(q, mo.to(E.DEV), C.to(E.DEV))
        lr = G36.consensus(base, {m: (1.0 if mres[m] < 64 else 0.0) for m in base})
        seeds = torch.stack([G38.make_seed(Tu), G38.make_seed(Tu, G38.powered(lr, Q, E.GAMMA))]).float()
        V0, _ = G38.propagate(sa, seeds)
        D1 = D.d1(pairs, seeds)
        qs = torch.stack([p[0] for p in pairs]).half().cpu().numpy(); ks = torch.stack([p[1] for p in pairs]).half().cpu().numpy()
        tmp = o.with_name(o.stem + ".tmp.npz")
        np.savez(tmp, q=qs, k=ks, seeds=seeds.cpu().numpy(), V0=V0.cpu().numpy(), D1=D1.cpu().numpy(), cls=lab,
                 truth=np.asarray(sample.target_mask, bool), image=np.asarray(sample.generated_image, np.uint8), wi=x["wi"])
        os.replace(tmp, o)
        print(f"[d160:{a.set}] {iid} {lab} {time.perf_counter() - t0:.1f}s", flush=True)
        J.cleanup(rt, rec, sample); del pairs, sa; torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--set", choices=E.SETS, default="voc")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--num-shards", type=int, default=1)
    capture(ap.parse_args())
