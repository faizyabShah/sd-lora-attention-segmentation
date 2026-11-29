#!/usr/bin/env python3
"""Run 63 (exploratory seed lab, generated part): recapture run 60's lab subset (run 43's H1; 60 VOC-Sim + 80 COCO-Cap)
saving everything a seed lab needs, all from ONE capture: the 64 x 64 decoder self-attention Q/K (33 = 3 layers x 11
calls), per-module head-mean cross-attention over all 77 tokens summed over three thirds of the recorded steps, the
per-module MK4-LR gate (gamma 1), prompt token ids and target positions, the reference seed and V0. -> <W>/{set}/<iid>.npz
"""
from __future__ import annotations
import argparse, math, os, sys, time
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import jc_d158 as D  # noqa: E402
import jc_d160 as D60  # noqa: E402
E = D.E; G38, G36, T, J, AB, M = E.G38, E.G36, E.T, E.J, E.AB, E.M
W = Path(os.environ.get("D162_WORK", str(E.WORK / "d162")))


@torch.no_grad()
def capture(a):
    rt = J.make_runtime(G36.MODEL); md = rt["modules"]; assert md[64] == D.UP[2]
    rt["recorder_class"].extra_sa = (md[16], md[32], D.UP[0], D.UP[1])
    FIT = torch.load(E.WORK / "fit.pt", weights_only=False); Sp = E.load_split("")
    out = W / a.set; out.mkdir(parents=True, exist_ok=True)
    rows = D60.lab_rows(a.set)[a.shard::a.num_shards]
    if a.limit: rows = rows[:a.limit]
    for row in rows:
        iid = row["image_id"]; o = out / f"{iid}.npz"
        if o.exists():
            continue
        t0 = time.perf_counter(); x = Sp[iid]; rec, sample = J.generate(rt, row, a.set); lab = AB.label(row)
        ids = rt["pipe"].tokenizer(row["attribution_prompt"], padding="max_length", max_length=77, truncation=True)["input_ids"]
        sa = {16: rec.multiscale_qk[md[16]], 32: rec.multiscale_qk[md[32]], 64: rec.sa_qk}
        pairs = list(rec.multiscale_qk[D.UP[0]]) + list(rec.multiscale_qk[D.UP[1]]) + list(rec.sa_qk); assert len(pairs) == 33
        Q = {m: q.to(E.DEV) for m, q in T.qbar(rec).items()}; Tw, Tu = G38.tsums(rec)
        mres = {m: math.isqrt(q.shape[0]) for m, q in Q.items()}; base = {}
        for m, q in Q.items():
            mo, C = E.profile_for(FIT, "H", iid, x, lab, m)
            if mo is not None and C is not None:
                base[m] = M.g_multi(q, mo.to(E.DEV), C.to(E.DEV))
        lr = G36.consensus(base, {m: (1.0 if mres[m] < 64 else 0.0) for m in base})
        gate = G38.powered(lr, Q, E.GAMMA)
        seed = G38.make_seed(Tu, gate).float()
        V0, _ = G38.propagate(sa, torch.stack([seed, seed]))
        steps = sorted({e[0] for e in rec.ca_store}); thirds = np.array_split(np.array(steps), 3)
        win = {s: next(i for i, t in enumerate(thirds) if s in t) for s in steps}
        CA = {}
        for step, name, q, kst, mask, scale in rec.ca_store:
            s = q.float() @ kst.float().transpose(-1, -2) * scale
            if mask is not None:
                s = s + mask.float()
            A = s.softmax(-1).mean(0)                                    # head mean [N, 77]
            if name not in CA:
                CA[name] = torch.zeros(3, *A.shape, device=A.device)
            CA[name][win[step]] += A
        mods = sorted(CA)
        # check: target CA summed over all steps / 31 equals tsums' uniform sum
        tg = list(rec.target); chk = max(float((CA[m].sum(0)[:, tg].mean(-1) / 31 - Tu[m]).abs().max()) for m in mods)
        assert chk < 1e-3, chk
        sv = {f"ca|{m}": CA[m].half().cpu().numpy() for m in mods}
        sv.update({f"gate|{m}": gate[m].half().cpu().numpy() for m in mods})
        qs = torch.stack([p[0] for p in pairs]).half().cpu().numpy(); ks = torch.stack([p[1] for p in pairs]).half().cpu().numpy()
        tmp = o.with_name(o.stem + ".tmp.npz")
        np.savez(tmp, q=qs, k=ks, mods=np.array(mods), ids=np.array(ids), tg=np.array(tg), nsteps=len(steps), seed=seed.cpu().numpy(),
                 V0=V0[0].cpu().numpy(), cls=lab, truth=np.asarray(sample.target_mask, bool), wi=x["wi"],
                 image=np.asarray(sample.generated_image, np.uint8), **sv)
        os.replace(tmp, o)
        print(f"[d162:{a.set}] {iid} {lab} mods {len(mods)} steps {len(steps)} chk {chk:.1e} {time.perf_counter() - t0:.1f}s", flush=True)
        J.cleanup(rt, rec, sample); del pairs, sa, CA; torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--set", choices=E.SETS, default="voc")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--num-shards", type=int, default=1); ap.add_argument("--limit", type=int, default=0)
    capture(ap.parse_args())
