#!/usr/bin/env python3
"""Run 115 (env trdp): run 85 (the gate inside DiffSegmenter, iSeg and NERVE; NERVE's walk from our seeds) repeated with the
adopted paper 2 gate (run 94, SD 1.5: head-normalised MK4 gate, F-filtered negatives, K = 4, consensus of mid_block +
up_blocks.1, protocol 144). runs/115_plugin_gate/PLAN.md.

gate  (GPU) [--src voc|context|coco --shard k --num-shards n] per run 44 primary item: one SD 1.5 pass exactly as run 114's
      `ours` arm (t = 100, "A photograph of a <word>"), consensus gate G at 64 x 64 (clamped to [0, 1]); no fit for the word
      -> G = 1 (the gate cannot act, counted). Check: the seed CA * G of the 4 + 3 + 3 modules (r8-16-64) reproduces run 114's
      `ours|seed` of the same item (first 5 items with a run 114 capture, max abs diff < 0.05).
      -> <W>/gate/<set>/<id>.npz {g (float16 64 x 64), nlow, word}  (run 82's format, read by jc_diffseg85 / jc_iseg85 /
      jc_nerve85 through LAB85_GATE=<W>)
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
import jc_sd94 as S4                                                      # noqa: E402

W = Path(os.environ.get("G115_WORK", "/home/shafa/sg_comp/jc_gate115"))


def gate(a):
    import torch
    import torch.nn.functional as F
    import jc_lab76 as L76
    import jc_realvoc as R
    pipe, rec = S93.backbone(D.BB); fits = D.Fits114(); Wm = R.word_map(); c = D.method()
    out = W / "gate" / a.src; out.mkdir(parents=True, exist_ok=True); ref = D.W / f"cap_real_{a.src}"; nchk = nmiss = 0
    for x in S92.eval_items(a):
        o = out / f"{x['id']}.npz"
        if o.exists():
            continue
        t0 = time.perf_counter(); img, key, word, cls = S92.eval_image(a.src, x, Wm)
        with torch.no_grad():
            rec.pair = set(); L76.one_pass(D.BB, pipe, rec, img, f"A photograph of a {word}", word, D.T, S92.PX)
            order = list(rec.ca_order); side = {m: S92.side_of(m) for m in order}; low = [m for m in order if side[m] < 64]
            U = {m: F.normalize(rec.q[m].permute(1, 0, 2).reshape(rec.q[m].shape[1], -1), dim=-1) for m in low}
            H = {m: rec.q[m].shape[0] for m in low}; CA = {m: rec.ca[m].float().clone() for m in order}; rec.clear()
            g = D.gates(fits, "ours", key, low, U, H); sel = [m for m in S4.sel_modules(c["src"], low) if m in g]
            ms = [m for m in order if side[m] in S92.res_set(c["fam"])]
            if sel:
                Gm = L76.consensus(g, sel, {m: side[m] for m in ms} | {"_64": 64}, 64); G = Gm["_64"].reshape(64, 64).clamp(0, 1)
            else:
                Gm = {}; G = torch.ones(64, 64, device=CA[order[0]].device); nmiss += 1
            if nchk < 5 and (ref / f"{x['id']}.npz").exists():
                v = 0
                for m in ms:
                    a_ = CA[m] * Gm[m].clamp(0, 1) ** float(c["gamma"]) if m in Gm else CA[m]
                    v = v + F.interpolate(a_.reshape(1, 1, side[m], side[m]), size=(64, 64), mode="bilinear", align_corners=False)[0, 0]
                s = S92.mm((v / len(ms)).reshape(-1)).float().cpu().numpy().reshape(64, 64)
                z = np.load(ref / f"{x['id']}.npz"); nm = [str(n) for n in z["names"]]
                d_ = float(np.abs(s - z["maps"][nm.index("ours|seed")].astype(np.float32)).max())
                print(f"  check seed vs run 114 ours|seed: {d_:.1e}", flush=True); assert d_ < 0.05; nchk += 1
        Gn = G.float().cpu().numpy(); assert np.isfinite(Gn).all()
        tmp = o.with_name(o.stem + ".tmp.npz"); np.savez(tmp, g=Gn.astype(np.float16), nlow=len(sel), word=word); os.replace(tmp, o)
        print(f"[g115:{a.src}] {x['id']} {cls} sel {len(sel)} mean {Gn.mean():.3f} {time.perf_counter() - t0:.2f}s", flush=True)
        torch.cuda.empty_cache()
    print(f"[g115:{a.src}] done shard {a.shard}; items without a gate: {nmiss}; checks {nchk}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("gate"); p.add_argument("--src", required=True, choices=["voc", "context", "coco"])
    p.add_argument("--shard", type=int, default=0); p.add_argument("--num-shards", type=int, default=1); p.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(); {"gate": gate}[a.cmd](a)
