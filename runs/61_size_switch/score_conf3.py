"""runs/61_size_switch/PREREG.md, Test R: S vs D1 on conf3 (80 fresh photos), scored once. Also tau 1.0 and V0."""
import sys; sys.path.insert(0, "scripts")
from pathlib import Path
import numpy as np, torch
from lab59_lib import load_set, Item, Board, graph, walk, mmt, SMALL, COLS
A0 = 0.20
smoke = len(sys.argv) > 1 and sys.argv[1] == "--smoke"
S0 = "dev" if smoke else "conf3"; X = load_set(S0, limit=6 if smoke else 0); B = Board(X); fires = {}
with torch.no_grad():
    for x in X:
        it = Item(x, S0); s = it.seed()
        m6 = mmt(walk(graph(it, tau=0.6), s)); m1 = mmt(walk(graph(it, tau=1.0), s)); a = float((m6 >= 0.55).float().mean())
        fires[x["id"]] = a >= A0
        for k, v in (("D1", m6), ("tau1", m1), ("S", m6 if a < A0 else m1), ("V0", it.V0(s))):
            B.add(k, x["id"], it.counts(v))
        del it; torch.cuda.empty_cache()
# one-sided 95% lower bound: recompute the bootstrap draws as Board.delta does
Ta, Ua = B.mats("S"); Tb, Ub = B.mats("D1")
m = lambda T, U, w: np.where((w @ U) > 0, (w @ T) / np.maximum(w @ U, 1e-9), np.nan)
d = np.nanmean(m(Ta, Ua, B.Wb), 1) - np.nanmean(m(Tb, Ub, B.Wb), 1); pt = B.miou("S") - B.miou("D1"); lo = float(np.percentile(d, 5))
L = [f"# Run 61, real part: Test R on {S0} (`PREREG.md`)\n" + ("\n**SMOKE on 6 dev items; numbers not used.**\n" if smoke else ""),
     f"{len(X)} items, {len(B.photos)} photos; switch fires on {np.mean(list(fires.values())):.2f} of items "
     + ", ".join(f"{c} {np.mean([fires[x['id']] for x in X if x['col'] == c]):.2f}" for c in COLS) + ".\n",
     "| Map | mIoU |\n|---|---:|"] + [f"| {k} | {B.miou(k):.3f} |" for k in ("D1", "tau1", "S", "V0")]
L += ["", "```"] + [B.line(k, "D1") for k in ("tau1", "S", "V0")] + [B.line("S", "V0"), "```", "",
      f"**Test R:** S − D1 = {pt:+.3f}, one-sided 95% lower bound {lo:+.3f} (> −0.010: {'yes' if lo > -0.010 else 'no'}) → **{'PASS' if lo > -0.010 else 'FAIL'}**."]
txt = "\n".join(L) + "\n"; print(txt)
Path(f"runs/61_size_switch/result_conf3{'_smoke' if smoke else ''}.md").write_text(txt)
