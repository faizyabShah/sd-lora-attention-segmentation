"""runs/64_reseed_confirm/PREREG.md, Test R: R2 (re-seeding walk) vs V0 on conf4 (80 fresh photos), scored once. Also D1.
usage: score_conf4.py [--smoke]   (smoke: 6 dev items, written to tmp)"""
import sys; sys.path.insert(0, "scripts")
from pathlib import Path
import numpy as np, torch
from lab59_lib import load_set, Item, Board, graph, walk, mmt, SMALL, COLS
smoke = "--smoke" in sys.argv
S0 = "dev" if smoke else "conf4"; X = load_set(S0, limit=6 if smoke else 0); B = Board(X); added = []
with torch.no_grad():
    for x in X:
        it = Item(x, S0); s = mmt(it.seed().reshape(-1).float()); G = graph(it, tau=0.6)
        r = mmt(walk(G, s)); d1 = r; m0 = r >= 0.55
        for _ in range(2):
            r = mmt(walk(G, torch.maximum(s, (r >= 0.55).float())))
        added.append(float(((r >= 0.55) & ~m0).float().mean()))
        for k, v in (("D1", d1), ("R2", r), ("V0", it.V0(s.reshape(64, 64)))):
            B.add(k, x["id"], it.counts(v.reshape(64, 64)))
        del it, G; torch.cuda.empty_cache()
def draws(a, b):
    Ta, Ua = B.mats(a); Tb, Ub = B.mats(b)
    m = lambda T, U, w: np.where((w @ U) > 0, (w @ T) / np.maximum(w @ U, 1e-9), np.nan)
    return np.nanmean(m(Ta, Ua, B.Wb), 1) - np.nanmean(m(Tb, Ub, B.Wb), 1)
d = draws("R2", "V0"); p = float(np.mean(d <= 0)); pt = B.miou("R2") - B.miou("V0")
L = [f"# Run 64, real part: Test R on {S0} (`PREREG.md`)\n" + ("\n**SMOKE on 6 dev items; numbers not used.**\n" if smoke else ""),
     f"{len(X)} items, {len(B.photos)} photos. Pixels added by the two re-seed rounds: mean {np.mean(added):.3f} of the image.\n",
     "| Map | mIoU |\n|---|---:|"] + [f"| {k} | {B.miou(k):.3f} |" for k in ("V0", "D1", "R2")]
L += ["", "```"] + [B.line(k, "V0") for k in ("D1", "R2")] + [B.line("R2", "D1"), "```", "",
      f"**Test R:** R2 − V0 = {pt:+.3f} [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}], one-sided p {p:.4f} "
      f"(< 0.025: {'yes' if p < 0.025 else 'no'}) → **{'PASS' if p < 0.025 else 'FAIL'}**."]
txt = "\n".join(L) + "\n"; print(txt)
(Path("/home/shafa/sg_comp/tmp/r64") if smoke else Path("runs/64_reseed_confirm")).joinpath(f"result_conf4{'_smoke' if smoke else ''}.md").write_text(txt)
