"""runs/68_joint_confirm/PREREG.md, Test J: joint-prompt seed (JT) vs paper 2's method (R2g) on conf4, scored once.
usage: score_conf4.py [--smoke]   (smoke: first 12 dev items with run 67's dev joint passes; written to tmp)"""
import sys; sys.path.insert(0, "scripts"); sys.path.insert(0, "runs/65_both_explore")
from pathlib import Path
import numpy as np, torch
from PIL import Image
from lab59_lib import load_set, Item, Board, graph, mmt, up64, SMALL
from lib65 import reseed, full, counts, ROOT
from lab13 import gf
smoke = "--smoke" in sys.argv
S0 = "dev" if smoke else "conf4"; X = load_set(S0, limit=12 if smoke else 0); B = Board(X)
CAP = Path("/home/shafa/sg_comp/tmp/r67/cap/joint") if smoke else Path("/home/shafa/sg_comp/tmp/r68/cap/joint")


class O:
    pass


with torch.no_grad():
    for x in X:
        it = Item(x, S0); s = mmt(it.seed().reshape(-1).float()); G = graph(it, tau=0.6)
        o = O(); o.t, o.valid, o.other = it.t, it.valid, it.other
        img = np.asarray(Image.open(ROOT / x["path"]).convert("RGB")); assert img.shape[:2] == o.t.shape
        d = torch.load(CAP / f"{x['img'].replace(':', '_')}.pt"); pos = d["pos"][x["id"]]
        sj = mmt(sum(up64(d["ca"][m].cuda().float()[:, pos].mean(-1) * it.d["ga"][m].float().cuda().clamp(0, 1)) for m in it.order))
        for k, seed in (("R2g", s), ("JT", sj)):
            c = tuple(counts(o, gf(full(reseed(G, seed), o.t.shape), img, 0.02, 1e-3))); B.add(k, x["id"], c)
            if smoke and X.index(x) < 3: print("chk", x["id"], k, list(c))
        del it, G; torch.cuda.empty_cache()


def draws(a, b, keep=None):
    Ta, Ua = B.mats(a); Tb, Ub = B.mats(b)
    m = lambda T, U, w: np.where((w @ U) > 0, (w @ T) / np.maximum(w @ U, 1e-9), np.nan)
    return np.nanmean(m(Ta, Ua, B.Wb), 1) - np.nanmean(m(Tb, Ub, B.Wb), 1)


d = draws("JT", "R2g"); p = float(np.mean(d <= 0)); pt = B.miou("JT") - B.miou("R2g")
ns = B.delta("JT", "R2g", lambda x: x["area"] >= SMALL)[0]; sm = B.delta("JT", "R2g", lambda x: x["area"] < SMALL)[0]
ok = p < 0.05 and ns >= -0.005
L = [f"# Run 68, real part: Test J on {S0} (`PREREG.md`)\n" + ("\n**SMOKE on 12 dev items; numbers not used.**\n" if smoke else ""),
     f"{len(X)} items, {len(B.photos)} photos.\n", "| Map | mIoU |\n|---|---:|"] + [f"| {k} | {B.miou(k):.3f} |" for k in ("R2g", "JT")]
L += ["", "```", B.line("JT", "R2g"), "```", "",
      f"**Test J:** JT − R2g = {pt:+.3f} [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}], one-sided p {p:.4f} (< 0.05: "
      f"{'yes' if p < 0.05 else 'no'}); not-small Δ {ns:+.3f} (≥ −0.005: {'yes' if ns >= -0.005 else 'no'}); small Δ {sm:+.3f} → **{'PASS' if ok else 'FAIL'}**."]
txt = "\n".join(L) + "\n"; print(txt)
(Path("/home/shafa/sg_comp/tmp/r68") if smoke else Path("runs/68_joint_confirm")).joinpath(f"result_conf4{'_smoke' if smoke else ''}.md").write_text(txt)
