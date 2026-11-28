"""Run 60 diag 02: per-image D1 vs V0 on VOC-Sim/COCO-Cap; lost-inside vs gained-outside pixels; panels of worst images."""
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
W = Path("/home/shafa/sg_comp/jc_eval43/d158"); OUT = Path("/home/shafa/sg_comp/tmp/r60"); OUT.mkdir(parents=True, exist_ok=True)
mm = lambda x: (x - x.min()) / max(x.max() - x.min(), 1e-12)
up = lambda x, hw: F.interpolate(torch.from_numpy(np.ascontiguousarray(x, np.float32))[None, None], size=hw, mode="bilinear", align_corners=False)[0, 0].numpy()
for ds in ("voc", "coco"):
    R = []
    for f in sorted(f for f in (W / ds).glob("*.npz") if ".tmp" not in f.name):
        z = np.load(f); n = [str(x) for x in z["names"]]; t = z["truth"].astype(bool)
        V = up(mm(z["maps"][n.index("uHL|V0")].astype(np.float32)), t.shape); D = up(mm(z["maps"][n.index("uHL|D1")].astype(np.float32)), t.shape)
        S = up(mm(z["maps"][n.index("uHL|seed")].astype(np.float32)), t.shape)
        pv, pd = V >= .55, D >= .55
        iou = lambda p: (p & t).sum() / max((p | t).sum(), 1)
        R.append(dict(f=f, cls=str(z["cls"]), ta=t.mean(), dv=iou(pd) - iou(pv), iv=iou(pv), lost_in=(pv & ~pd & t).sum() / max(t.sum(), 1),
                      gain_in=(pd & ~pv & t).sum() / max(t.sum(), 1), gain_out=(pd & ~pv & ~t).sum() / max(t.sum(), 1),
                      lost_out=(pv & ~pd & ~t).sum() / max(t.sum(), 1),
                      # where is D1 relatively higher than V0? correlation of (D-V) with distance to seed peak
                      seedin=S[t].mean(), seedout=S[~t].mean()))
    dv = np.array([r["dv"] for r in R])
    print(f"\n== {ds}: per-image ΔIoU mean {dv.mean():+.3f}, median {np.median(dv):+.3f}, share D1 worse by >0.05 {np.mean(dv<-.05):.2f}, better by >0.05 {np.mean(dv>.05):.2f}")
    for k in ("lost_in", "gain_in", "gain_out", "lost_out"):
        print(f"  {k:8s} (fraction of true area) mean {np.mean([r[k] for r in R]):.3f}")
    R.sort(key=lambda r: r["dv"])
    print("  worst 12:", "; ".join(f"{r['f'].stem} {r['cls']} Δ{r['dv']:+.2f} a{r['ta']:.2f} lostin {r['lost_in']:.2f} gainout {r['gain_out']:.2f}" for r in R[:12]))
    print("  best 6:", "; ".join(f"{r['f'].stem} {r['cls']} Δ{r['dv']:+.2f} a{r['ta']:.2f} gainin {r['gain_in']:.2f} lostout {r['lost_out']:.2f}" for r in R[-6:]))
    rows = []
    for r in R[:8] + R[-4:]:
        z = np.load(r["f"]); n = [str(x) for x in z["names"]]; t = z["truth"].astype(bool); img = z["image"]
        cell = [img, np.repeat((t * 255).astype(np.uint8)[..., None], 3, 2)]
        for nm in ("uHL|seed", "uHL|V0", "uHL|D1"):
            x = up(mm(z["maps"][n.index(nm)].astype(np.float32)), t.shape)
            h = np.stack([x * 255, x * 255 * (x < .55) , 255 * (1 - x) * (x < .55)], -1).astype(np.uint8)  # >=0.55 shown pure red
            cell.append(h)
        rows.append(np.concatenate([np.asarray(Image.fromarray(c).resize((192, 192))) for c in cell], 1))
    Image.fromarray(np.concatenate(rows, 0)).save(OUT / f"panel_{ds}.png")
