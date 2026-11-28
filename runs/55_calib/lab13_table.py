"""Lab 13 (development = run 54 dev + conf): per item, counts at a threshold grid for V0 and D1, and label-free
features (map / seed / gate statistics, area curve, map and image gradient along each iso-contour). -> table npz."""
import sys, math, json; sys.path.insert(0, "scripts")
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
from lab54_lib import *
TH = np.round(np.arange(0.20, 0.901, 0.025), 3); U = [f"up_blocks.3.attentions.{i}.transformer_blocks.0.attn1" for i in range(3)]
def graph(it, tau):
    out = 0
    for m in U:
        q, k = (t.float() for t in it.d["pair"][m]); out = out + torch.softmax(torch.bmm(q, k.transpose(1, 2)) / (tau * math.sqrt(q.shape[-1])), -1)
    return out / 3
def curve(it, m):
    m = mmt(m.reshape(64, 64)); u = mmt(F.interpolate(m[None, None], size=it.t.shape, mode="bilinear", align_corners=False)[0, 0])
    T = torch.tensor(it.t, device=DEV); V = torch.tensor(it.valid, device=DEV); out = []
    for t in TH:
        p = u >= float(t); out.append([int((p & T & V).sum()), int((p & ~T & V).sum()), int((~p & T & V).sum())])
    return np.array(out)
def grad(m):
    m = m.reshape(1, 1, 64, 64); gx = m[..., :, 1:] - m[..., :, :-1]; gy = m[..., 1:, :] - m[..., :-1, :]
    return (F.pad(gx.abs(), (0, 1)) + F.pad(gy.abs(), (0, 0, 0, 1)))[0, 0]
def contour_stats(m, G, Gi):
    m = mmt(m.reshape(64, 64)); out = []
    for t in TH:
        b = (m >= float(t)).float(); e = (grad(b) > 0)
        out.append([float(b.mean()), float(G[e].mean()) if e.any() else 0.0, float(Gi[e].mean()) if e.any() else 0.0, int(e.sum())])
    return np.array(out)
rows = {}
with torch.no_grad():
    for s in ("dev", "conf"):
        for x in load_set(s):
            it = Item(x, s); sd = it.seed(); raw = it.seed(raw=True)
            g = it.d["ga"]; g64 = None if g is None else sum(up64(g[k].float()) for k in it.order) / len(it.order)
            v0 = it.V0(sd); d1 = it.rwr(sd, H=graph(it, 0.6), a=0.9)
            img = np.asarray(Image.open(ROOT / x["path"]).convert("L").resize((64, 64), Image.BILINEAR), np.float32) / 255
            Gi = grad(torch.tensor(img, device=DEV))
            r = {"set": s, "id": x["id"], "img": x["img"], "cls": x["cls"], "col": x["col"], "area": x["area"], "miss": it.d["miss"]}
            for nm, m in (("V0", v0), ("D1", d1)):
                mm = mmt(m); r[f"{nm}:c"] = curve(it, m); r[f"{nm}:k"] = contour_stats(m, grad(mm), Gi)
                q = torch.quantile(mm, torch.tensor([0.5, 0.9, 0.99], device=DEV))
                r[f"{nm}:f"] = np.array([float(mm.mean()), float(mm.std()), *[float(v) for v in q], float(m.max()), float(m.mean())])
            r["seed:f"] = np.array([float(sd.mean()), float((sd >= 0.5).float().mean()), float(raw.max()), float(raw.mean())])
            r["gate:f"] = np.array([np.nan] * 4) if g64 is None else np.array([float(g64.mean()), *[float((g64 >= t).float().mean()) for t in (0.3, 0.5, 0.7)]])
            rows[x["id"]] = r; del it
ids = sorted(rows); out = {k: np.array([rows[i][k] for i in ids]) for k in rows[ids[0]]}
np.savez("/home/shafa/sg_comp/jc_lab54/calib_table.npz", TH=TH, **out); print(len(ids), "items")
