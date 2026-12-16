import sys, json, time, os; sys.path[:0] = ['scripts', '.']
import numpy as np, torch
from PIL import Image
import jc_sd35 as S, jc_ov42 as O
print(torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory / 2**30, "GiB")
pipe, rec = S.load()
# 1) gate effect on a profiled word (smoke fits: dog)
c = S.choice(2)["arm"]; arms = [dict(c, src="none")] + [dict(c, src=g, feat=f, fit="p5q1F") for g in ("all", "ml") for f in ("raw", "head")]
fits = S.load_fits(arms); J = {x["img"]: x for x in json.load(open('/home/shafa/sg_comp/jc_neg90/jobs.json'))}
img = np.asarray(Image.open(O.COCO / J[491]["path"]).convert("RGB"))
r = S.compute(pipe, rec, img, "dog", "dog", arms, fits); n0 = r[S.name(arms[0])]
for x in arms[1:]:
    print(S.name(x), "seed diff", round(float((r[S.name(x)][0] - n0[0]).abs().max()), 4))
assert max(float((r[S.name(x)][0] - n0[0]).abs().max()) for x in arms[1:]) > 1e-3, "gate had no effect"
print("GATE CHECK OK")
# 2) stage 1 arms at 1024 (memory, time)
A = [x for x, _ in S.arms_for(1) if x["res"] == 1024]
torch.cuda.reset_peak_memory_stats(); t0 = time.perf_counter()
r = S.compute(pipe, rec, img, "dog", "dog", A, None)
print(f"stage 1 r1024: {len(A)} arms {time.perf_counter() - t0:.1f}s peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
# 3) profile batch of 6 prompts at 1024
torch.cuda.reset_peak_memory_stats(); z0 = S.latent(pipe, img, 1024); N = 64 * 64
ws = ["dog", "cat", "car", "grass", "person", "tree"]
rec.mode = "prof"; rec.prof = dict(blocks=set(S.GCAND), typ="jx", idx=[S.embed(pipe, w)[2]["both"] for w in ws], kpos=205, kneg=41, out={})
t0 = time.perf_counter(); S.forward(pipe, z0, 0.25, ws)
print(f"prof batch 6 at 1024: {time.perf_counter() - t0:.1f}s peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB, {len(rec.prof['out'])} token sets")
print("V100 CHECK DONE")
