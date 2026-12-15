import numpy as np, glob, random, json
random.seed(0)
for bb, t in (("sd15", 100), ("sd21", 50), ("sd15", 200), ("sd21", 200)):
    fs = sorted(glob.glob(f"/home/shafa/sg_comp/jc_sd92/{bb}/t{t}/prof/*.npz")); fs = random.sample(fs, 150)
    z0 = np.load(fs[0]); mods = [str(m) for m in z0["modules"]]
    print(f"== {bb} t{t}")
    for mi in (0, 4, 6, 9):
        P, N, own = [], [], []
        for f in fs:
            z = np.load(f)
            for k in z.files:
                if k.endswith(f".{mi:02d}"):
                    a = z[k].astype(np.float32)
                    (P if k[0] == "p" else N).append(a[:max(1, len(a)//2)])
        P = np.concatenate(P); N = np.concatenate(N); X = np.concatenate([P, N])
        idx = np.random.default_rng(0).choice(len(X), 2000, replace=False); Y = X[idx]
        C = Y @ Y.T; off = C[~np.eye(len(Y), dtype=bool)]
        mu = X.mean(0); D = X.shape[1]
        H = 8 if bb == "sd15" else D // 64
        sh = (Y.reshape(len(Y), H, -1) ** 2).sum(-1)       # per-head energy share
        Yc = Y - mu; Yc /= np.linalg.norm(Yc, axis=1, keepdims=True); Cc = (Yc @ Yc.T)[~np.eye(len(Y), dtype=bool)]
        ev = np.linalg.svd(Y - Y.mean(0), compute_uv=False) ** 2; er = ev.sum() ** 2 / (ev ** 2).sum()
        print(f"  m{mi} {mods[mi][:22]:22s} D{D} H{H}: mean cos {off.mean():.3f} (sd {off.std():.3f}); |mean| {np.linalg.norm(mu):.3f}; "
              f"centered cos sd {Cc.std():.3f}; eff.rank {er:.1f}; head share max/mean {sh.max(1).mean():.3f}/{1/H:.3f}")
