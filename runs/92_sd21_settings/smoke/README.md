# Run 92 smoke (job 270148, erdos V100)

Every step on a few items (`/home/shafa/sg_comp/tmp/r92/smoke.sh`, work dir `jc_sd92_smoke`): dev92 with 8 photos
(16 items), profiles from 24 photos (words dog / person / grass), all three stages, threshold, eval on 3 items of VOC
val, Context val and VOC-Sim, run 66 scorer, report. Numbers are meaningless (tiny profiles and sets).

Checks:
- ungated R2 maps reproduce earlier captures on VOC val: SD 2.1 vs run 76 max |diff| 2.4e-4; SD 1.5 vs run 66 ≤ 7e-4;
- gated maps differ (0.17–0.39) because the smoke profiles come from 24 photos; the full run checks its base-recipe
  profiles against runs 76 / 42 / 44 (`check vs` lines of the fit jobs);
- profile storage ≈ 7 MB per photo (≈ 95 GB for 2 backbones × 3 noise steps).

Fixed after the first attempts: `set -u` broke the cluster bashrc; `load_fit` passed fit statistics to the device copy.
