# Run 63 seed lab (exploratory, in-sample): stopped after the real part

Real development photos (run 59's 240 photos), Δ vs paper 2's method (our seed + V0, 0.509):
- **Ours + D1:** +0.022.
- **Ours + re-seeding (2 rounds):** **+0.039 [+0.029, +0.048]** (small +0.034, not small +0.040), the best real result so far.
- **Seeds renormalised against the start token or over the prompt words:** larger objects gain (not small +0.02 to +0.05), but small objects lose 0.04 to 0.09. Overall they are no better than our seed with any propagation (best: share among non-start tokens + re-seeding, +0.009).
- **Per-module min-max seed:** below our seed with every propagation.
- **Square-root and rank seeds:** clearly worse.

The generated part was cancelled by the owner, because a seed that loses on real photos would not be used. The capture (`jc_eval43/d162`, 140 H1 images) is kept.
