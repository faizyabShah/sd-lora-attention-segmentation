# Run 52: frozen candidates (committed before the conf set is scored)

Frozen 2026-11-27 after labs 01–09 on the dev set (scripts in this folder). The conf set's dumps exist but no conf map
has been computed or scored. Script: `scripts/lab52_conf.py conf` (runs once).

## What the dev lab found (in-sample, adaptive: not evidence)

1. **The problem is extent, not finding.** On small dev objects, our map's peak lands on the object (80%), but only
   9% of the map's mass is on it; precision is 0.44 at recall 0.80. On larger objects, recall is the limit.
2. **Sharper self-attention, walked longer.** Lowering the 64 × 64 self-attention temperature keeps the walk inside the
   object; more steps fill large objects. Temperature and step count trade along a smooth ridge.
3. **A random walk with restart** on the sharpened attention (r = Σ_{n≥1} αⁿ Hⁿ s) keeps mass at the seed for small
   objects and fills large ones; at temperature 1 (plain attention) it hurts.
4. **The start token is an attention sink.** Dividing the target attention by (1 − start-token attention)^β lifts
   large objects; β = 1 cancels the small-object gain, and β = 0.5 keeps both.
5. **The gate is essential.** Without it the same pieces give −0.012.

## Candidates (settings at the centre of the dev ridge, not its maximum)

| Name | Seed | Propagation | dev Δ vs `T|UL|V0` (in-sample) |
|---|---|---|---|
| **C1** | our gated seed with start-token normalisation, β = 0.5 | RWR, temperature 0.55, α = 0.9, 60 steps | +0.053 [+0.020, +0.070]; small +0.084; not small +0.027 |
| **C2** | our gated seed (unchanged) | RWR, temperature 0.6, α = 0.95, 60 steps | +0.035 [+0.012, +0.046]; small +0.057; not small +0.017 |

Both use the T prompt, SD 1.5, one pass, and the 0.55 read-out. Label-free.

## Decision rule (PREREG section 4)

Each candidate vs `T|UL|V0` on the conf set, class-macro mIoU at 0.55, 2,000-sample paired photo bootstrap.
Confirmed if Δ ≥ +0.02, Holm over the 2 candidates (one-sided bootstrap p, α = 0.025), and not-small Δ ≥ −0.01.
Descriptive: vs `F|UL|V0`; avg(V0, ERS); C1's seed with V0; C1 without the gate.
