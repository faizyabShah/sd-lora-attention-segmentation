# Run 55 result: no label-free calibration found; nothing frozen, conf2 untouched

Pre-registration `PREREG.md` (1e8e0ac88). Development: run 54's dev and conf sets (160 photos, 422 items). The conf2
dumps exist (80 photos, 221 items) and have not been read. No candidate reached the freeze, so conf2 stays fresh for a
later run. All numbers are in-sample or OOF development numbers; class-macro mIoU at 0.55 vs `uL|V0`.

## 1. Headroom and what it tracks (lab 14)

| Map | at 0.55 | per-item oracle threshold | best fixed threshold (in-sample) |
|---|---:|---:|---|
| V0 | 0.532 | 0.644 (+0.112) | 0.55 (0.532) |
| D1 (run 54) | 0.554 | 0.670 (+0.138) | 0.525 (0.556) |

- The oracle threshold falls with true object size (ρ −0.35 for V0, −0.40 for D1).
- The label-free statistics do track true size (ρ +0.3 to +0.5): map area, seed area, gate area, map mean or std, raw max.
- **But none of them predicts the oracle threshold (|ρ| ≤ 0.17).** A non-linear fit on all features (kNN, OOF) reaches
  only ρ 0.07–0.10. Knowing the size from the map does not tell where the map's own error lies.

## 2. Rules tried (Δ vs `uL|V0`)

| Rule | V0 | D1 |
|---|---|---|
| fixed 0.55 | 0 | +0.022 |
| most stable area (MSER-like) | −0.011 | −0.007 |
| contour of largest map gradient | −0.007 | +0.011 |
| contour of largest image gradient | −0.035 | −0.027 |
| fitted t = a + b·feature, best single feature (OOF) | +0.005 | +0.025 |
| fitted on overshoot ratios (map area / gate or seed area, OOF) | −0.000 | +0.026 |
| kNN threshold on all features (OOF; shrunk halfway to 0.55) | −0.005 (0.000) | +0.024 (+0.027) |

For D1, the best fitted rules add only +0.003 to +0.005 over D1 at 0.55, about what lowering the fixed threshold to
0.525 gives in-sample.

## 3. An independent SD cue (lab 16)

DiffEdit-style noise difference |ε(z_t, "A photograph of a {word}") − ε(z_t, "")|, channel mean, t ∈ {100, 300, 500} ×
4 noise seeds: it fails as a map (0.03–0.09 mIoU alone), as a multiplier (−0.15 to −0.47), and as a threshold referee
(−0.05 to −0.09).

## 4. Reading

The per-item threshold headroom is real (+0.11 to +0.14), but it is local: which region is the object. None of the
global statistics, edge cues or the noise difference captures it. Calibration by a per-item threshold is closed for
these signals. What remains is D1, a consistent +0.013 to +0.022 gain whose size has not met the +0.02 bar on fresh photos.
