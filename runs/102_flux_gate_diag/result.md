# Run 102: why the gate fails on Flux (diagnostic, dev94[::2]; `PLAN.md`)

730 items scored by both backbones. Score = the dev metric (class-macro mIoU at 0.55, guided filter, mean of columns).

## 1. Final masks: gate, and what a perfect gate could do

Oracle seeds use the truth (label-using): `or_obj` keeps the seed only on the object (perfect gate); `or_oth` removes the seed on other annotated objects; `or_bg` removes it on background. All go through the same walk. FP/FN pixel counts are shown as multiples of the ungated true-positive pixels.

| Backbone | none | gate | or_obj | or_oth | or_bg | FP on other objects (none / gate) | FP on background (none / gate) | FN (none / gate) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SD 1.5 | 53.3 | 62.1 | 78.7 | 62.8 | 56.9 | 0.56 / 0.43 | 0.28 / 0.17 | 0.73 / 0.39 |
| Flux | 53.4 | 55.0 | 78.0 | 64.3 | 59.0 | 0.35 / 0.30 | 0.18 / 0.15 | 0.38 / 0.39 |

## 2. Where the seed's mass is (mean share over items)

| Backbone | seed | object | other objects | background |
|---|---|---:|---:|---:|
| SD 1.5 | ungated | 0.281 | 0.348 | 0.348 |
| SD 1.5 | gated | 0.371 | 0.307 | 0.295 |
| Flux | ungated | 0.331 | 0.326 | 0.317 |
| Flux | gated | 0.354 | 0.314 | 0.306 |

## 3. Is the gate map right? AUC (0.5 = chance)

High-seed = ungated seed ≥ 0.4: there the gate must keep the object and remove the rest (its actual job).

| Backbone / gate | object vs other objects | object vs background | high-seed: object vs not |
|---|---:|---:|---:|
| SD 1.5, the gate used | 0.894 | 0.926 | 0.829 |
| Flux, the gate used | 0.635 | 0.622 | 0.586 |
| Flux d13|head|F | 0.566 | 0.536 | 0.516 |
| Flux d13|head|N | 0.528 | 0.458 | 0.465 |
| Flux d13|raw|F | 0.566 | 0.537 | 0.516 |
| Flux d13|raw|N | 0.529 | 0.459 | 0.466 |
| Flux d18|head|F | 0.661 | 0.747 | 0.663 |
| Flux d18|head|N | 0.623 | 0.688 | 0.614 |
| Flux d18|raw|F | 0.661 | 0.747 | 0.664 |
| Flux d18|raw|N | 0.623 | 0.688 | 0.613 |
| Flux d3|head|F | 0.547 | 0.514 | 0.521 |
| Flux d3|head|N | 0.529 | 0.492 | 0.501 |
| Flux d3|raw|F | 0.546 | 0.515 | 0.521 |
| Flux d3|raw|N | 0.529 | 0.494 | 0.502 |
| Flux d8|head|F | 0.542 | 0.501 | 0.509 |
| Flux d8|head|N | 0.503 | 0.446 | 0.464 |
| Flux d8|raw|F | 0.540 | 0.497 | 0.505 |
| Flux d8|raw|N | 0.503 | 0.444 | 0.464 |
| Flux s28|head|F | 0.527 | 0.481 | 0.479 |
| Flux s28|head|N | 0.545 | 0.514 | 0.480 |
| Flux s28|raw|F | 0.527 | 0.485 | 0.482 |
| Flux s28|raw|N | 0.545 | 0.514 | 0.480 |
| Flux s9|head|F | 0.736 | 0.813 | 0.743 |
| Flux s9|head|N | 0.689 | 0.761 | 0.705 |
| Flux s9|raw|F | 0.737 | 0.811 | 0.745 |
| Flux s9|raw|N | 0.689 | 0.762 | 0.706 |
| SD 1.5 down_blocks.2.attentions.0.transformer_blocks.0.attn2 | 0.690 | 0.705 | 0.613 |
| SD 1.5 down_blocks.2.attentions.1.transformer_blocks.0.attn2 | 0.755 | 0.830 | 0.703 |
| SD 1.5 mid_block.attentions.0.transformer_blocks.0.attn2 | 0.844 | 0.890 | 0.789 |
| SD 1.5 up_blocks.1.attentions.0.transformer_blocks.0.attn2 | 0.852 | 0.909 | 0.774 |
| SD 1.5 up_blocks.1.attentions.1.transformer_blocks.0.attn2 | 0.859 | 0.900 | 0.760 |
| SD 1.5 up_blocks.1.attentions.2.transformer_blocks.0.attn2 | 0.802 | 0.803 | 0.720 |

## 4. Could any layer separate them? Leave-one-out class prototypes (label-using upper bound)

hi: AUC among high-seed tokens of cos(token, object prototype); hi-fa: the same with cos(token, false-activation prototype) subtracted (object profile vs false-activation negatives, as the gate); all: AUC over all tokens of cos(token, object prototype).

| Backbone | layer | feature | hi | hi-fa | all |
|---|---|---|---:|---:|---:|
| SD 1.5 | down_blocks.2.attentions.0.transformer_blocks.0.attn2 | q | 0.666 | 0.802 | 0.788 |
| SD 1.5 | down_blocks.2.attentions.1.transformer_blocks.0.attn2 | q | 0.709 | 0.832 | 0.792 |
| SD 1.5 | mid_block.attentions.0.transformer_blocks.0.attn2 | q | 0.793 | 0.861 | 0.893 |
| SD 1.5 | up_blocks.1.attentions.0.transformer_blocks.0.attn2 | q | 0.779 | 0.864 | 0.871 |
| SD 1.5 | up_blocks.1.attentions.1.transformer_blocks.0.attn2 | q | 0.756 | 0.848 | 0.829 |
| SD 1.5 | up_blocks.1.attentions.2.transformer_blocks.0.attn2 | q | 0.709 | 0.839 | 0.810 |
| Flux | d0 | q | 0.527 | 0.576 | 0.540 |
| Flux | d0 | k | 0.517 | 0.575 | 0.529 |
| Flux | d0 | o | 0.537 | 0.563 | 0.578 |
| Flux | d1 | q | 0.533 | 0.599 | 0.546 |
| Flux | d1 | k | 0.535 | 0.599 | 0.545 |
| Flux | d1 | o | 0.597 | 0.615 | 0.623 |
| Flux | d2 | q | 0.564 | 0.622 | 0.590 |
| Flux | d2 | k | 0.560 | 0.621 | 0.581 |
| Flux | d2 | o | 0.608 | 0.618 | 0.630 |
| Flux | d3 | q | 0.576 | 0.640 | 0.593 |
| Flux | d3 | k | 0.560 | 0.645 | 0.574 |
| Flux | d3 | o | 0.630 | 0.637 | 0.647 |
| Flux | d4 | q | 0.555 | 0.661 | 0.568 |
| Flux | d4 | k | 0.542 | 0.658 | 0.551 |
| Flux | d4 | o | 0.663 | 0.676 | 0.686 |
| Flux | d5 | q | 0.634 | 0.693 | 0.658 |
| Flux | d5 | k | 0.612 | 0.698 | 0.644 |
| Flux | d5 | o | 0.634 | 0.721 | 0.677 |
| Flux | d6 | q | 0.646 | 0.723 | 0.687 |
| Flux | d6 | k | 0.635 | 0.725 | 0.669 |
| Flux | d6 | o | 0.671 | 0.731 | 0.722 |
| Flux | d7 | q | 0.642 | 0.713 | 0.677 |
| Flux | d7 | k | 0.608 | 0.717 | 0.638 |
| Flux | d7 | o | 0.648 | 0.724 | 0.719 |
| Flux | d8 | q | 0.638 | 0.722 | 0.686 |
| Flux | d8 | k | 0.635 | 0.726 | 0.684 |
| Flux | d8 | o | 0.699 | 0.740 | 0.763 |
| Flux | d9 | q | 0.663 | 0.719 | 0.728 |
| Flux | d9 | k | 0.612 | 0.716 | 0.664 |
| Flux | d9 | o | 0.689 | 0.741 | 0.744 |
| Flux | d10 | q | 0.699 | 0.744 | 0.770 |
| Flux | d10 | k | 0.647 | 0.747 | 0.700 |
| Flux | d10 | o | 0.745 | 0.763 | 0.819 |
| Flux | d11 | q | 0.700 | 0.758 | 0.784 |
| Flux | d11 | k | 0.663 | 0.762 | 0.736 |
| Flux | d11 | o | 0.778 | 0.786 | 0.852 |
| Flux | d12 | q | 0.724 | 0.780 | 0.811 |
| Flux | d12 | k | 0.676 | 0.778 | 0.762 |
| Flux | d12 | o | 0.765 | 0.810 | 0.850 |
| Flux | d13 | q | 0.709 | 0.774 | 0.808 |
| Flux | d13 | k | 0.639 | 0.766 | 0.737 |
| Flux | d13 | o | 0.791 | 0.813 | 0.865 |
| Flux | d14 | q | 0.649 | 0.777 | 0.733 |
| Flux | d14 | k | 0.612 | 0.774 | 0.706 |
| Flux | d14 | o | 0.811 | 0.817 | 0.869 |
| Flux | d15 | q | 0.685 | 0.778 | 0.734 |
| Flux | d15 | k | 0.601 | 0.787 | 0.665 |
| Flux | d15 | o | 0.793 | 0.816 | 0.855 |
| Flux | d16 | q | 0.714 | 0.774 | 0.769 |
| Flux | d16 | k | 0.669 | 0.788 | 0.752 |
| Flux | d16 | o | 0.792 | 0.828 | 0.860 |
| Flux | d17 | q | 0.741 | 0.776 | 0.816 |
| Flux | d17 | k | 0.642 | 0.795 | 0.762 |
| Flux | d17 | o | 0.816 | 0.820 | 0.874 |
| Flux | d18 | q | 0.772 | 0.797 | 0.861 |
| Flux | d18 | k | 0.623 | 0.795 | 0.785 |
| Flux | d18 | o | 0.794 | 0.827 | 0.872 |
| Flux | s0 | q | 0.787 | 0.796 | 0.832 |
| Flux | s0 | k | 0.707 | 0.796 | 0.801 |
| Flux | s0 | o | 0.801 | 0.828 | 0.858 |
| Flux | s1 | q | 0.785 | 0.805 | 0.825 |
| Flux | s1 | k | 0.651 | 0.797 | 0.748 |
| Flux | s1 | o | 0.759 | 0.805 | 0.859 |
| Flux | s2 | q | 0.775 | 0.791 | 0.808 |
| Flux | s2 | k | 0.639 | 0.794 | 0.750 |
| Flux | s2 | o | 0.760 | 0.801 | 0.850 |
| Flux | s3 | q | 0.782 | 0.797 | 0.838 |
| Flux | s3 | k | 0.613 | 0.799 | 0.774 |
| Flux | s3 | o | 0.745 | 0.803 | 0.863 |
| Flux | s4 | q | 0.778 | 0.796 | 0.821 |
| Flux | s4 | k | 0.566 | 0.786 | 0.711 |
| Flux | s4 | o | 0.685 | 0.785 | 0.820 |
| Flux | s5 | q | 0.776 | 0.780 | 0.810 |
| Flux | s5 | k | 0.588 | 0.777 | 0.724 |
| Flux | s5 | o | 0.705 | 0.764 | 0.842 |
| Flux | s6 | q | 0.786 | 0.783 | 0.819 |
| Flux | s6 | k | 0.600 | 0.786 | 0.744 |
| Flux | s6 | o | 0.739 | 0.782 | 0.882 |
| Flux | s7 | q | 0.760 | 0.768 | 0.779 |
| Flux | s7 | k | 0.709 | 0.777 | 0.759 |
| Flux | s7 | o | 0.726 | 0.777 | 0.829 |
| Flux | s8 | q | 0.784 | 0.782 | 0.788 |
| Flux | s8 | k | 0.712 | 0.784 | 0.756 |
| Flux | s8 | o | 0.700 | 0.771 | 0.818 |
| Flux | s9 | q | 0.782 | 0.781 | 0.818 |
| Flux | s9 | k | 0.665 | 0.787 | 0.785 |
| Flux | s9 | o | 0.734 | 0.756 | 0.859 |
| Flux | s10 | q | 0.784 | 0.779 | 0.825 |
| Flux | s10 | k | 0.677 | 0.789 | 0.821 |
| Flux | s10 | o | 0.693 | 0.759 | 0.848 |
| Flux | s11 | q | 0.750 | 0.768 | 0.773 |
| Flux | s11 | k | 0.746 | 0.780 | 0.792 |
| Flux | s11 | o | 0.764 | 0.792 | 0.830 |
| Flux | s12 | q | 0.780 | 0.770 | 0.814 |
| Flux | s12 | k | 0.703 | 0.788 | 0.821 |
| Flux | s12 | o | 0.677 | 0.765 | 0.811 |
| Flux | s13 | q | 0.744 | 0.766 | 0.811 |
| Flux | s13 | k | 0.735 | 0.781 | 0.828 |
| Flux | s13 | o | 0.719 | 0.747 | 0.832 |
| Flux | s14 | q | 0.713 | 0.769 | 0.779 |
| Flux | s14 | k | 0.722 | 0.780 | 0.805 |
| Flux | s14 | o | 0.679 | 0.771 | 0.766 |
| Flux | s15 | q | 0.697 | 0.758 | 0.744 |
| Flux | s15 | k | 0.724 | 0.775 | 0.791 |
| Flux | s15 | o | 0.664 | 0.756 | 0.731 |
| Flux | s16 | q | 0.704 | 0.761 | 0.756 |
| Flux | s16 | k | 0.705 | 0.769 | 0.771 |
| Flux | s16 | o | 0.669 | 0.755 | 0.721 |
| Flux | s17 | q | 0.692 | 0.752 | 0.719 |
| Flux | s17 | k | 0.696 | 0.769 | 0.762 |
| Flux | s17 | o | 0.613 | 0.757 | 0.657 |
| Flux | s18 | q | 0.683 | 0.734 | 0.709 |
| Flux | s18 | k | 0.694 | 0.752 | 0.743 |
| Flux | s18 | o | 0.610 | 0.697 | 0.669 |
| Flux | s19 | q | 0.663 | 0.706 | 0.695 |
| Flux | s19 | k | 0.661 | 0.726 | 0.697 |
| Flux | s19 | o | 0.557 | 0.703 | 0.569 |
| Flux | s20 | q | 0.694 | 0.709 | 0.730 |
| Flux | s20 | k | 0.715 | 0.750 | 0.767 |
| Flux | s20 | o | 0.565 | 0.710 | 0.608 |
| Flux | s21 | q | 0.675 | 0.706 | 0.702 |
| Flux | s21 | k | 0.670 | 0.712 | 0.724 |
| Flux | s21 | o | 0.620 | 0.713 | 0.647 |
| Flux | s22 | q | 0.677 | 0.720 | 0.707 |
| Flux | s22 | k | 0.676 | 0.720 | 0.736 |
| Flux | s22 | o | 0.548 | 0.731 | 0.595 |
| Flux | s23 | q | 0.698 | 0.723 | 0.727 |
| Flux | s23 | k | 0.689 | 0.722 | 0.764 |
| Flux | s23 | o | 0.576 | 0.731 | 0.653 |
| Flux | s24 | q | 0.704 | 0.743 | 0.718 |
| Flux | s24 | k | 0.688 | 0.719 | 0.750 |
| Flux | s24 | o | 0.574 | 0.718 | 0.616 |
| Flux | s25 | q | 0.697 | 0.761 | 0.701 |
| Flux | s25 | k | 0.685 | 0.726 | 0.754 |
| Flux | s25 | o | 0.585 | 0.742 | 0.626 |
| Flux | s26 | q | 0.681 | 0.767 | 0.672 |
| Flux | s26 | k | 0.668 | 0.718 | 0.707 |
| Flux | s26 | o | 0.626 | 0.723 | 0.631 |
| Flux | s27 | q | 0.649 | 0.765 | 0.640 |
| Flux | s27 | k | 0.650 | 0.750 | 0.686 |
| Flux | s27 | o | 0.628 | 0.662 | 0.645 |
| Flux | s28 | q | 0.636 | 0.752 | 0.635 |
| Flux | s28 | k | 0.651 | 0.755 | 0.677 |
| Flux | s28 | o | 0.550 | 0.711 | 0.582 |
| Flux | s29 | q | 0.634 | 0.750 | 0.641 |
| Flux | s29 | k | 0.657 | 0.741 | 0.715 |
| Flux | s29 | o | 0.573 | 0.695 | 0.628 |
| Flux | s30 | q | 0.615 | 0.753 | 0.619 |
| Flux | s30 | k | 0.642 | 0.753 | 0.691 |
| Flux | s30 | o | 0.611 | 0.686 | 0.631 |
| Flux | s31 | q | 0.657 | 0.753 | 0.674 |
| Flux | s31 | k | 0.666 | 0.729 | 0.709 |
| Flux | s31 | o | 0.629 | 0.706 | 0.653 |
| Flux | s32 | q | 0.651 | 0.755 | 0.695 |
| Flux | s32 | k | 0.674 | 0.748 | 0.722 |
| Flux | s32 | o | 0.639 | 0.686 | 0.658 |
| Flux | s33 | q | 0.627 | 0.761 | 0.655 |
| Flux | s33 | k | 0.645 | 0.746 | 0.692 |
| Flux | s33 | o | 0.606 | 0.691 | 0.633 |
| Flux | s34 | q | 0.621 | 0.744 | 0.654 |
| Flux | s34 | k | 0.647 | 0.739 | 0.682 |
| Flux | s34 | o | 0.538 | 0.679 | 0.548 |
| Flux | s35 | q | 0.585 | 0.738 | 0.610 |
| Flux | s35 | k | 0.584 | 0.733 | 0.622 |
| Flux | s35 | o | 0.608 | 0.661 | 0.623 |
| Flux | s36 | q | 0.558 | 0.725 | 0.572 |
| Flux | s36 | k | 0.574 | 0.735 | 0.591 |
| Flux | s36 | o | 0.504 | 0.637 | 0.507 |
| Flux | s37 | q | 0.587 | 0.702 | 0.605 |
| Flux | s37 | k | 0.593 | 0.694 | 0.613 |
| Flux | s37 | o | 0.546 | 0.624 | 0.571 |

Best Flux layers by hi-fa: s0/o 0.828; d16/o 0.828; d18/o 0.827; d17/o 0.820; d14/o 0.817; d15/o 0.816; d13/o 0.813; d12/o 0.810

## 5. Reading (written after the numbers; exploratory, label-using, dev94[::2] only)

1. **Not a headroom problem.** Ungated, both backbones score 53 and a perfect gate lifts both to 78 (+25). Flux's seed has as much
   mass on other objects and background as SD 1.5's (0.33 / 0.32 vs 0.35 / 0.35). A gate should help Flux as much as SD 1.5.
2. **The gate map is poor on Flux.** Among high-seed tokens it separates object from not-object at AUC 0.59, vs 0.83 on SD 1.5.
   So it cannot remove the false activations it is there for (FP on other objects 0.35 → 0.30 on Flux, 0.56 → 0.43 on SD 1.5).
3. **Partly the wrong layers.** Four of the six gate blocks are at chance (d3 0.52, d8 0.51, d13 0.52, s28 0.48; best variant).
   Even with label prototypes, d3 (0.64) and late single blocks s20–s37 (0.62–0.75) are weak. The best layers are d12–d18 and
   s0–s4 (0.80–0.83 hi-fa), as good as SD 1.5's gate modules (0.80–0.86). Attention outputs (o) beat queries (q) at most blocks.
4. **Mostly the way the profiles are built.** At the same block, the gate's profiles fall far short of what the features allow:
   d13 0.52 vs 0.77 (prototype, q), d18 0.66 vs 0.80, s9 0.75 vs 0.78. On SD 1.5 the gap is smaller (gate modules 0.61–0.79
   vs prototypes 0.80–0.86). Label-free profiles (top 5% of the own-word seed, top 1% of absent words, on COCO photos)
   capture much less on Flux. Candidates: Flux's raw seed picks impure positive tokens on profile photos; absent-word maps
   behave differently under T5; the mid-depth blocks need a different token set.
