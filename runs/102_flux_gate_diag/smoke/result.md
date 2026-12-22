# Run 102: why the gate fails on Flux (diagnostic, dev94[::2]; `PLAN.md`)

10 items scored by both backbones. Score = the dev metric (class-macro mIoU at 0.55, guided filter, mean of columns).

## 1. Final masks: gate, and what a perfect gate could do

Oracle seeds use the truth (label-using): `or_obj` keeps the seed only on the object (perfect gate); `or_oth` removes the seed on other annotated objects; `or_bg` removes it on background. All go through the same walk. FP/FN pixel counts are shown as multiples of the ungated true-positive pixels.

| Backbone | none | gate | or_obj | or_oth | or_bg | FP on other objects (none / gate) | FP on background (none / gate) | FN (none / gate) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SD 1.5 | 73.2 | 86.5 | 86.5 | 73.6 | 81.4 | 0.34 / 0.01 | 0.27 / 0.07 | 0.97 / 0.48 |
| Flux | 80.9 | 88.4 | 90.4 | 86.9 | 85.0 | 0.18 / 0.03 | 0.10 / 0.10 | 0.10 / 0.03 |

## 2. Where the seed's mass is (mean share over items)

| Backbone | seed | object | other objects | background |
|---|---|---:|---:|---:|
| SD 1.5 | ungated | 0.252 | 0.078 | 0.583 |
| SD 1.5 | gated | 0.375 | 0.056 | 0.455 |
| Flux | ungated | 0.334 | 0.094 | 0.475 |
| Flux | gated | 0.353 | 0.090 | 0.459 |

## 3. Is the gate map right? AUC (0.5 = chance)

High-seed = ungated seed ≥ 0.4: there the gate must keep the object and remove the rest (its actual job).

| Backbone / gate | object vs other objects | object vs background | high-seed: object vs not |
|---|---:|---:|---:|
| SD 1.5, the gate used | 0.991 | 0.990 | 0.922 |
| Flux, the gate used | 0.693 | 0.637 | 0.624 |
| Flux d13|head|F | 0.587 | 0.543 | 0.554 |
| Flux d13|head|N | 0.564 | 0.474 | 0.484 |
| Flux d13|raw|F | 0.586 | 0.543 | 0.552 |
| Flux d13|raw|N | 0.570 | 0.477 | 0.487 |
| Flux d18|head|F | 0.759 | 0.856 | 0.794 |
| Flux d18|head|N | 0.722 | 0.797 | 0.736 |
| Flux d18|raw|F | 0.762 | 0.860 | 0.802 |
| Flux d18|raw|N | 0.723 | 0.799 | 0.736 |
| Flux d3|head|F | 0.438 | 0.355 | 0.380 |
| Flux d3|head|N | 0.435 | 0.366 | 0.392 |
| Flux d3|raw|F | 0.433 | 0.353 | 0.384 |
| Flux d3|raw|N | 0.438 | 0.364 | 0.393 |
| Flux d8|head|F | 0.610 | 0.437 | 0.475 |
| Flux d8|head|N | 0.576 | 0.384 | 0.421 |
| Flux d8|raw|F | 0.604 | 0.429 | 0.471 |
| Flux d8|raw|N | 0.569 | 0.381 | 0.419 |
| Flux s28|head|F | 0.525 | 0.518 | 0.495 |
| Flux s28|head|N | 0.583 | 0.596 | 0.500 |
| Flux s28|raw|F | 0.525 | 0.497 | 0.474 |
| Flux s28|raw|N | 0.583 | 0.600 | 0.503 |
| Flux s9|head|F | 0.704 | 0.901 | 0.827 |
| Flux s9|head|N | 0.719 | 0.829 | 0.792 |
| Flux s9|raw|F | 0.707 | 0.901 | 0.827 |
| Flux s9|raw|N | 0.720 | 0.829 | 0.792 |
| SD 1.5 down_blocks.2.attentions.0.transformer_blocks.0.attn2 | 0.861 | 0.745 | 0.692 |
| SD 1.5 down_blocks.2.attentions.1.transformer_blocks.0.attn2 | 0.969 | 0.931 | 0.852 |
| SD 1.5 mid_block.attentions.0.transformer_blocks.0.attn2 | 1.000 | 0.984 | 0.913 |
| SD 1.5 up_blocks.1.attentions.0.transformer_blocks.0.attn2 | 0.993 | 0.975 | 0.823 |
| SD 1.5 up_blocks.1.attentions.1.transformer_blocks.0.attn2 | 0.993 | 0.982 | 0.894 |
| SD 1.5 up_blocks.1.attentions.2.transformer_blocks.0.attn2 | 0.911 | 0.806 | 0.693 |

## 4. Could any layer separate them? Leave-one-out class prototypes (label-using upper bound)

hi: AUC among high-seed tokens of cos(token, object prototype); hi-fa: the same with cos(token, false-activation prototype) subtracted (object profile vs false-activation negatives, as the gate); all: AUC over all tokens of cos(token, object prototype).

| Backbone | layer | feature | hi | hi-fa | all |
|---|---|---|---:|---:|---:|
| SD 1.5 | down_blocks.2.attentions.0.transformer_blocks.0.attn2 | q | 0.749 | 0.886 | 0.785 |
| SD 1.5 | down_blocks.2.attentions.1.transformer_blocks.0.attn2 | q | 0.846 | 0.914 | 0.846 |
| SD 1.5 | mid_block.attentions.0.transformer_blocks.0.attn2 | q | 0.814 | 0.955 | 0.819 |
| SD 1.5 | up_blocks.1.attentions.0.transformer_blocks.0.attn2 | q | 0.806 | 0.943 | 0.810 |
| SD 1.5 | up_blocks.1.attentions.1.transformer_blocks.0.attn2 | q | 0.591 | 0.909 | 0.581 |
| SD 1.5 | up_blocks.1.attentions.2.transformer_blocks.0.attn2 | q | 0.619 | 0.859 | 0.683 |
| Flux | d0 | q | 0.481 | 0.456 | 0.526 |
| Flux | d0 | k | 0.524 | 0.443 | 0.579 |
| Flux | d0 | o | 0.603 | 0.483 | 0.587 |
| Flux | d1 | q | 0.400 | 0.511 | 0.414 |
| Flux | d1 | k | 0.388 | 0.517 | 0.408 |
| Flux | d1 | o | 0.511 | 0.541 | 0.511 |
| Flux | d2 | q | 0.483 | 0.505 | 0.489 |
| Flux | d2 | k | 0.467 | 0.493 | 0.466 |
| Flux | d2 | o | 0.569 | 0.566 | 0.535 |
| Flux | d3 | q | 0.525 | 0.592 | 0.526 |
| Flux | d3 | k | 0.513 | 0.579 | 0.503 |
| Flux | d3 | o | 0.580 | 0.541 | 0.556 |
| Flux | d4 | q | 0.519 | 0.643 | 0.507 |
| Flux | d4 | k | 0.484 | 0.638 | 0.483 |
| Flux | d4 | o | 0.561 | 0.638 | 0.578 |
| Flux | d5 | q | 0.578 | 0.711 | 0.553 |
| Flux | d5 | k | 0.577 | 0.695 | 0.555 |
| Flux | d5 | o | 0.556 | 0.771 | 0.541 |
| Flux | d6 | q | 0.592 | 0.716 | 0.606 |
| Flux | d6 | k | 0.565 | 0.748 | 0.575 |
| Flux | d6 | o | 0.564 | 0.761 | 0.559 |
| Flux | d7 | q | 0.581 | 0.712 | 0.588 |
| Flux | d7 | k | 0.585 | 0.723 | 0.582 |
| Flux | d7 | o | 0.619 | 0.746 | 0.617 |
| Flux | d8 | q | 0.617 | 0.738 | 0.621 |
| Flux | d8 | k | 0.581 | 0.729 | 0.602 |
| Flux | d8 | o | 0.656 | 0.784 | 0.653 |
| Flux | d9 | q | 0.636 | 0.761 | 0.628 |
| Flux | d9 | k | 0.579 | 0.768 | 0.577 |
| Flux | d9 | o | 0.627 | 0.811 | 0.609 |
| Flux | d10 | q | 0.666 | 0.817 | 0.671 |
| Flux | d10 | k | 0.617 | 0.851 | 0.622 |
| Flux | d10 | o | 0.803 | 0.874 | 0.814 |
| Flux | d11 | q | 0.721 | 0.833 | 0.722 |
| Flux | d11 | k | 0.678 | 0.861 | 0.689 |
| Flux | d11 | o | 0.877 | 0.876 | 0.882 |
| Flux | d12 | q | 0.783 | 0.884 | 0.820 |
| Flux | d12 | k | 0.722 | 0.906 | 0.793 |
| Flux | d12 | o | 0.734 | 0.902 | 0.795 |
| Flux | d13 | q | 0.694 | 0.848 | 0.787 |
| Flux | d13 | k | 0.614 | 0.862 | 0.722 |
| Flux | d13 | o | 0.751 | 0.870 | 0.818 |
| Flux | d14 | q | 0.663 | 0.912 | 0.699 |
| Flux | d14 | k | 0.614 | 0.909 | 0.692 |
| Flux | d14 | o | 0.841 | 0.917 | 0.805 |
| Flux | d15 | q | 0.694 | 0.904 | 0.721 |
| Flux | d15 | k | 0.562 | 0.916 | 0.602 |
| Flux | d15 | o | 0.718 | 0.869 | 0.677 |
| Flux | d16 | q | 0.767 | 0.881 | 0.761 |
| Flux | d16 | k | 0.671 | 0.911 | 0.725 |
| Flux | d16 | o | 0.690 | 0.897 | 0.723 |
| Flux | d17 | q | 0.826 | 0.862 | 0.865 |
| Flux | d17 | k | 0.676 | 0.896 | 0.781 |
| Flux | d17 | o | 0.785 | 0.894 | 0.791 |
| Flux | d18 | q | 0.873 | 0.825 | 0.907 |
| Flux | d18 | k | 0.675 | 0.860 | 0.823 |
| Flux | d18 | o | 0.648 | 0.741 | 0.749 |
| Flux | s0 | q | 0.887 | 0.843 | 0.819 |
| Flux | s0 | k | 0.775 | 0.858 | 0.763 |
| Flux | s0 | o | 0.700 | 0.862 | 0.675 |
| Flux | s1 | q | 0.854 | 0.873 | 0.783 |
| Flux | s1 | k | 0.673 | 0.857 | 0.660 |
| Flux | s1 | o | 0.689 | 0.853 | 0.656 |
| Flux | s2 | q | 0.827 | 0.876 | 0.765 |
| Flux | s2 | k | 0.642 | 0.864 | 0.640 |
| Flux | s2 | o | 0.698 | 0.853 | 0.664 |
| Flux | s3 | q | 0.889 | 0.901 | 0.851 |
| Flux | s3 | k | 0.693 | 0.876 | 0.724 |
| Flux | s3 | o | 0.678 | 0.775 | 0.677 |
| Flux | s4 | q | 0.895 | 0.881 | 0.791 |
| Flux | s4 | k | 0.612 | 0.868 | 0.597 |
| Flux | s4 | o | 0.698 | 0.871 | 0.703 |
| Flux | s5 | q | 0.862 | 0.901 | 0.732 |
| Flux | s5 | k | 0.680 | 0.906 | 0.622 |
| Flux | s5 | o | 0.770 | 0.848 | 0.729 |
| Flux | s6 | q | 0.876 | 0.933 | 0.772 |
| Flux | s6 | k | 0.706 | 0.920 | 0.678 |
| Flux | s6 | o | 0.706 | 0.824 | 0.681 |
| Flux | s7 | q | 0.841 | 0.896 | 0.725 |
| Flux | s7 | k | 0.754 | 0.875 | 0.658 |
| Flux | s7 | o | 0.758 | 0.835 | 0.711 |
| Flux | s8 | q | 0.849 | 0.918 | 0.760 |
| Flux | s8 | k | 0.795 | 0.901 | 0.705 |
| Flux | s8 | o | 0.596 | 0.799 | 0.623 |
| Flux | s9 | q | 0.838 | 0.866 | 0.808 |
| Flux | s9 | k | 0.714 | 0.806 | 0.732 |
| Flux | s9 | o | 0.775 | 0.770 | 0.783 |
| Flux | s10 | q | 0.866 | 0.861 | 0.882 |
| Flux | s10 | k | 0.795 | 0.842 | 0.856 |
| Flux | s10 | o | 0.672 | 0.718 | 0.771 |
| Flux | s11 | q | 0.804 | 0.794 | 0.766 |
| Flux | s11 | k | 0.782 | 0.801 | 0.770 |
| Flux | s11 | o | 0.742 | 0.801 | 0.687 |
| Flux | s12 | q | 0.899 | 0.881 | 0.894 |
| Flux | s12 | k | 0.780 | 0.866 | 0.871 |
| Flux | s12 | o | 0.625 | 0.808 | 0.747 |
| Flux | s13 | q | 0.845 | 0.849 | 0.888 |
| Flux | s13 | k | 0.806 | 0.875 | 0.876 |
| Flux | s13 | o | 0.684 | 0.744 | 0.724 |
| Flux | s14 | q | 0.810 | 0.857 | 0.862 |
| Flux | s14 | k | 0.758 | 0.878 | 0.852 |
| Flux | s14 | o | 0.633 | 0.738 | 0.635 |
| Flux | s15 | q | 0.742 | 0.781 | 0.768 |
| Flux | s15 | k | 0.767 | 0.837 | 0.834 |
| Flux | s15 | o | 0.608 | 0.654 | 0.618 |
| Flux | s16 | q | 0.799 | 0.814 | 0.831 |
| Flux | s16 | k | 0.739 | 0.838 | 0.817 |
| Flux | s16 | o | 0.711 | 0.756 | 0.707 |
| Flux | s17 | q | 0.771 | 0.842 | 0.783 |
| Flux | s17 | k | 0.756 | 0.869 | 0.812 |
| Flux | s17 | o | 0.562 | 0.800 | 0.523 |
| Flux | s18 | q | 0.754 | 0.839 | 0.747 |
| Flux | s18 | k | 0.716 | 0.843 | 0.787 |
| Flux | s18 | o | 0.520 | 0.629 | 0.578 |
| Flux | s19 | q | 0.733 | 0.799 | 0.742 |
| Flux | s19 | k | 0.662 | 0.809 | 0.735 |
| Flux | s19 | o | 0.534 | 0.757 | 0.521 |
| Flux | s20 | q | 0.761 | 0.832 | 0.781 |
| Flux | s20 | k | 0.773 | 0.870 | 0.818 |
| Flux | s20 | o | 0.615 | 0.806 | 0.667 |
| Flux | s21 | q | 0.763 | 0.820 | 0.738 |
| Flux | s21 | k | 0.726 | 0.832 | 0.767 |
| Flux | s21 | o | 0.675 | 0.755 | 0.618 |
| Flux | s22 | q | 0.775 | 0.845 | 0.774 |
| Flux | s22 | k | 0.739 | 0.838 | 0.788 |
| Flux | s22 | o | 0.504 | 0.747 | 0.530 |
| Flux | s23 | q | 0.770 | 0.833 | 0.793 |
| Flux | s23 | k | 0.735 | 0.829 | 0.822 |
| Flux | s23 | o | 0.563 | 0.722 | 0.647 |
| Flux | s24 | q | 0.782 | 0.839 | 0.776 |
| Flux | s24 | k | 0.742 | 0.821 | 0.814 |
| Flux | s24 | o | 0.524 | 0.709 | 0.543 |
| Flux | s25 | q | 0.780 | 0.869 | 0.773 |
| Flux | s25 | k | 0.739 | 0.842 | 0.826 |
| Flux | s25 | o | 0.469 | 0.737 | 0.546 |
| Flux | s26 | q | 0.722 | 0.854 | 0.696 |
| Flux | s26 | k | 0.665 | 0.759 | 0.710 |
| Flux | s26 | o | 0.525 | 0.757 | 0.543 |
| Flux | s27 | q | 0.628 | 0.801 | 0.619 |
| Flux | s27 | k | 0.637 | 0.788 | 0.676 |
| Flux | s27 | o | 0.565 | 0.639 | 0.584 |
| Flux | s28 | q | 0.612 | 0.789 | 0.621 |
| Flux | s28 | k | 0.598 | 0.779 | 0.623 |
| Flux | s28 | o | 0.416 | 0.718 | 0.424 |
| Flux | s29 | q | 0.593 | 0.771 | 0.592 |
| Flux | s29 | k | 0.614 | 0.774 | 0.659 |
| Flux | s29 | o | 0.497 | 0.657 | 0.560 |
| Flux | s30 | q | 0.601 | 0.797 | 0.592 |
| Flux | s30 | k | 0.588 | 0.788 | 0.638 |
| Flux | s30 | o | 0.513 | 0.689 | 0.555 |
| Flux | s31 | q | 0.596 | 0.783 | 0.619 |
| Flux | s31 | k | 0.606 | 0.745 | 0.639 |
| Flux | s31 | o | 0.461 | 0.731 | 0.546 |
| Flux | s32 | q | 0.617 | 0.829 | 0.674 |
| Flux | s32 | k | 0.638 | 0.801 | 0.686 |
| Flux | s32 | o | 0.523 | 0.690 | 0.548 |
| Flux | s33 | q | 0.611 | 0.815 | 0.653 |
| Flux | s33 | k | 0.602 | 0.780 | 0.644 |
| Flux | s33 | o | 0.449 | 0.685 | 0.535 |
| Flux | s34 | q | 0.542 | 0.751 | 0.584 |
| Flux | s34 | k | 0.557 | 0.734 | 0.602 |
| Flux | s34 | o | 0.376 | 0.641 | 0.426 |
| Flux | s35 | q | 0.484 | 0.745 | 0.489 |
| Flux | s35 | k | 0.462 | 0.726 | 0.468 |
| Flux | s35 | o | 0.494 | 0.642 | 0.508 |
| Flux | s36 | q | 0.455 | 0.678 | 0.446 |
| Flux | s36 | k | 0.449 | 0.743 | 0.433 |
| Flux | s36 | o | 0.417 | 0.644 | 0.397 |
| Flux | s37 | q | 0.490 | 0.616 | 0.465 |
| Flux | s37 | k | 0.482 | 0.586 | 0.453 |
| Flux | s37 | o | 0.490 | 0.590 | 0.428 |

Best Flux layers by hi-fa: s6/q 0.933; s6/k 0.920; s8/q 0.918; d14/o 0.917; d15/k 0.916; d14/q 0.912; d16/k 0.911; d14/k 0.909
