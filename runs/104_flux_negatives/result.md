# Run 104: are the gate's negatives the problem on Flux? (exploratory, label-using, dev94[::2]; `PLAN.md`)

AUC among high-seed tokens (ungated seed ≥ 0.4), object vs not, mean over items (0.5 = chance). L / FA: leave-one-out true object / real false-activation means; P / AW: the label-free profile / its absent-word centroids. **P + AW is the gate actually used.**

| Backbone | layer | feature | profile | fit | items | L | L+FA | L+AW | P | P+FA | P+AW | cos(FA,AW) | cos(L,FA) | cos(P,L) |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SD 1.5 | down_blocks.2.a0 | q head | run 94 | F | 684 | 0.664 | 0.803 | 0.683 | 0.590 | 0.743 | 0.605 | 0.944 | 0.953 | 0.951 |
| SD 1.5 | down_blocks.2.a1 | q head | run 94 | F | 684 | 0.707 | 0.833 | 0.758 | 0.650 | 0.758 | 0.695 | 0.918 | 0.930 | 0.936 |
| SD 1.5 | mid_block.a0 (gate) | q head | run 94 | F | 586 | 0.795 | 0.862 | 0.797 | 0.778 | 0.824 | 0.788 | 0.891 | 0.906 | 0.922 |
| SD 1.5 | up_blocks.1.a0 (gate) | q head | run 94 | F | 684 | 0.776 | 0.864 | 0.821 | 0.725 | 0.800 | 0.767 | 0.908 | 0.914 | 0.936 |
| SD 1.5 | up_blocks.1.a1 (gate) | q head | run 94 | F | 684 | 0.753 | 0.849 | 0.841 | 0.648 | 0.695 | 0.752 | 0.916 | 0.925 | 0.932 |
| SD 1.5 | up_blocks.1.a2 (gate) | q head | run 94 | F | 684 | 0.709 | 0.840 | 0.814 | 0.574 | 0.667 | 0.713 | 0.931 | 0.937 | 0.938 |
| Flux | d14 | q | run 103 seed | F | 699 | 0.649 | 0.777 | 0.481 | 0.666 | 0.710 | 0.530 | 0.933 | 0.950 | 0.933 |
| Flux | d14 | q | run 103 seed | N | 699 | 0.649 | 0.777 | 0.457 | 0.666 | 0.710 | 0.488 | 0.935 | 0.950 | 0.933 |
| Flux | d14 | q | run 103 walk | F | 699 | 0.649 | 0.777 | 0.474 | 0.674 | 0.750 | 0.522 | 0.931 | 0.950 | 0.978 |
| Flux | d14 | q | run 103 walk | N | 699 | 0.649 | 0.777 | 0.457 | 0.674 | 0.750 | 0.493 | 0.935 | 0.950 | 0.978 |
| Flux | d14 | o | run 103 seed | F | 699 | 0.811 | 0.819 | 0.681 | 0.761 | 0.769 | 0.694 | 0.665 | 0.716 | 0.778 |
| Flux | d14 | o | run 103 seed | N | 699 | 0.811 | 0.819 | 0.640 | 0.761 | 0.769 | 0.644 | 0.682 | 0.716 | 0.778 |
| Flux | d14 | o | run 103 walk | F | 699 | 0.811 | 0.819 | 0.672 | 0.791 | 0.795 | 0.678 | 0.670 | 0.716 | 0.838 |
| Flux | d14 | o | run 103 walk | N | 699 | 0.811 | 0.819 | 0.640 | 0.791 | 0.795 | 0.650 | 0.682 | 0.716 | 0.838 |
| Flux | d16 | q | run 103 seed | F | 699 | 0.714 | 0.774 | 0.514 | 0.669 | 0.684 | 0.525 | 0.918 | 0.941 | 0.917 |
| Flux | d16 | q | run 103 seed | N | 699 | 0.714 | 0.774 | 0.485 | 0.669 | 0.684 | 0.459 | 0.921 | 0.941 | 0.917 |
| Flux | d16 | q | run 103 walk | F | 699 | 0.714 | 0.774 | 0.509 | 0.707 | 0.750 | 0.534 | 0.916 | 0.941 | 0.977 |
| Flux | d16 | q | run 103 walk | N | 699 | 0.714 | 0.774 | 0.485 | 0.707 | 0.750 | 0.504 | 0.921 | 0.941 | 0.977 |
| Flux | d16 | o | run 103 seed | F | 699 | 0.792 | 0.830 | 0.665 | 0.727 | 0.751 | 0.634 | 0.661 | 0.744 | 0.771 |
| Flux | d16 | o | run 103 seed | N | 699 | 0.792 | 0.830 | 0.617 | 0.727 | 0.751 | 0.573 | 0.668 | 0.744 | 0.771 |
| Flux | d16 | o | run 103 walk | F | 699 | 0.792 | 0.830 | 0.640 | 0.776 | 0.801 | 0.649 | 0.656 | 0.744 | 0.838 |
| Flux | d16 | o | run 103 walk | N | 699 | 0.792 | 0.830 | 0.617 | 0.776 | 0.801 | 0.632 | 0.668 | 0.744 | 0.838 |
| Flux | d18 | q | run 103 seed | F | 699 | 0.772 | 0.796 | 0.580 | 0.730 | 0.785 | 0.655 | 0.875 | 0.885 | 0.916 |
| Flux | d18 | q | run 103 seed | N | 699 | 0.772 | 0.796 | 0.539 | 0.730 | 0.785 | 0.606 | 0.882 | 0.885 | 0.916 |
| Flux | d18 | q | run 103 walk | F | 699 | 0.772 | 0.796 | 0.574 | 0.750 | 0.779 | 0.596 | 0.876 | 0.885 | 0.955 |
| Flux | d18 | q | run 103 walk | N | 699 | 0.772 | 0.796 | 0.539 | 0.750 | 0.779 | 0.550 | 0.882 | 0.885 | 0.955 |
| Flux | d18 | o | run 103 seed | F | 699 | 0.794 | 0.826 | 0.715 | 0.781 | 0.823 | 0.744 | 0.740 | 0.772 | 0.840 |
| Flux | d18 | o | run 103 seed | N | 699 | 0.794 | 0.826 | 0.661 | 0.781 | 0.823 | 0.688 | 0.761 | 0.772 | 0.840 |
| Flux | d18 | o | run 103 walk | F | 699 | 0.794 | 0.826 | 0.711 | 0.772 | 0.809 | 0.702 | 0.743 | 0.772 | 0.857 |
| Flux | d18 | o | run 103 walk | N | 699 | 0.794 | 0.826 | 0.661 | 0.772 | 0.809 | 0.657 | 0.761 | 0.772 | 0.857 |
| Flux | s0 | q | run 103 seed | F | 699 | 0.787 | 0.798 | 0.694 | 0.706 | 0.710 | 0.659 | 0.874 | 0.877 | 0.895 |
| Flux | s0 | q | run 103 seed | N | 699 | 0.787 | 0.798 | 0.675 | 0.706 | 0.710 | 0.635 | 0.886 | 0.877 | 0.895 |
| Flux | s0 | q | run 103 walk | F | 699 | 0.787 | 0.798 | 0.684 | 0.765 | 0.783 | 0.697 | 0.882 | 0.877 | 0.957 |
| Flux | s0 | q | run 103 walk | N | 699 | 0.787 | 0.798 | 0.675 | 0.765 | 0.783 | 0.688 | 0.886 | 0.877 | 0.957 |
| Flux | s0 | o | run 103 seed | F | 699 | 0.801 | 0.829 | 0.789 | 0.727 | 0.770 | 0.734 | 0.705 | 0.730 | 0.779 |
| Flux | s0 | o | run 103 seed | N | 699 | 0.801 | 0.829 | 0.766 | 0.727 | 0.770 | 0.700 | 0.729 | 0.730 | 0.779 |
| Flux | s0 | o | run 103 walk | F | 699 | 0.801 | 0.829 | 0.780 | 0.794 | 0.815 | 0.771 | 0.719 | 0.730 | 0.834 |
| Flux | s0 | o | run 103 walk | N | 699 | 0.801 | 0.829 | 0.766 | 0.794 | 0.815 | 0.757 | 0.729 | 0.730 | 0.834 |
| Flux | d3 | q | run 101 | N | 699 | 0.576 | 0.641 | 0.489 | 0.559 | 0.606 | 0.500 | 0.935 | 0.953 | 0.950 |
| Flux | d3 | q | run 101 | F | 699 | 0.576 | 0.641 | 0.502 | 0.559 | 0.606 | 0.518 | 0.928 | 0.953 | 0.950 |
| Flux | d8 | q | run 101 | N | 699 | 0.638 | 0.722 | 0.465 | 0.640 | 0.688 | 0.465 | 0.925 | 0.965 | 0.963 |
| Flux | d8 | q | run 101 | F | 699 | 0.638 | 0.722 | 0.489 | 0.640 | 0.688 | 0.507 | 0.913 | 0.965 | 0.963 |
| Flux | d13 | q | run 101 | N | 699 | 0.709 | 0.775 | 0.485 | 0.677 | 0.707 | 0.468 | 0.853 | 0.896 | 0.878 |
| Flux | d13 | q | run 101 | F | 699 | 0.709 | 0.775 | 0.510 | 0.677 | 0.707 | 0.519 | 0.846 | 0.896 | 0.878 |
| Flux | d18 | q | run 101 | N | 699 | 0.772 | 0.796 | 0.539 | 0.730 | 0.785 | 0.606 | 0.882 | 0.885 | 0.916 |
| Flux | d18 | q | run 101 | F | 699 | 0.772 | 0.796 | 0.580 | 0.730 | 0.785 | 0.655 | 0.875 | 0.885 | 0.916 |
| Flux | s9 | q | run 101 | N | 699 | 0.782 | 0.783 | 0.724 | 0.735 | 0.781 | 0.698 | 0.912 | 0.890 | 0.923 |
| Flux | s9 | q | run 101 | F | 699 | 0.782 | 0.783 | 0.760 | 0.735 | 0.781 | 0.736 | 0.903 | 0.890 | 0.923 |
| Flux | s28 | q | run 101 | N | 699 | 0.636 | 0.752 | 0.630 | 0.536 | 0.590 | 0.478 | 0.970 | 0.974 | 0.976 |
| Flux | s28 | q | run 101 | F | 699 | 0.636 | 0.752 | 0.637 | 0.536 | 0.590 | 0.480 | 0.969 | 0.974 | 0.976 |

## Summary (mean over the gate's layers and items)

| | L | L+FA | L+AW | P | P+FA | P+AW | cos(FA,AW) | cos(L,FA) | cos(P,L) | L+FA − L+AW | L+FA − P+FA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SD 1.5 paper gate (its modules) | 0.757 | 0.853 | 0.819 | 0.678 | 0.744 | 0.754 | 0.912 | 0.920 | 0.932 | +0.034 | +0.110 |
| Flux run 103 gate (s0 q walk F) | 0.787 | 0.798 | 0.684 | 0.765 | 0.783 | 0.697 | 0.882 | 0.877 | 0.957 | +0.114 | +0.015 |
| Flux run 101 gate (6 blocks q N) | 0.686 | 0.745 | 0.555 | 0.646 | 0.693 | 0.536 | 0.913 | 0.927 | 0.934 | +0.189 | +0.052 |
| Flux all run 103 variants | 0.765 | 0.806 | 0.620 | 0.737 | 0.768 | 0.627 | 0.803 | 0.827 | 0.879 | +0.186 | +0.038 |

## Reading (against the readings fixed in `PLAN.md`)

- **The negatives are the bottleneck on Flux.** With true object tokens, absent-word negatives instead of real false
  activations cost Flux 0.114 (run 103 gate) and 0.189 (run 101 gate). On SD 1.5 the cost is 0.034. This meets the
  pre-set reading (≥ 0.05 on Flux, close on SD 1.5).
- **On Flux, absent-word negatives are worse than none.**
  - With the label-free profile (run 103 gate): P 0.765 vs P + AW 0.697.
  - With true object tokens: L 0.787 vs L + AW 0.684.
  - SD 1.5 is the other way round: P 0.678 vs P + AW 0.754.
- **The positives are not the bottleneck on Flux.** The label-free profile with real false activations nearly matches true
  object tokens: P + FA 0.783 vs L + FA 0.798 (run 103 gate). On SD 1.5 the profile is the weaker part (0.744 vs 0.853).
- **Raw cosines don't show it.** Absent-word centroids and real false activations are about equally close on both backbones
  (cos 0.88–0.91). The difference is in the direction that separates them from the object, not in raw similarity.
- Best Flux layer: s0 with o features and walk positives. P + FA 0.815, P + AW 0.771, L + FA 0.829.
