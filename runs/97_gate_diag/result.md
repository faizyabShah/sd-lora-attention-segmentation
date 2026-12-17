# Run 97: gate-feature diagnostic, SD 1.5 vs SD 3.5 Medium (`PLAN.md`)

Mean over photos. drift = 1 − cos(same token, own vs other prompt) ÷ 1 − cos(random token pair); AUC object vs background of cosine to the class prototype (leave one photo out). A: own-prompt prototype, own-prompt test; B: own-prompt prototype, other-prompt test (the gate's situation); C: neutral prompt for both.


## sd15

| Block / module | feat | drift other | drift neutral | AUC A | AUC B | AUC C | A − B | photos |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| down_blocks.1.attentions.0.transformer_blocks.0.attn2 | head | 0.001 | 0.001 | 0.715 | 0.713 | 0.718 | +0.002 | 471 |
| down_blocks.1.attentions.0.transformer_blocks.0.attn2 | raw | 0.001 | 0.001 | 0.724 | 0.722 | 0.727 | +0.002 | 471 |
| down_blocks.1.attentions.1.transformer_blocks.0.attn2 | head | 0.003 | 0.002 | 0.676 | 0.671 | 0.669 | +0.005 | 471 |
| down_blocks.1.attentions.1.transformer_blocks.0.attn2 | raw | 0.003 | 0.002 | 0.690 | 0.685 | 0.685 | +0.005 | 471 |
| down_blocks.2.attentions.0.transformer_blocks.0.attn2 | head | 0.004 | 0.006 | 0.802 | 0.793 | 0.799 | +0.009 | 458 |
| down_blocks.2.attentions.0.transformer_blocks.0.attn2 | raw | 0.004 | 0.006 | 0.803 | 0.795 | 0.800 | +0.008 | 458 |
| down_blocks.2.attentions.1.transformer_blocks.0.attn2 | head | 0.012 | 0.013 | 0.809 | 0.781 | 0.811 | +0.028 | 458 |
| down_blocks.2.attentions.1.transformer_blocks.0.attn2 | raw | 0.012 | 0.012 | 0.810 | 0.783 | 0.812 | +0.027 | 458 |
| mid_block.attentions.0.transformer_blocks.0.attn2 | head | 0.023 | 0.021 | 0.906 | 0.902 | 0.905 | +0.005 | 346 |
| mid_block.attentions.0.transformer_blocks.0.attn2 | raw | 0.022 | 0.020 | 0.906 | 0.901 | 0.904 | +0.005 | 346 |
| up_blocks.1.attentions.0.transformer_blocks.0.attn2 | head | 0.015 | 0.012 | 0.899 | 0.891 | 0.898 | +0.009 | 458 |
| up_blocks.1.attentions.0.transformer_blocks.0.attn2 | raw | 0.015 | 0.011 | 0.901 | 0.892 | 0.899 | +0.008 | 458 |
| up_blocks.1.attentions.1.transformer_blocks.0.attn2 | head | 0.014 | 0.010 | 0.894 | 0.881 | 0.886 | +0.013 | 458 |
| up_blocks.1.attentions.1.transformer_blocks.0.attn2 | raw | 0.014 | 0.010 | 0.895 | 0.882 | 0.887 | +0.013 | 458 |
| up_blocks.1.attentions.2.transformer_blocks.0.attn2 | head | 0.014 | 0.009 | 0.864 | 0.860 | 0.860 | +0.004 | 458 |
| up_blocks.1.attentions.2.transformer_blocks.0.attn2 | raw | 0.014 | 0.009 | 0.863 | 0.859 | 0.858 | +0.004 | 458 |
| up_blocks.2.attentions.0.transformer_blocks.0.attn2 | head | 0.007 | 0.005 | 0.695 | 0.695 | 0.689 | +0.000 | 471 |
| up_blocks.2.attentions.0.transformer_blocks.0.attn2 | raw | 0.007 | 0.005 | 0.698 | 0.698 | 0.693 | +0.000 | 471 |
| up_blocks.2.attentions.1.transformer_blocks.0.attn2 | head | 0.006 | 0.004 | 0.647 | 0.648 | 0.645 | -0.001 | 471 |
| up_blocks.2.attentions.1.transformer_blocks.0.attn2 | raw | 0.006 | 0.004 | 0.650 | 0.651 | 0.648 | -0.001 | 471 |
| up_blocks.2.attentions.2.transformer_blocks.0.attn2 | head | 0.004 | 0.003 | 0.665 | 0.667 | 0.664 | -0.001 | 471 |
| up_blocks.2.attentions.2.transformer_blocks.0.attn2 | raw | 0.004 | 0.003 | 0.668 | 0.670 | 0.668 | -0.002 | 471 |

## sd35

| Block / module | feat | drift other | drift neutral | AUC A | AUC B | AUC C | A − B | photos |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | head | 0.000 | 0.000 | 0.704 | 0.704 | 0.704 | -0.000 | 471 |
| 0 | raw | 0.000 | 0.000 | 0.704 | 0.704 | 0.704 | -0.000 | 471 |
| 1 | head | 0.000 | 0.000 | 0.685 | 0.685 | 0.685 | -0.000 | 471 |
| 1 | raw | 0.000 | 0.000 | 0.685 | 0.685 | 0.685 | -0.000 | 471 |
| 10 | head | 0.009 | 0.006 | 0.865 | 0.861 | 0.860 | +0.004 | 471 |
| 10 | raw | 0.009 | 0.006 | 0.865 | 0.861 | 0.860 | +0.004 | 471 |
| 11 | head | 0.011 | 0.007 | 0.863 | 0.859 | 0.857 | +0.004 | 471 |
| 11 | raw | 0.011 | 0.007 | 0.863 | 0.859 | 0.857 | +0.004 | 471 |
| 12 | head | 0.006 | 0.004 | 0.853 | 0.850 | 0.848 | +0.003 | 471 |
| 12 | raw | 0.006 | 0.004 | 0.852 | 0.850 | 0.848 | +0.003 | 471 |
| 13 | head | 0.009 | 0.006 | 0.857 | 0.855 | 0.854 | +0.003 | 471 |
| 13 | raw | 0.009 | 0.006 | 0.857 | 0.855 | 0.854 | +0.003 | 471 |
| 14 | head | 0.009 | 0.006 | 0.842 | 0.839 | 0.838 | +0.003 | 471 |
| 14 | raw | 0.009 | 0.006 | 0.842 | 0.839 | 0.838 | +0.003 | 471 |
| 15 | head | 0.008 | 0.005 | 0.839 | 0.836 | 0.835 | +0.003 | 471 |
| 15 | raw | 0.008 | 0.005 | 0.839 | 0.836 | 0.835 | +0.003 | 471 |
| 16 | head | 0.008 | 0.005 | 0.816 | 0.813 | 0.811 | +0.003 | 471 |
| 16 | raw | 0.008 | 0.005 | 0.816 | 0.813 | 0.811 | +0.003 | 471 |
| 17 | head | 0.007 | 0.004 | 0.811 | 0.807 | 0.806 | +0.004 | 471 |
| 17 | raw | 0.007 | 0.004 | 0.811 | 0.808 | 0.806 | +0.004 | 471 |
| 18 | head | 0.006 | 0.004 | 0.799 | 0.798 | 0.795 | +0.001 | 471 |
| 18 | raw | 0.006 | 0.004 | 0.799 | 0.797 | 0.795 | +0.001 | 471 |
| 19 | head | 0.007 | 0.005 | 0.806 | 0.803 | 0.801 | +0.004 | 471 |
| 19 | raw | 0.007 | 0.005 | 0.806 | 0.803 | 0.801 | +0.004 | 471 |
| 2 | head | 0.001 | 0.001 | 0.757 | 0.757 | 0.755 | -0.000 | 471 |
| 2 | raw | 0.001 | 0.001 | 0.757 | 0.757 | 0.755 | -0.000 | 471 |
| 20 | head | 0.006 | 0.004 | 0.807 | 0.806 | 0.804 | +0.001 | 471 |
| 20 | raw | 0.006 | 0.004 | 0.807 | 0.806 | 0.804 | +0.001 | 471 |
| 21 | head | 0.006 | 0.004 | 0.811 | 0.809 | 0.808 | +0.002 | 471 |
| 21 | raw | 0.006 | 0.004 | 0.811 | 0.809 | 0.808 | +0.002 | 471 |
| 22 | head | 0.004 | 0.003 | 0.787 | 0.786 | 0.785 | +0.001 | 471 |
| 22 | raw | 0.004 | 0.003 | 0.787 | 0.787 | 0.785 | +0.001 | 471 |
| 23 | head | 0.005 | 0.004 | 0.765 | 0.765 | 0.764 | +0.000 | 471 |
| 23 | raw | 0.005 | 0.004 | 0.765 | 0.765 | 0.765 | +0.000 | 471 |
| 3 | head | 0.001 | 0.000 | 0.715 | 0.714 | 0.713 | +0.001 | 471 |
| 3 | raw | 0.001 | 0.000 | 0.715 | 0.714 | 0.713 | +0.001 | 471 |
| 4 | head | 0.002 | 0.001 | 0.809 | 0.808 | 0.806 | +0.001 | 471 |
| 4 | raw | 0.002 | 0.001 | 0.809 | 0.808 | 0.806 | +0.001 | 471 |
| 5 | head | 0.002 | 0.002 | 0.833 | 0.831 | 0.830 | +0.002 | 471 |
| 5 | raw | 0.002 | 0.002 | 0.833 | 0.831 | 0.830 | +0.002 | 471 |
| 6 | head | 0.004 | 0.003 | 0.835 | 0.831 | 0.829 | +0.004 | 471 |
| 6 | raw | 0.004 | 0.003 | 0.835 | 0.831 | 0.829 | +0.004 | 471 |
| 7 | head | 0.005 | 0.003 | 0.856 | 0.852 | 0.852 | +0.004 | 471 |
| 7 | raw | 0.005 | 0.003 | 0.856 | 0.852 | 0.852 | +0.004 | 471 |
| 8 | head | 0.005 | 0.003 | 0.848 | 0.843 | 0.842 | +0.005 | 471 |
| 8 | raw | 0.005 | 0.003 | 0.848 | 0.843 | 0.842 | +0.005 | 471 |
| 9 | head | 0.009 | 0.006 | 0.867 | 0.864 | 0.862 | +0.003 | 471 |
| 9 | raw | 0.009 | 0.006 | 0.867 | 0.864 | 0.862 | +0.003 | 471 |

## Pre-registered comparison (PLAN.md)

Photos valid for every row of both models: 346 (SD 1.5's 8 x 8 grid drops small objects).

| Features | feat | drift other | AUC A | AUC B | AUC C | A − B |
|---|---|---:|---:|---:|---:|---:|
| SD 1.5 gate modules (8 + up16) | raw | 0.017 | 0.885 | 0.881 | 0.884 | +0.005 |
| SD 1.5 gate modules (8 + up16) | head | 0.017 | 0.886 | 0.881 | 0.885 | +0.005 |
| SD 3.5 best block by A (block 9) | raw | 0.010 | 0.869 | 0.867 | 0.863 | +0.003 |
| SD 3.5 run 96 gate blocks (1, 4, 7, 10, 13, 16) | raw | 0.006 | 0.817 | 0.814 | 0.813 | +0.003 |
| SD 3.5 best block by A (block 9) | head | 0.010 | 0.869 | 0.867 | 0.863 | +0.003 |
| SD 3.5 run 96 gate blocks (1, 4, 7, 10, 13, 16) | head | 0.006 | 0.817 | 0.814 | 0.813 | +0.003 |
