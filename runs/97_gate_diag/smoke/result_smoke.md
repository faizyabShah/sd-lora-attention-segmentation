# Run 97: gate-feature diagnostic, SD 1.5 vs SD 3.5 Medium (`PLAN.md`)

Mean over photos. drift = 1 − cos(same token, own vs other prompt) ÷ 1 − cos(random token pair); AUC object vs background of cosine to the class prototype (leave one photo out). A: own-prompt prototype, own-prompt test; B: own-prompt prototype, other-prompt test (the gate's situation); C: neutral prompt for both.


## sd15

| Block / module | feat | drift other | drift neutral | AUC A | AUC B | AUC C | A − B | photos |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| down_blocks.1.attentions.0.transformer_blocks.0.attn2 | head | 0.001 | 0.001 | 0.832 | 0.829 | 0.840 | +0.002 | 15 |
| down_blocks.1.attentions.0.transformer_blocks.0.attn2 | raw | 0.001 | 0.001 | 0.840 | 0.837 | 0.845 | +0.003 | 15 |
| down_blocks.1.attentions.1.transformer_blocks.0.attn2 | head | 0.003 | 0.002 | 0.748 | 0.743 | 0.729 | +0.005 | 15 |
| down_blocks.1.attentions.1.transformer_blocks.0.attn2 | raw | 0.003 | 0.002 | 0.773 | 0.769 | 0.759 | +0.004 | 15 |
| down_blocks.2.attentions.0.transformer_blocks.0.attn2 | head | 0.005 | 0.009 | 0.882 | 0.877 | 0.881 | +0.005 | 14 |
| down_blocks.2.attentions.0.transformer_blocks.0.attn2 | raw | 0.005 | 0.008 | 0.879 | 0.876 | 0.878 | +0.004 | 14 |
| down_blocks.2.attentions.1.transformer_blocks.0.attn2 | head | 0.013 | 0.018 | 0.877 | 0.802 | 0.884 | +0.075 | 14 |
| down_blocks.2.attentions.1.transformer_blocks.0.attn2 | raw | 0.013 | 0.017 | 0.874 | 0.801 | 0.883 | +0.073 | 14 |
| mid_block.attentions.0.transformer_blocks.0.attn2 | head | 0.031 | 0.036 | 0.933 | 0.917 | 0.915 | +0.016 | 10 |
| mid_block.attentions.0.transformer_blocks.0.attn2 | raw | 0.030 | 0.033 | 0.927 | 0.913 | 0.906 | +0.014 | 10 |
| up_blocks.1.attentions.0.transformer_blocks.0.attn2 | head | 0.021 | 0.016 | 0.935 | 0.913 | 0.917 | +0.022 | 14 |
| up_blocks.1.attentions.0.transformer_blocks.0.attn2 | raw | 0.020 | 0.016 | 0.936 | 0.913 | 0.918 | +0.023 | 14 |
| up_blocks.1.attentions.1.transformer_blocks.0.attn2 | head | 0.022 | 0.017 | 0.953 | 0.906 | 0.925 | +0.047 | 14 |
| up_blocks.1.attentions.1.transformer_blocks.0.attn2 | raw | 0.022 | 0.017 | 0.951 | 0.905 | 0.924 | +0.046 | 14 |
| up_blocks.1.attentions.2.transformer_blocks.0.attn2 | head | 0.020 | 0.015 | 0.898 | 0.885 | 0.885 | +0.013 | 14 |
| up_blocks.1.attentions.2.transformer_blocks.0.attn2 | raw | 0.020 | 0.015 | 0.898 | 0.885 | 0.884 | +0.013 | 14 |
| up_blocks.2.attentions.0.transformer_blocks.0.attn2 | head | 0.010 | 0.008 | 0.619 | 0.629 | 0.617 | -0.011 | 15 |
| up_blocks.2.attentions.0.transformer_blocks.0.attn2 | raw | 0.010 | 0.008 | 0.629 | 0.640 | 0.629 | -0.011 | 15 |
| up_blocks.2.attentions.1.transformer_blocks.0.attn2 | head | 0.008 | 0.006 | 0.585 | 0.591 | 0.583 | -0.005 | 15 |
| up_blocks.2.attentions.1.transformer_blocks.0.attn2 | raw | 0.008 | 0.006 | 0.589 | 0.593 | 0.587 | -0.004 | 15 |
| up_blocks.2.attentions.2.transformer_blocks.0.attn2 | head | 0.005 | 0.004 | 0.791 | 0.790 | 0.783 | +0.001 | 15 |
| up_blocks.2.attentions.2.transformer_blocks.0.attn2 | raw | 0.005 | 0.004 | 0.799 | 0.798 | 0.791 | +0.000 | 15 |

## sd35

| Block / module | feat | drift other | drift neutral | AUC A | AUC B | AUC C | A − B | photos |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | head | 0.000 | 0.000 | 0.746 | 0.746 | 0.746 | -0.000 | 15 |
| 0 | raw | 0.000 | 0.000 | 0.746 | 0.746 | 0.746 | -0.000 | 15 |
| 1 | head | 0.000 | 0.000 | 0.812 | 0.811 | 0.813 | +0.001 | 15 |
| 1 | raw | 0.000 | 0.000 | 0.812 | 0.812 | 0.813 | +0.001 | 15 |
| 10 | head | 0.008 | 0.006 | 0.909 | 0.904 | 0.901 | +0.005 | 15 |
| 10 | raw | 0.008 | 0.006 | 0.909 | 0.904 | 0.901 | +0.005 | 15 |
| 11 | head | 0.010 | 0.007 | 0.895 | 0.892 | 0.884 | +0.003 | 15 |
| 11 | raw | 0.010 | 0.007 | 0.895 | 0.892 | 0.884 | +0.003 | 15 |
| 12 | head | 0.007 | 0.004 | 0.890 | 0.890 | 0.883 | +0.000 | 15 |
| 12 | raw | 0.007 | 0.004 | 0.890 | 0.889 | 0.883 | +0.000 | 15 |
| 13 | head | 0.009 | 0.006 | 0.908 | 0.906 | 0.902 | +0.001 | 15 |
| 13 | raw | 0.009 | 0.006 | 0.908 | 0.906 | 0.901 | +0.001 | 15 |
| 14 | head | 0.009 | 0.006 | 0.936 | 0.935 | 0.933 | +0.001 | 15 |
| 14 | raw | 0.009 | 0.006 | 0.936 | 0.935 | 0.934 | +0.001 | 15 |
| 15 | head | 0.009 | 0.006 | 0.905 | 0.905 | 0.903 | +0.000 | 15 |
| 15 | raw | 0.009 | 0.006 | 0.905 | 0.905 | 0.903 | +0.000 | 15 |
| 16 | head | 0.009 | 0.006 | 0.880 | 0.878 | 0.876 | +0.002 | 15 |
| 16 | raw | 0.009 | 0.006 | 0.880 | 0.878 | 0.876 | +0.002 | 15 |
| 17 | head | 0.008 | 0.005 | 0.858 | 0.856 | 0.853 | +0.003 | 15 |
| 17 | raw | 0.008 | 0.005 | 0.859 | 0.856 | 0.853 | +0.003 | 15 |
| 18 | head | 0.008 | 0.006 | 0.893 | 0.893 | 0.890 | -0.000 | 15 |
| 18 | raw | 0.008 | 0.006 | 0.892 | 0.893 | 0.890 | -0.000 | 15 |
| 19 | head | 0.008 | 0.006 | 0.880 | 0.876 | 0.873 | +0.004 | 15 |
| 19 | raw | 0.008 | 0.006 | 0.879 | 0.875 | 0.873 | +0.004 | 15 |
| 2 | head | 0.001 | 0.001 | 0.886 | 0.885 | 0.885 | +0.001 | 15 |
| 2 | raw | 0.001 | 0.001 | 0.887 | 0.886 | 0.885 | +0.001 | 15 |
| 20 | head | 0.008 | 0.006 | 0.908 | 0.908 | 0.905 | +0.001 | 15 |
| 20 | raw | 0.008 | 0.006 | 0.908 | 0.908 | 0.905 | +0.001 | 15 |
| 21 | head | 0.007 | 0.006 | 0.907 | 0.907 | 0.905 | +0.000 | 15 |
| 21 | raw | 0.007 | 0.006 | 0.908 | 0.907 | 0.905 | +0.000 | 15 |
| 22 | head | 0.006 | 0.004 | 0.886 | 0.882 | 0.882 | +0.004 | 15 |
| 22 | raw | 0.006 | 0.004 | 0.887 | 0.883 | 0.882 | +0.004 | 15 |
| 23 | head | 0.008 | 0.006 | 0.861 | 0.856 | 0.858 | +0.004 | 15 |
| 23 | raw | 0.008 | 0.006 | 0.861 | 0.857 | 0.859 | +0.004 | 15 |
| 3 | head | 0.001 | 0.000 | 0.801 | 0.796 | 0.796 | +0.005 | 15 |
| 3 | raw | 0.001 | 0.000 | 0.801 | 0.796 | 0.795 | +0.005 | 15 |
| 4 | head | 0.002 | 0.001 | 0.908 | 0.908 | 0.906 | +0.000 | 15 |
| 4 | raw | 0.002 | 0.001 | 0.908 | 0.908 | 0.906 | +0.000 | 15 |
| 5 | head | 0.002 | 0.002 | 0.896 | 0.895 | 0.888 | +0.001 | 15 |
| 5 | raw | 0.002 | 0.002 | 0.896 | 0.895 | 0.888 | +0.001 | 15 |
| 6 | head | 0.004 | 0.003 | 0.923 | 0.920 | 0.918 | +0.003 | 15 |
| 6 | raw | 0.004 | 0.003 | 0.923 | 0.920 | 0.918 | +0.003 | 15 |
| 7 | head | 0.004 | 0.003 | 0.922 | 0.920 | 0.919 | +0.002 | 15 |
| 7 | raw | 0.004 | 0.003 | 0.922 | 0.920 | 0.919 | +0.002 | 15 |
| 8 | head | 0.005 | 0.003 | 0.912 | 0.909 | 0.906 | +0.003 | 15 |
| 8 | raw | 0.005 | 0.003 | 0.912 | 0.909 | 0.906 | +0.003 | 15 |
| 9 | head | 0.008 | 0.006 | 0.916 | 0.912 | 0.907 | +0.004 | 15 |
| 9 | raw | 0.008 | 0.006 | 0.916 | 0.912 | 0.907 | +0.004 | 15 |

## Pre-registered comparison (PLAN.md)

Photos valid for every row of both models: 10 (SD 1.5's 8 x 8 grid drops small objects).

| Features | feat | drift other | AUC A | AUC B | AUC C | A − B |
|---|---|---:|---:|---:|---:|---:|
| SD 1.5 gate modules (8 + up16) | raw | 0.026 | 0.937 | 0.919 | 0.927 | +0.019 |
| SD 1.5 gate modules (8 + up16) | head | 0.026 | 0.940 | 0.922 | 0.931 | +0.019 |
| SD 3.5 best block by A (block 14) | raw | 0.011 | 0.935 | 0.935 | 0.934 | -0.000 |
| SD 3.5 run 96 gate blocks (1, 4, 7, 10, 13, 16) | raw | 0.006 | 0.899 | 0.900 | 0.898 | -0.000 |
| SD 3.5 best block by A (block 14) | head | 0.011 | 0.935 | 0.935 | 0.934 | -0.000 |
| SD 3.5 run 96 gate blocks (1, 4, 7, 10, 13, 16) | head | 0.006 | 0.899 | 0.900 | 0.898 | -0.000 |
