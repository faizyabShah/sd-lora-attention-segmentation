#!/bin/bash
# Run 90 Amendment 2: gen-pass (4 shards per set) -> gen-fit -> u-/L/F captures (4 shards per set) -> run 66 scorer -> report-gen. Resumable.
set -e
T='source /home/shafa/sg_comp/tmp/r52/env.sh'
S='export NEG90_WORK=/home/shafa/sg_comp/jc_neg90 D166_WORK=/home/shafa/sg_comp/jc_neg90/gen D166_GUIDED=R2 D166_CRF='
L=/home/shafa/sg_comp/tmp/r90; P=scripts/jc_neg90.py; D="--chdir /home/shafa/sd-lora-attention-segmentation"
G="-p gpu --gres=gpu:1 -c 4 --mem 48G -t 11:30:00 $D"; C="-p cpu -c 16 --mem 64G -t 11:30:00 $D"
PS=""
for s in voc coco; do for k in 0 1 2 3; do
  PS="$PS:$(sbatch --parsable $G -J r90g-pass-$s$k -o $L/gpass_${s}_$k.%j.log --wrap "$T && $S && python $P gen-pass --set $s --shard $k --num-shards 4")"; done; done
F=$(sbatch --parsable $C -d afterok$PS -J r90g-fit -o $L/gfit.%j.log --wrap "$T && $S && python $P gen-fit --workers 16")
CS=""
for s in voc coco; do for k in 0 1 2 3; do
  CS="$CS:$(sbatch --parsable $G -d afterok:$F -J r90g-$s$k -o $L/gcap_${s}_$k.%j.log --wrap "$T && $S && python $P capture-gen --set $s --shard $k --num-shards 4")"; done; done
R=$(sbatch --parsable $C -d afterok$CS -J r90g-report -o $L/greport.%j.log --wrap "$T && $S && for s in voc coco; do python scripts/jc_d166.py score --dom gen --set \$s --workers 16; done && python $P report-gen")
echo "pass$PS fit $F capture$CS report $R"
