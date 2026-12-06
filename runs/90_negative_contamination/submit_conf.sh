#!/bin/bash
# Run 90 Amendment 1 (confirmation of F): all-word pass (2 shards) -> F refit -> u-/L/F captures on Context val (4), VOC val (1),
# COCO val2017 (2) -> run 66 scorer -> report-conf. Resumable.
set -e
T='source /home/shafa/sg_comp/tmp/r52/env.sh'
S='export NEG90_WORK=/home/shafa/sg_comp/jc_neg90 D166_WORK=/home/shafa/sg_comp/jc_neg90/conf D166_GUIDED=R2 D166_CRF='
L=/home/shafa/sg_comp/tmp/r90; P=scripts/jc_neg90.py
G="-p gpu --gres=gpu:1 -c 4 --mem 48G -t 11:30:00"; C="-p cpu -c 16 --mem 64G -t 11:30:00"
PS=""
for s in 0 1; do PS="$PS:$(sbatch --parsable $G -J r90c-pass-$s -o $L/cpass_$s.%j.log --wrap "$T && $S && python $P pass --all --shard $s --num-shards 2")"; done
F=$(sbatch --parsable $C -d afterok$PS -J r90c-fit -o $L/cfit.%j.log --wrap "$T && $S && python $P fit-all")
CS=""
for spec in "context 0 4" "context 1 4" "context 2 4" "context 3 4" "voc 0 1" "coco 0 2" "coco 1 2"; do set -- $spec
  CS="$CS:$(sbatch --parsable $G -d afterok:$F -J r90c-$1-$2 -o $L/ccap_$1_$2.%j.log --wrap "$T && $S && python $P capture-real --set $1 --shard $2 --num-shards $3")"
done
R=$(sbatch --parsable $C -d afterok$CS -J r90c-report -o $L/creport.%j.log --wrap "$T && $S && for s in context voc coco; do python scripts/jc_d166.py score --dom real --set \$s --workers 16; done && python $P report-conf")
echo "pass$PS fit $F capture$CS report $R"
