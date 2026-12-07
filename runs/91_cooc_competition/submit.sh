#!/bin/bash
# Run 91 stage 1: cooc -> C3 fit -> capture (3 GPU shards) -> run 66 scorer -> report. Resumable.
set -e
T='source /home/shafa/sg_comp/tmp/r52/env.sh'
S='export CO91_WORK=/home/shafa/sg_comp/jc_co91 D166_WORK=/home/shafa/sg_comp/jc_co91/dev D166_GUIDED=R2 D166_CRF='
L=/home/shafa/sg_comp/tmp/r91; P=scripts/jc_cooc91.py; D="--chdir /home/shafa/sd-lora-attention-segmentation"
G="-p gpu --gres=gpu:1 -c 4 --mem 48G -t 11:30:00 $D"; C="-p cpu -c 16 --mem 64G -t 11:30:00 $D"
F=$(sbatch --parsable $C -J r91-fit -o $L/fit.%j.log --wrap "$T && $S && python $P cooc && python $P fit")
CS=""
for k in 0 1 2; do CS="$CS:$(sbatch --parsable $G -d afterok:$F -J r91-cap$k -o $L/cap_$k.%j.log --wrap "$T && $S && python $P capture --shard $k --num-shards 3")"; done
R=$(sbatch --parsable $C -d afterok$CS -J r91-report -o $L/report.%j.log --wrap "$T && $S && python $P score --workers 16 && python $P report")
echo "fit $F capture$CS report $R"
