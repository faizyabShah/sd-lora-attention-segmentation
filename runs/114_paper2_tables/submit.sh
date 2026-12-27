#!/bin/bash
# run 114 full chain on renyi (2 x A100): dumps -> fits -> eval array (2 at a time) -> scoring (CPU) -> report
set -eo pipefail
cd /home/shafa/sd-lora-attention-segmentation
E='source /home/shafa/sg_comp/tmp/r52/env.sh'; P='python scripts/jc_d114.py'; L=/home/shafa/sg_comp/tmp/r114; WK=/home/shafa/sg_comp/jc_d114
G="-p gpu --gres=gpu:1 -w renyi -c 8 --mem 60G -n 1 --chdir $PWD"
D0=$(sbatch --parsable $G -t 6:00:00 -J x14dump0 -o $L/x14dump0_%j.log --wrap "$E && $P ctxdump && $P prof100 --shard 0 --num-shards 2")
D1=$(sbatch --parsable $G -t 6:00:00 -J x14dump1 -o $L/x14dump1_%j.log --wrap "$E && $P prof100 --shard 1 --num-shards 2")
FT=$(sbatch --parsable -d afterok:$D0:$D1 $G -t 4:00:00 -J x14fit -o $L/x14fit_%j.log --wrap "$E && $P fit")
J=(voc:0:1 gvoc:0:1 gcoco:0:1); for k in 0 1 2 3; do J+=(coco:$k:4); done; for k in 0 1 2 3 4 5; do J+=(context:$k:6); done
printf '%s\n' "${J[@]}" > $L/tasks.txt
A=$(sbatch --parsable -d afterok:$FT --array=0-$((${#J[@]}-1))%2 $G -t 12:00:00 -J x14eval -o $L/x14eval_%A_%a.log runs/114_paper2_tables/task.sh)
SC="D166_WORK=$WK D166_GUIDED=V0,R2 D166_CRF=V0,R2 D166_CRF_SEEDS=ours"
R=$(sbatch --parsable -d afterok:$A -p cpu -c 24 --mem 64G -t 12:00:00 -n 1 --chdir $PWD -J x14score -o $L/x14score_%j.log --wrap \
  "$E && for d in real:voc gen:voc gen:coco real:coco real:context; do $SC python scripts/jc_d166.py score --dom \${d%%:*} --set \${d##*:} --workers 24; done && $P report")
echo "dumps $D0 $D1  fit $FT  eval $A  score+report $R"
