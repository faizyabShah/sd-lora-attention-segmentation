#!/bin/bash
# run 118 chain: dumps (4 GPUs) -> fits -> eval array (4 at a time) -> scoring (CPU) -> report
set -eo pipefail
cd /home/shafa/sd-lora-attention-segmentation
E='source /home/shafa/sg_comp/tmp/r52/env.sh'; P='python scripts/jc_d118.py'; L=/home/shafa/sg_comp/tmp/r118; WK=/home/shafa/sg_comp/jc_d118
G="-p gpu --gres=gpu:1 -x neumann -c 8 --mem 60G -n 1 --chdir $PWD"
D0=$(sbatch --parsable $G -t 8:00:00 -J x18d0 -o $L/x18d0_%j.log --wrap "$E && $P ctxdump --shard 0 --num-shards 2")
D1=$(sbatch --parsable $G -t 8:00:00 -J x18d1 -o $L/x18d1_%j.log --wrap "$E && $P ctxdump --shard 1 --num-shards 2")
D2=$(sbatch --parsable $G -t 8:00:00 -J x18d2 -o $L/x18d2_%j.log --wrap "$E && $P fit3 --mods 4,5 && $P prof100 --shard 0 --num-shards 2")
D3=$(sbatch --parsable $G -t 8:00:00 -J x18d3 -o $L/x18d3_%j.log --wrap "$E && $P fit3 --mods 6,7 && $P prof100 --shard 1 --num-shards 2")
FT=$(sbatch --parsable -d afterok:$D0:$D1:$D2:$D3 $G --mem 80G -t 4:00:00 -J x18fit -o $L/x18fit_%j.log --wrap "$E && $P fit")
J=(voc:0:2 voc:1:2 gvoc:0:2 gvoc:1:2 gcoco:0:2 gcoco:1:2); for k in 0 1 2 3 4 5; do J+=(coco:$k:6); done; for k in 0 1 2 3 4 5; do J+=(context:$k:6); done
printf '%s\n' "${J[@]}" > $L/tasks.txt
A=$(sbatch --parsable -d afterok:$FT --array=0-$((${#J[@]}-1))%4 $G -t 12:00:00 -J x18eval -o $L/x18eval_%A_%a.log runs/118_caption_fix_full/task.sh)
SC="D166_WORK=$WK D166_GUIDED=V0,R2 D166_CRF=V0,R2 D166_CRF_SEEDS=ours"
R=$(sbatch --parsable -d afterok:$A -p cpu -c 24 --mem 64G -t 12:00:00 -n 1 --chdir $PWD -J x18score -o $L/x18score_%j.log --wrap \
  "$E && for d in real:voc gen:voc gen:coco real:coco real:context; do $SC python scripts/jc_d166.py score --dom \${d%%:*} --set \${d##*:} --workers 24; done && $P report")
echo "dumps $D0 $D1 $D2 $D3  fit $FT  eval $A  score+report $R"
