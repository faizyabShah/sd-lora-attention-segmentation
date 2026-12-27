#!/bin/bash
# Run 113 full chain: eval as a job array throttled to 2 GPUs (owner: "on some gpus"), then scoring and report.
set -eo pipefail
cd /home/shafa/sd-lora-attention-segmentation
T='source /home/shafa/sg_comp/tmp/r52/env.sh'; P='python scripts/jc_sd113.py'; L=/home/shafa/sg_comp/tmp/r113; WK=/home/shafa/sg_comp/jc_sd113
J=(voc:0:2 voc:1:2); for k in $(seq 0 9); do J+=(context:$k:10); done; for k in 0 1 2 3 4; do J+=(coco:$k:5); done; J+=(gvoc:0:1 gcoco:0:2 gcoco:1:2)
printf '%s\n' "${J[@]}" > $L/tasks.txt
A=$(sbatch --parsable --array=0-$((${#J[@]}-1))%2 -p gpu --gres=gpu:1 -c 4 --mem 40G -t 12:00:00 --exclude neumann,euclid -n 1 --chdir $PWD -J x13eval \
  -o $L/x13eval_%A_%a.log --wrap "$T && IFS=: read s k n < <(sed -n \"\$((SLURM_ARRAY_TASK_ID+1))p\" $L/tasks.txt) && $P eval --src \$s --shard \$k --num-shards \$n")
echo eval array $A
SC="D166_WORK=$WK/eval D166_GUIDED=R2 D166_CRF="
R=$(sbatch --parsable -d afterok:$A -p cpu -c 32 --mem 96G -t 11:00:00 -n 1 --chdir $PWD -J x13score -o $L/x13score_%j.log --wrap \
  "$T && for d in real:voc real:context real:coco gen:voc gen:coco; do $SC python scripts/jc_d166.py score --dom \${d%%:*} --set \${d##*:} --workers 30; done && $P report")
echo score+report $R
