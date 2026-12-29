#!/bin/bash
# run 121 chain: smoke -> profile dumps (4 GPUs) -> half fits -> eval (4 GPUs) -> score + report (CPU)
set -eo pipefail
cd /home/shafa/sd-lora-attention-segmentation
E='source /home/shafa/sg_comp/tmp/r52/env.sh'; P='python scripts/jc_r121.py'; L=/home/shafa/sg_comp/tmp/r121; WK=/home/shafa/sg_comp/jc_r121
G="-p gpu --gres=gpu:1 -x neumann,renyi -c 8 --mem 60G -n 1 --chdir $PWD"
SM="export R121_WORK=/home/shafa/sg_comp/jc_r121_smoke && $P prof --src gvoc --limit 8 && $P prof --src gcoco --limit 8 && $P fit --smoke && $P eval --src gvoc --limit 3 && $P eval --src gcoco --limit 3 && D166_WORK=/home/shafa/sg_comp/jc_r121_smoke D166_GUIDED=R2 D166_CRF=none python scripts/jc_d166.py score --dom gen --set voc --workers 4"
S=$(sbatch --parsable $G -t 1:00:00 -J r121-smoke -o $L/smoke_%j.log --wrap "$E && $SM")
D=()
for t in gvoc:0 gvoc:1 gcoco:0 gcoco:1; do
  D+=($(sbatch --parsable -d afterok:$S $G -t 4:00:00 -J r121-prof-${t%%:*}${t##*:} -o $L/prof_%j.log --wrap "$E && $P prof --src ${t%%:*} --shard ${t##*:} --num-shards 2"))
done
FT=$(sbatch --parsable -d afterok:$(IFS=:; echo "${D[*]}") $G -t 2:00:00 -J r121-fit -o $L/fit_%j.log --wrap "$E && $P fit")
V=()
for t in gvoc:0 gvoc:1 gcoco:0 gcoco:1; do
  V+=($(sbatch --parsable -d afterok:$FT $G -t 6:00:00 -J r121-eval-${t%%:*}${t##*:} -o $L/eval_%j.log --wrap "$E && $P eval --src ${t%%:*} --shard ${t##*:} --num-shards 2"))
done
SC="D166_WORK=$WK D166_GUIDED=R2 D166_CRF=none"
R=$(sbatch --parsable -d afterok:$(IFS=:; echo "${V[*]}") -p cpu -c 24 --mem 64G -t 4:00:00 -n 1 --chdir $PWD -J r121-report -o $L/report_%j.log --wrap \
  "$E && $SC python scripts/jc_d166.py score --dom gen --set voc --workers 24 && $SC python scripts/jc_d166.py score --dom gen --set coco --workers 24 && $P report")
echo "smoke $S  prof ${D[*]}  fit $FT  eval ${V[*]}  report $R" | tee runs/121_half_split_gate/jobs.txt
