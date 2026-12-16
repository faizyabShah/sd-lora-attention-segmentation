#!/bin/bash
# Run 96 full chain (runs/96_sd35_b9/PLAN.md). afterok dependencies. GPU nodes erdos, wald, renyi. QOS: 4 GPUs.
set -eo pipefail
cd /home/shafa/sd-lora-attention-segmentation
T='source /home/shafa/sg_comp/tmp/r52/env.sh'; P='python scripts/jc_sd96.py'; L=/home/shafa/sg_comp/tmp/r96
G="-p gpu --gres=gpu:1 -c 4 --mem 80G -t 11:30:00 --exclude neumann,euclid -n 1 --chdir $PWD"
C="-p cpu -c 48 --mem 128G -t 11:30:00 -n 1 --chdir $PWD"
sb() { local dep=$1 name=$2 res=$3; shift 3; sbatch --parsable $res ${dep:+-d afterok:$dep} -J $name -o $L/${name}_%j.log --wrap "$T && $*"; }
join() { local IFS=:; echo "$*"; }
SEL() { echo "$P score --stage $1 --workers 46 && $P select --stage $1"; }
PREV=$(sb "" r96emb "$G" "$P emb")
for s in 1 2; do
  n=4
  D=(); for ((k=0; k<n; k++)); do D+=($(sb "$PREV" r96dev$s "$G" "$P dev --stage $s --shard $k --num-shards $n")); done
  PREV=$(sb "$(join ${D[@]})" r96sel$s "$C" "$(SEL $s)")
done
PR=(); for k in 0 1 2 3; do PR+=($(sb "$PREV" r96prof "$G" "$P prof --shard $k --num-shards 4")); done
FT=(); for bl in 1,4,7,10 13,16,19,22; do FT+=($(sb "$(join ${PR[@]})" r96fit "$G" "$P fit --blocks $bl")); done
PREV=$(join ${FT[@]})
for s in 3 4; do
  D=(); for k in 0 1 2; do D+=($(sb "$PREV" r96dev$s "$G" "$P dev --stage $s --shard $k --num-shards 3")); done
  PREV=$(sb "$(join ${D[@]})" r96sel$s "$C" "$(SEL $s)")
done
SC=()
for spec in voc:2 context:10 coco:5 gvoc:1 gcoco:2; do
  src=${spec%%:*}; n=${spec##*:}; E=()
  for ((k=0; k<n; k++)); do E+=($(sb "$PREV" r96eval_$src "$G" "$P eval --src $src --shard $k --num-shards $n")); done
  case $src in g*) dom=gen; set_=${src#g};; *) dom=real; set_=$src;; esac
  SC+=($(sb "$(join ${E[@]})" r96sc_$src "$C" "D166_WORK=/home/shafa/sg_comp/jc_sd96/eval D166_GUIDED=R2 D166_CRF= python scripts/jc_d166.py score --dom $dom --set $set_ --workers 46"))
done
RP=$(sb "$(join ${SC[@]})" r96report "$C" "$P report"); echo report $RP
