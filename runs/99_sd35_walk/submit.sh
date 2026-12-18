#!/bin/bash
# Run 99 full chain (runs/99_sd35_walk/PLAN.md). afterok dependencies. GPU nodes erdos, wald, renyi.
set -eo pipefail
cd /home/shafa/sd-lora-attention-segmentation
T='source /home/shafa/sg_comp/tmp/r52/env.sh'; P='python scripts/jc_sd99.py'; L=/home/shafa/sg_comp/tmp/r99; mkdir -p $L
G=(-p gpu --gres=gpu:1 -c 4 --mem 80G -t 11:30:00 --exclude neumann,euclid -n 1 --chdir $PWD)
C=(-p cpu -c 24 --mem 96G -t 11:30:00 -n 1 --chdir $PWD)
sbg() { local dep=$1 name=$2; shift 2; sbatch --parsable "${G[@]}" ${dep:+-d afterok:$dep} -J $name -o $L/${name}_%j.log --wrap "$T && $*"; }
sbc() { local dep=$1 name=$2; shift 2; sbatch --parsable "${C[@]}" ${dep:+-d afterok:$dep} -J $name -o $L/${name}_%j.log --wrap "$T && $*"; }
join() { local IFS=:; echo "$*"; }
PREV=""
for s in 1 2; do
  n=$([ $s = 1 ] && echo 6 || echo 2)
  D=(); for ((k=0; k<n; k++)); do D+=($(sbg "$PREV" r99dev$s "$P dev --stage $s --shard $k --num-shards $n")); done
  PREV=$(sbc "$(join ${D[@]})" r99sel$s "$P score --stage $s --workers 24 && $P select --stage $s")
done
SC=()
for spec in voc:2 context:8 coco:4 gvoc:1 gcoco:2; do
  src=${spec%%:*}; n=${spec##*:}; E=()
  for ((k=0; k<n; k++)); do E+=($(sbg "$PREV" r99eval_$src "$P eval --src $src --shard $k --num-shards $n")); done
  case $src in g*) dom=gen; set_=${src#g};; *) dom=real; set_=$src;; esac
  SC+=($(sbc "$(join ${E[@]})" r99sc_$src "D166_WORK=/home/shafa/sg_comp/jc_sd99/eval D166_GUIDED=R2 D166_CRF= python scripts/jc_d166.py score --dom $dom --set $set_ --workers 24"))
done
RP=$(sbc "$(join ${SC[@]})" r99report "$P report"); echo report $RP
