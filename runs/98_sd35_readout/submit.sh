#!/bin/bash
# Run 98 full chain (runs/98_sd35_readout/PLAN.md). afterok dependencies. GPU nodes erdos, wald, renyi.
set -eo pipefail
cd /home/shafa/sd-lora-attention-segmentation
T='source /home/shafa/sg_comp/tmp/r52/env.sh'; P='python scripts/jc_sd98.py'; L=/home/shafa/sg_comp/tmp/r98; mkdir -p $L
G=(-p gpu --gres=gpu:1 -c 4 --mem 80G -t 11:30:00 --exclude neumann,euclid -n 1 --chdir $PWD)
C=(-p cpu -c 12 --mem 64G -t 11:30:00 -n 1 --chdir $PWD)
sbg() { local dep=$1 name=$2; shift 2; sbatch --parsable "${G[@]}" ${dep:+-d afterok:$dep} -J $name -o $L/${name}_%j.log --wrap "$T && $*"; }
sbc() { local dep=$1 name=$2; shift 2; sbatch --parsable "${C[@]}" ${dep:+-d afterok:$dep} -J $name -o $L/${name}_%j.log --wrap "$T && $*"; }
join() { local IFS=:; echo "$*"; }
E0=$(sbg "" r98emb "$P emb && $P check")
D=(); for k in 0 1 2 3; do D+=($(sbg "$E0" r98dev "$P dev --stage 1 --shard $k --num-shards 4")); done
PREV=$(sbc "$(join ${D[@]})" r98sel "$P score --stage 1 --workers 12 && $P select --stage 1")
SC=()
for spec in voc:2 context:6 coco:4 gvoc:1 gcoco:2; do
  src=${spec%%:*}; n=${spec##*:}; E=()
  for ((k=0; k<n; k++)); do E+=($(sbg "$PREV" r98eval_$src "$P eval --src $src --shard $k --num-shards $n")); done
  case $src in g*) dom=gen; set_=${src#g};; *) dom=real; set_=$src;; esac
  SC+=($(sbc "$(join ${E[@]})" r98sc_$src "D166_WORK=/home/shafa/sg_comp/jc_sd98/eval D166_GUIDED=R2 D166_CRF= python scripts/jc_d166.py score --dom $dom --set $set_ --workers 12"))
done
RP=$(sbc "$(join ${SC[@]})" r98report "$P report"); echo report $RP
