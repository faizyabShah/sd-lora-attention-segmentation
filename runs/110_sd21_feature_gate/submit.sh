#!/bin/bash
# Run 110 full chain (runs/110_sd21_feature_gate/PLAN.md). afterok dependencies. GPU nodes erdos, wald, renyi (QOS: 4 GPUs).
set -eo pipefail
cd /home/shafa/sd-lora-attention-segmentation
T='source /home/shafa/sg_comp/tmp/r52/env.sh'; P='python scripts/jc_sd110.py'; L=/home/shafa/sg_comp/tmp/r110
G="-p gpu --gres=gpu:1 -c 4 --mem 96G -t 12:00:00 --exclude neumann,euclid -n 1 --chdir $PWD"
C="-p cpu -c 48 --mem 160G -t 11:30:00 -n 1 --chdir $PWD"
sb() { local dep=$1 name=$2 res=$3; shift 3; sbatch --parsable $res ${dep:+-d afterok:$dep} -J $name -o $L/${name}_%j.log --wrap "$T && $*"; }
join() { local IFS=:; echo "$*"; }
PR=(); for k in 0 1 2 3; do PR+=($(sb "" x10prof "$G" "$P prof --shard $k --num-shards 4")); done
FT=$(sb "$(join ${PR[@]})" x10fit "$C" "$P fit"); echo fit $FT
D=(); for k in 0 1 2 3; do D+=($(sb "$FT" x10dev "$G" "$P dev --shard $k --num-shards 4")); done
SEL=$(sb "$(join ${D[@]})" x10sel "$C" "$P score --workers 46 && $P select"); echo sel $SEL
SC=()
for e in voc:2 context:10 coco:5 gvoc:1 gcoco:2; do
  src=${e%%:*}; n=${e##*:}; E=()
  for ((k=0; k<n; k++)); do E+=($(sb "$SEL" x10eval_$src "$G" "$P eval --src $src --shard $k --num-shards $n")); done
  case $src in g*) dom=gen; set_=${src#g};; *) dom=real; set_=$src;; esac
  d=/home/shafa/sg_comp/jc_sd110/eval
  SC+=($(sb "$(join ${E[@]})" x10sc_$src "$C" "if [ -d $d/cap_${dom}_$set_ ]; then D166_WORK=$d D166_GUIDED=R2 D166_CRF= python scripts/jc_d166.py score --dom $dom --set $set_ --workers 46; fi"))
done
RP=$(sb "$(join ${SC[@]})" x10report "$C" "$P report"); echo report $RP
