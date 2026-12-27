#!/bin/bash
# Run 109 full chain (runs/109_coherent_gate/PLAN.md). afterok dependencies. GPU nodes erdos, wald, renyi (QOS: 4 GPUs).
set -eo pipefail
cd /home/shafa/sd-lora-attention-segmentation
T='source /home/shafa/sg_comp/tmp/r52/env.sh'; P='python scripts/jc_x109.py'; L=/home/shafa/sg_comp/tmp/r109
G="-p gpu --gres=gpu:1 -c 4 --mem 96G -t 12:00:00 --exclude neumann,euclid -n 1 --chdir $PWD"
C="-p cpu -c 48 --mem 128G -t 11:30:00 -n 1 --chdir $PWD"
sb() { local dep=$1 name=$2 res=$3; shift 3; sbatch --parsable $res ${dep:+-d afterok:$dep} -J $name -o $L/${name}_%j.log --wrap "$T && $*"; }
join() { local IFS=:; echo "$*"; }
SC=()
for spec in sd21:3 sdxl:4 sd15:3; do
  bb=${spec%%:*}; nd=${spec##*:}
  D=(); for ((k=0; k<nd; k++)); do D+=($(sb "" x9dev_$bb "$G" "$P dev --bb $bb --shard $k --num-shards $nd")); done
  SEL=$(sb "$(join ${D[@]})" x9sel_$bb "$C" "$P score --bb $bb --workers 46 && $P select --bb $bb"); echo sel $bb $SEL
  for e in voc:2 context:10 coco:5 gvoc:1 gcoco:2; do
    src=${e%%:*}; n=${e##*:}; E=()
    for ((k=0; k<n; k++)); do E+=($(sb "$SEL" x9eval_${bb}_$src "$G" "$P eval --bb $bb --src $src --shard $k --num-shards $n")); done
    case $src in g*) dom=gen; set_=${src#g};; *) dom=real; set_=$src;; esac
    d=/home/shafa/sg_comp/jc_x109/$bb/eval
    SC+=($(sb "$(join ${E[@]})" x9sc_${bb}_$src "$C" "if [ -d $d/cap_${dom}_$set_ ]; then D166_WORK=$d D166_GUIDED=R2 D166_CRF= python scripts/jc_d166.py score --dom $dom --set $set_ --workers 46; fi"))
  done
done
RP=$(sb "$(join ${SC[@]})" x9report "$C" "$P report"); echo report $RP
