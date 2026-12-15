#!/bin/bash
# Run 94 full chain (runs/94_sd21_gatefix/PLAN.md). afterok dependencies. GPU nodes erdos, wald, renyi. QOS: 4 GPUs.
set -eo pipefail
cd /home/shafa/sd-lora-attention-segmentation
T='source /home/shafa/sg_comp/tmp/r52/env.sh'; P='python scripts/jc_sd94.py'; L=/home/shafa/sg_comp/tmp/r94
G="-p gpu --gres=gpu:1 -c 4 --mem 96G -t 11:30:00 --exclude neumann,euclid -n 1 --chdir $PWD"
C="-p cpu -c 48 --mem 128G -t 11:30:00 -n 1 --chdir $PWD"
sb() { local dep=$1 name=$2 res=$3; shift 3; sbatch --parsable $res ${dep:+-d afterok:$dep} -J $name -o $L/${name}_%j.log --wrap "$T && $*"; }
join() { local IFS=:; echo "$*"; }
SEL() { echo "$P score --bb $1 --stage $2 --workers 46 && $P select --bb $1 --stage $2"; }
IT=$(sb "" r94items "$C" "$P items"); echo items $IT
SC=()
for bb in sd21 sd15; do
  FT=(); for t in 50 100 200; do for mods in 0,1,2 3,4,5 6,7,8 9,10; do FT+=($(sb "" r94fit_${bb}_$t "$G" "$P fit --bb $bb --t $t --mods $mods")); done; done
  PREV="$IT:$(join ${FT[@]})"
  for s in 1 2; do
    D=(); for k in 0 1 2; do D+=($(sb "$PREV" r94dev${s}_$bb "$G" "$P dev --bb $bb --stage $s --shard $k --num-shards 3")); done
    PREV=$(sb "$(join ${D[@]})" r94sel${s}_$bb "$C" "$(SEL $bb $s)")
  done
  for spec in voc:2 context:10 coco:5 gvoc:1 gcoco:2; do
    src=${spec%%:*}; n=${spec##*:}; E=()
    for ((k=0; k<n; k++)); do E+=($(sb "$PREV" r94eval_${bb}_$src "$G" "$P eval --bb $bb --src $src --shard $k --num-shards $n")); done
    case $src in g*) dom=gen; set_=${src#g};; *) dom=real; set_=$src;; esac
    SC+=($(sb "$(join ${E[@]})" r94sc_${bb}_$src "$C" "D166_WORK=/home/shafa/sg_comp/jc_sd94/$bb/eval D166_GUIDED=R2 D166_CRF= python scripts/jc_d166.py score --dom $dom --set $set_ --workers 46"))
  done
done
RP=$(sb "$(join ${SC[@]})" r94report "$C" "$P report"); echo report $RP
