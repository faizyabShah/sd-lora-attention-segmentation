#!/bin/bash
# Run 92 full chain (PLAN.md). Dependencies via afterok. GPU nodes erdos, wald, renyi (not neumann).
set -eo pipefail
cd /home/shafa/sd-lora-attention-segmentation
T='source /home/shafa/sg_comp/tmp/r52/env.sh'; P='python scripts/jc_sd92.py'; L=/home/shafa/sg_comp/tmp/r92
G="-p gpu --gres=gpu:1 -c 4 --mem 64G -t 1-00:00:00 --exclude neumann,euclid -n 1 --chdir $PWD"
C="-p cpu -c 16 --mem 64G -t 1-00:00:00 -n 1 --chdir $PWD"
sb() { local dep=$1 name=$2 res=$3; shift 3; sbatch --parsable $res ${dep:+-d afterok:$dep} -J $name -o $L/${name}_%j.log --wrap "$T && $*"; }
join() { local IFS=:; echo "$*"; }
IT=$(sb "" r92items "$C" "$P items"); echo items $IT
for bb in sd21 sd15; do
  DEV1=()
  for t in 50 100 200; do
    PR=(); for k in 0 1; do PR+=($(sb "" r92prof_${bb}_$t "$G" "$P prof --bb $bb --t $t --shard $k --num-shards 2")); done
    FT=$(sb "$(join ${PR[@]})" r92fit_${bb}_$t "$G" "$P fit --bb $bb --t $t --cfgs base")
    for k in 0 1; do DEV1+=($(sb "$FT:$IT" r92dev1_${bb}_$t "$G" "$P dev --bb $bb --stage 1 --t $t --shard $k --num-shards 2")); done
    ALLPROF+=(${PR[@]})
  done
  S1=$(sb "$(join ${DEV1[@]})" r92sel1_$bb "$C" "$P score --bb $bb --stage 1 && $P select --bb $bb --stage 1")
  FA=$(sb "$S1:$(join ${ALLPROF[@]})" r92fitall_$bb "$G" "$P fit --bb $bb --cfgs all")
  PREV=$FA
  for s in 2 3; do
    D=(); for k in 0 1; do D+=($(sb "$PREV" r92dev${s}_$bb "$G" "$P dev --bb $bb --stage $s --shard $k --num-shards 2")); done
    PREV=$(sb "$(join ${D[@]})" r92sel${s}_$bb "$C" "$P score --bb $bb --stage $s && $P select --bb $bb --stage $s")
  done
  for spec in voc:1 context:6 coco:3 gvoc:1 gcoco:1; do
    src=${spec%%:*}; n=${spec##*:}; E=()
    for ((k=0; k<n; k++)); do E+=($(sb "$PREV" r92eval_${bb}_$src "$G" "$P eval --bb $bb --src $src --shard $k --num-shards $n")); done
    case $src in g*) dom=gen; set_=${src#g};; *) dom=real; set_=$src;; esac
    SC+=($(sb "$(join ${E[@]})" r92sc_${bb}_$src "$C" "D166_WORK=/home/shafa/sg_comp/jc_sd92/$bb/eval D166_GUIDED=R2 D166_CRF= python scripts/jc_d166.py score --dom $dom --set $set_ --workers 16"))
  done
  ALLPROF=()
done
RP=$(sb "$(join ${SC[@]})" r92report "$C" "$P report"); echo report $RP
