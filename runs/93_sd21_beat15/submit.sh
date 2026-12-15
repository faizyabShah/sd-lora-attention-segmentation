#!/bin/bash
# Run 93 full chain (PLAN.md). afterok dependencies. GPU nodes erdos, wald, renyi (not neumann / euclid). QOS: 4 GPUs.
set -eo pipefail
cd /home/shafa/sd-lora-attention-segmentation
T='source /home/shafa/sg_comp/tmp/r52/env.sh'; P='python scripts/jc_sd93.py'; L=/home/shafa/sg_comp/tmp/r93
G="-p gpu --gres=gpu:1 -c 4 --mem 64G -t 11:30:00 --exclude neumann,euclid -n 1 --chdir $PWD"
C="-p cpu -c 48 --mem 128G -t 11:30:00 -n 1 --chdir $PWD"
sb() { local dep=$1 name=$2 res=$3; shift 3; sbatch --parsable $res ${dep:+-d afterok:$dep} -J $name -o $L/${name}_%j.log --wrap "$T && $*"; }
join() { local IFS=:; echo "$*"; }
SEL() { echo "$P score --bb $1 --stage $2 --workers 46 && $P select --bb $1 --stage $2"; }
IT=$(sb "" r93items "$C" "$P items"); echo items $IT
SC=()
for bb in sd21 sd15; do
  D=(); for t in 50 100 200; do for k in 0 1; do D+=($(sb "$IT" r93dev1_${bb}_$t "$G" "$P dev --bb $bb --stage 1 --t $t --shard $k --num-shards 2")); done; done
  PREV=$(sb "$(join ${D[@]})" r93sel1_$bb "$C" "$(SEL $bb 1)")
  PM=(); for k in 0 1; do PM+=($(sb "$PREV" r93pmean_$bb "$G" "$P pmean --bb $bb --shard $k --num-shards 2")); done
  for s in 2 3 4 5 6; do
    DEP=$PREV
    if [ $s -le 3 ]; then
      [ $s -eq 2 ] && DEP="$PREV:$(join ${PM[@]})"
      FT=(); for mods in 0,1,2 3,4,5 6,7,8 9,10; do FT+=($(sb "$DEP" r93fit${s}_$bb "$G" "$P fit --bb $bb --stage $s --mods $mods")); done
      DEP=$(join ${FT[@]})
    fi
    n=2; [ $s -eq 5 ] && n=3
    D=(); for ((k=0; k<n; k++)); do D+=($(sb "$DEP" r93dev${s}_$bb "$G" "$P dev --bb $bb --stage $s --shard $k --num-shards $n")); done
    PREV=$(sb "$(join ${D[@]})" r93sel${s}_$bb "$C" "$(SEL $bb $s)")
  done
  for spec in voc:2 context:10 coco:5 gvoc:1 gcoco:2; do
    src=${spec%%:*}; n=${spec##*:}; E=()
    for ((k=0; k<n; k++)); do E+=($(sb "$PREV" r93eval_${bb}_$src "$G" "$P eval --bb $bb --src $src --shard $k --num-shards $n")); done
    case $src in g*) dom=gen; set_=${src#g};; *) dom=real; set_=$src;; esac
    SC+=($(sb "$(join ${E[@]})" r93sc_${bb}_$src "$C" "D166_WORK=/home/shafa/sg_comp/jc_sd93/$bb/eval D166_GUIDED=R2 D166_CRF= python scripts/jc_d166.py score --dom $dom --set $set_ --workers 46"))
  done
done
RP=$(sb "$(join ${SC[@]})" r93report "$C" "$P report"); echo report $RP
