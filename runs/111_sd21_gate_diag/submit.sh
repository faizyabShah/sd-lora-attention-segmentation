#!/bin/bash
set -eo pipefail
cd /home/shafa/sd-lora-attention-segmentation
T='source /home/shafa/sg_comp/tmp/r52/env.sh'; P='python scripts/jc_sd111.py'; L=/home/shafa/sg_comp/tmp/r111
G="-p gpu --gres=gpu:1 -c 4 --mem 96G -t 12:00:00 --exclude neumann,euclid -n 1 --chdir $PWD"
C="-p cpu -c 48 --mem 128G -t 6:00:00 -n 1 --chdir $PWD"
sb() { local dep=$1 name=$2 res=$3; shift 3; sbatch --parsable $res ${dep:+-d afterok:$dep} -J $name -o $L/${name}_%j.log --wrap "$T && $*"; }
join() { local IFS=:; echo "$*"; }
SC=()
for bb in sd21 sd15; do
  D=(); for k in 0 1; do D+=($(sb "" x11dev_$bb "$G" "$P dev --bb $bb --shard $k --num-shards 2")); done
  SC+=($(sb "$(join ${D[@]})" x11sc_$bb "$C" "$P score --bb $bb --workers 46"))
done
RP=$(sb "$(join ${SC[@]})" x11report "$C" "$P report"); echo report $RP
