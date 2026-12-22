#!/bin/bash
# Run 102 full chain (diagnostic): probe15 (any GPU, 2 shards) -> scan15; probefx (renyi, 2 shards) -> scanfx stage 1
# (2 shards) -> scanfx stage 2 (2 shards); then report (CPU).
set -eo pipefail
cd /home/shafa/sd-lora-attention-segmentation
T='source /home/shafa/sg_comp/tmp/r52/env.sh'; P='python scripts/jc_d102.py'; L=/home/shafa/sg_comp/tmp/r101
G="-p gpu --gres=gpu:1 -w renyi -c 4 --mem 96G -t 8:00:00 -n 1 --chdir $PWD"
GA="-p gpu --gres=gpu:1 --exclude neumann,euclid -c 4 --mem 64G -t 6:00:00 -n 1 --chdir $PWD"
C="-p cpu -c 8 --mem 64G -t 4:00:00 -n 1 --chdir $PWD"
sb() { local dep=$1 name=$2 res=$3; shift 3; sbatch --parsable $res ${dep:+-d afterok:$dep} -J $name -o $L/${name}_%j.log --wrap "$T && $*"; }
join() { local IFS=:; echo "$*"; }
A=(); for k in 0 1; do A+=($(sb "" d102_p15 "$GA" "$P probe15 --shard $k --num-shards 2")); done
S15=$(sb "$(join ${A[@]})" d102_scan15 "$GA" "$P scan15")
B=(); for k in 0 1; do B+=($(sb "" d102_pfx "$G" "$P probefx --shard $k --num-shards 2")); done
prev=$(join ${B[@]})
for s in 1 2; do
  S=(); for k in 0 1; do S+=($(sb "$prev" d102_scan$s "$G" "$P scanfx --stage $s --shard $k --num-shards 2")); done
  prev=$(join ${S[@]})
done
RP=$(sb "$S15:$prev" d102_report "$C" "$P report"); echo report $RP
