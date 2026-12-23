#!/bin/bash
# Run 104: smoke (MODE=smoke: 8 Flux items, own work dir) or full (fx 2 shards on renyi -> sd -> report).
set -eo pipefail
cd /home/shafa/sd-lora-attention-segmentation
T='source /home/shafa/sg_comp/tmp/r52/env.sh'; P='python scripts/jc_d104.py'; L=/home/shafa/sg_comp/tmp/r101
G="-p gpu --gres=gpu:1 -w renyi -c 4 --mem 96G -t 4:00:00 -n 1 --chdir $PWD"
C="-p cpu -c 4 --mem 32G -t 1:00:00 -n 1 --chdir $PWD"
sb() { local dep=$1 name=$2 res=$3; shift 3; sbatch --parsable $res ${dep:+-d afterok:$dep} -J $name -o $L/${name}_%j.log --wrap "$T && $*"; }
if [ "$MODE" = smoke ]; then
  E='export D104_WORK=/home/shafa/sg_comp/jc_d104_smoke D104_OUT=runs/104_flux_negatives/smoke'
  sb "" d104_smoke "$G" "$E && $P fx --limit 8 && $P sd && $P report"; exit
fi
F=(); for k in 0 1; do F+=($(sb "" d104_fx "$G" "$P fx --shard $k --num-shards 2")); done
S=$(sb "" d104_sd "$G" "$P sd")
sb "${F[0]}:${F[1]}:$S" d104_report "$C" "$P report"
