#!/bin/bash
set -eo pipefail
cd /home/shafa/sd-lora-attention-segmentation
source /home/shafa/sg_comp/tmp/r52/env.sh
export D102_WORK=/home/shafa/sg_comp/jc_d102_smoke D102_OUT=runs/102_flux_gate_diag/smoke
P='python scripts/jc_d102.py'
$P probe15 --limit 3
$P probefx --limit 3
$P scanfx --stage 1 --limit 3
$P scanfx --stage 2 --limit 3
$P scan15
$P report --boot 20
