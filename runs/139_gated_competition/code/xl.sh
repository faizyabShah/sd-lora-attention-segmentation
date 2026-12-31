#!/bin/bash
# usage: sbatch ... xl.sh <script> <data> <outdir> <shard>
source /home/shafa/sg_comp/tmp/r52/env.sh && cd /home/shafa/sg_comp/tmp/cs && python $1 --data $2 --out /home/shafa/sg_comp/tmp/cs/$3 --shard $4
