#!/bin/bash
# usage: r140_score_dev.sh <ds> <dir> [<ds> <dir> ...]
source /home/shafa/sg_comp/tmp/r52/env.sh; cd /home/shafa/sg_comp/tmp/cs
export ONLY=${ONLY:-cur,LcPg8,RP8,RPc,TP8,WP8}
while [ $# -ge 2 ]; do
  P=("RP8 isg:LcPg8 isg" "TP8 isg:LcPg8 isg" "WP8 isg:LcPg8 isg"); for k in ${ARMS:-LcPg8 RP8 RPc TP8 WP8}; do P+=("$k isg:cur isg"); done
  python xjs.py $1 xg140f/$2 "${P[@]}" 2>&1 | grep -v Warn | grep -E "images|isg|iSeg"
  [ -z "$NODIAG" ] && python xga140.py xg140f/$2 | head -10
  shift 2
done
