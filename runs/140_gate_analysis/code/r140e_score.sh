#!/bin/bash
# usage: r140_score_dev.sh <ds> <dir> [<ds> <dir> ...]
source /home/shafa/sg_comp/tmp/r52/env.sh; cd /home/shafa/sg_comp/tmp/cs
export ONLY=${ONLY:-cur,Lcg2,Lcg3,LcPg2,LcPg4,LcPg8}
while [ $# -ge 2 ]; do
  P=(); for k in ${ARMS:-Lcg2 Lcg3 LcPg2 LcPg4 LcPg8}; do P+=("$k isg:cur isg"); done
  python xjs.py $1 xg140e/$2 "${P[@]}" 2>&1 | grep -v Warn | grep -E "images|isg|iSeg"
  [ -z "$NODIAG" ] && python xga140.py xg140e/$2 | head -10
  shift 2
done
