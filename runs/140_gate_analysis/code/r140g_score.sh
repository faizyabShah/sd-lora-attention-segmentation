#!/bin/bash
# usage: r140_score_dev.sh <ds> <dir> [<ds> <dir> ...]
source /home/shafa/sg_comp/tmp/r52/env.sh; cd /home/shafa/sg_comp/tmp/cs
export ONLY=${ONLY:-cur,LcPg8,WP8,B8,WPB8,WP25B8}
while [ $# -ge 2 ]; do
  P=("WP8 isg:LcPg8 isg" "B8 isg:LcPg8 isg" "WPB8 isg:LcPg8 isg" "WP25B8 isg:LcPg8 isg"); for k in ${ARMS:-LcPg8 WP8 B8 WPB8 WP25B8}; do P+=("$k isg:cur isg"); done
  python xjs.py $1 xg140g/$2 "${P[@]}" 2>&1 | grep -v Warn | grep -E "images|isg|iSeg"
  [ -z "$NODIAG" ] && python xga140.py xg140g/$2 | head -10
  shift 2
done
