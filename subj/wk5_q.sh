#!/bin/zsh
# Language data: confirm 16 shared + 9 private vs flat on fresh seeds 3 and 4 (layout was picked on seeds 0-2).
while pgrep -f "wk4_q.sh" > /dev/null; do sleep 60; done
export DATADIR=data_wiki
B="--subjects en,fr,es,de,it,pt,nl,sv --d 128 --layers 2 --heads 4 --T 128 --bs 16 --hid 384 --ffn moe --experts 88 --cl_embed lab8 --steps 10000 --out runs/wiki.jsonl"
for s in 3 4; do
python3 subj_moe.py ${=B} --seed $s --tag WK_flat_s$s > runs/WK_flat_s$s.log 2>&1 &
GSHARE=16 python3 subj_moe.py ${=B} --route group --n_clusters 8 --seed $s --tag WK_mix16_s$s > runs/WK_mix16_s$s.log 2>&1 &
wait
done
