#!/bin/zsh
# Language data: how many experts should be shared? 88 experts, same parameters: 64 shared + 3 private, 16 shared + 9 private.
while pgrep -f master_q.sh > /dev/null; do sleep 60; done
export DATADIR=data_wiki
B="--subjects en,fr,es,de,it,pt,nl,sv --d 128 --layers 2 --heads 4 --T 128 --bs 16 --hid 384 --ffn moe --experts 88 --cl_embed lab8 --steps 10000 --out runs/wiki.jsonl --route group --n_clusters 8"
for s in 0 1 2; do
GSHARE=64 python3 subj_moe.py ${=B} --seed $s --tag WK_mix64_s$s > runs/WK_mix64_s$s.log 2>&1 &
GSHARE=16 python3 subj_moe.py ${=B} --seed $s --tag WK_mix16_s$s > runs/WK_mix16_s$s.log 2>&1 &
wait
done
