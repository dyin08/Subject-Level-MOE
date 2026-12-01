#!/bin/zsh
# Language data at full model size (4 layers, d256, 32 experts): flat vs 8 shared + 3 private per language. Same parameters, label fed.
while pgrep -f "wk5_q.sh" > /dev/null; do sleep 60; done
export DATADIR=data_wiki
B="--subjects en,fr,es,de,it,pt,nl,sv --layers 4 --d 256 --T 256 --bs 24 --hid 512 --ffn moe --experts 32 --cl_embed lab8 --steps 9000 --seed 0 --out runs/wiki.jsonl"
python3 subj_moe.py ${=B} --tag WKF_flat > runs/WKF_flat.log 2>&1 &
GSHARE=8 python3 subj_moe.py ${=B} --route group --n_clusters 8 --tag WKF_mix8 > runs/WKF_mix8.log 2>&1 &
wait
