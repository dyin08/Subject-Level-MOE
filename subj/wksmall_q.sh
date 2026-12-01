#!/bin/zsh
# Language data, capacity-starved: tiny model with only 24 experts. flat vs 8 shared + 2 private per language. Same parameters, label fed.
export DATADIR=data_wiki
B="--subjects en,fr,es,de,it,pt,nl,sv --d 128 --layers 2 --heads 4 --T 128 --bs 16 --hid 384 --ffn moe --experts 24 --cl_embed lab8 --steps 10000 --out runs/wiki.jsonl"
for s in 0 1; do
python3 subj_moe.py ${=B} --seed $s --tag WKS_flat_s$s > runs/WKS_flat_s$s.log 2>&1 &
GSHARE=8 python3 subj_moe.py ${=B} --route group --n_clusters 8 --seed $s --tag WKS_mix8_s$s > runs/WKS_mix8_s$s.log 2>&1 &
wait
done
