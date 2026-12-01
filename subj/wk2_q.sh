#!/bin/zsh
# Replicate the language result (flat vs mixed = 40 shared + 6 private per language) on seeds 1 and 2.
export DATADIR=data_wiki
B="--subjects en,fr,es,de,it,pt,nl,sv --d 128 --layers 2 --heads 4 --T 128 --bs 16 --hid 384 --ffn moe --experts 88 --cl_embed lab8 --steps 10000 --out runs/wiki.jsonl"
G="--route group --n_clusters 8"
for s in 1 2; do
python3 subj_moe.py ${=B} --seed $s --tag WK_flat_s$s > runs/WK_flat_s$s.log 2>&1 &
GSHARE=40 python3 subj_moe.py ${=B} ${=G} --seed $s --tag WK_mixed_s$s > runs/WK_mixed_s$s.log 2>&1 &
wait
done
