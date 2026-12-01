#!/bin/zsh
# True random-group control on conflicting data: the label embedding still carries the subject, but the group of 11 experts
# is picked by a random per-document id (label = subject*8 + random id, group = label % 8).
export CONFLICT=2000 GRPMOD=1
A="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --hid 384 --ffn moe --experts 88 --cl_embed labrnd --route group --n_clusters 8 --steps 10000 --out runs/conf.jsonl"
for s in 0 1; do python3 subj_moe.py ${=A} --seed $s --tag XRG88_s$s > runs/XRG88_s$s.log 2>&1 & done; wait
