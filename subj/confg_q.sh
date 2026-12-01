#!/bin/zsh
# Conflicting-subject data: 88 experts, subject label picks a group of 11, per-token router picks within the group.
# Same parameters, compute, information and schedule as the flat 88-expert + label MoE (X88L 4.555 / XG88L 4.476).
export CONFLICT=2000
A="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --hid 384 --ffn moe --experts 88 --route group --n_clusters 8 --doc_route lab8 --cl_embed lab8 --seed 0 --out runs/conf.jsonl"
python3 subj_moe.py ${=A} --steps 10000 --tag XGRP88_s0 --save ckpt/XGRP88_s0.pt > runs/XGRP88_s0.log 2>&1
python3 subj_moe.py ${=A} --lr 3e-4 --init ckpt/XGRP88_s0.pt --steps 3000 --tag XGGRP88_s0 > runs/XGGRP88_s0.log 2>&1
