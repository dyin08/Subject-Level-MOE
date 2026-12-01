#!/bin/zsh
# Conflicting-subject data (CONFLICT=2000): 8-expert + label MoE, 10,000 steps, then 3,000 mixed vs 8 subject branches x 375.
# Parameter-matched rival: flat 88-expert + label MoE on the same 10,000 + 3,000 schedule. All models see the label.
export CONFLICT=2000
A="--d 128 --layers 2 --heads 4 --T 128 --bs 16 --hid 384 --ffn moe --cl_embed lab8 --seed 0 --out runs/conf.jsonl"
( python3 subj_moe.py ${=A} --experts 88 --steps 10000 --tag X88L_s0 --save ckpt/X88L_s0.pt > runs/X88L_s0.log 2>&1
  python3 subj_moe.py ${=A} --experts 88 --lr 3e-4 --init ckpt/X88L_s0.pt --steps 3000 --tag XG88L_s0 > runs/XG88L_s0.log 2>&1 ) &
python3 subj_moe.py ${=A} --steps 10000 --tag X8L_s0 --save ckpt/X8L_s0.pt > runs/X8L_s0.log 2>&1
python3 subj_moe.py ${=A} --lr 3e-4 --init ckpt/X8L_s0.pt --steps 3000 --tag XG8L_s0 > runs/XG8L_s0.log 2>&1
for i in 0 1 2 3 4 5 6 7; do python3 subj_moe.py ${=A} --lr 3e-4 --init ckpt/X8L_s0.pt --steps 375 --train_subj $i --tag XB8_$i > runs/XB8_$i.log 2>&1; done
wait
