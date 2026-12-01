#!/bin/zsh
# Full-size branch test, controls + second seed.
A="--ffn moe --route token --bs 24 --seed 0 --out runs/fbt.jsonl"
FT="--lr 3e-4"
( # stream 1: quick controls, then seed 1
python3 subj_moe.py ${=A} ${=FT} --init ckpt/L_token_s0.pt --steps 375 --tag FM375_s0 > runs/FM375_s0.log 2>&1
python3 subj_moe.py ${=A} ${=FT} --cl_embed lab8 --init ckpt/L_token_s0.pt --steps 3000 --tag FGL_s0 > runs/FGL_s0.log 2>&1
B="--ffn moe --route token --bs 24 --seed 1 --out runs/fbt.jsonl"
python3 subj_moe.py ${=B} --steps 9000 --tag L_token_s1 --save ckpt/L_token_s1.pt > runs/L_token_s1.log 2>&1
python3 subj_moe.py ${=B} ${=FT} --init ckpt/L_token_s1.pt --steps 3000 --tag FG_s1 > runs/FG_s1.log 2>&1
for i in 0 1 2 3 4 5 6 7; do python3 subj_moe.py ${=B} ${=FT} --init ckpt/L_token_s1.pt --steps 375 --train_subj $i --tag FBT1_$i > runs/FBT1_$i.log 2>&1; done
) &
# stream 2: parameter-matched rival: flat 64 experts + label, same 9000 + 3000 schedule
python3 subj_moe.py ${=A} --experts 64 --cl_embed lab8 --steps 9000 --tag G64L_s0 --save ckpt/G64L_s0.pt > runs/G64L_s0.log 2>&1
python3 subj_moe.py ${=A} ${=FT} --experts 64 --cl_embed lab8 --init ckpt/G64L_s0.pt --steps 3000 --tag FG64L_s0 > runs/FG64L_s0.log 2>&1
wait
