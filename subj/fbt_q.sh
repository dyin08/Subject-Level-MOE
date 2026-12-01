#!/bin/zsh
# Full-size branch test from the 9000-step 8-expert MoE (3.3105): 3000 more steps either mixed, or as 8 subject branches x 375.
# Rival: the 9000-step 32-expert MoE continued for 3000 mixed steps.
w() { while [ $(ps ax -o command | grep -c "^python3 subj_moe.py") -ge 3 ]; do sleep 30; done }
A="--ffn moe --route token --bs 24 --lr 3e-4 --seed 0 --out runs/fbt.jsonl"
w; python3 subj_moe.py ${=A} --init ckpt/L_token_s0.pt --steps 3000 --tag FG_s0 > runs/FG_s0.log 2>&1
for i in 0 1 2 3 4 5 6 7; do w; python3 subj_moe.py ${=A} --init ckpt/L_token_s0.pt --steps 375 --train_subj $i --tag FBT_$i > runs/FBT_$i.log 2>&1; done
w; python3 subj_moe.py ${=A} --experts 32 --init ckpt/G_tok_s0.pt --steps 3000 --tag FG32_s0 > runs/FG32_s0.log 2>&1
