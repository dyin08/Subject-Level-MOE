#!/bin/zsh
# "just add experts" control for the professor: flat 10-expert MoE + label (2.65M params, more than the professor's 2.52M)
M="--d 128 --layers 2 --heads 4 --T 128 --steps 10000 --bs 16 --hid 384 --ffn moe --out runs/tiny10k_gpu.jsonl"
for c in "--experts 10 --cl_embed lab8 --seed 0 --tag F10L_s0" "--experts 10 --cl_embed lab8 --seed 1 --tag F10L_s1" "--seed 1 --tag G_moe_s1"; do
  while [ $(ps ax -o command | grep -c "^python3 subj_moe.py") -ge 4 ]; do sleep 30; done
  t=${c##* }; python3 subj_moe.py ${=M} ${=c} > runs/$t.log 2>&1 &
  sleep 60
done; wait
