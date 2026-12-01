#!/bin/zsh
# Parameter-matched plain MoE for the professor comparison: experts widened 384 -> 451 (2.52M params, same as GP_sub128).
n() { ps ax -o command | grep -c "^python3 subj_moe.py"; }
M="--d 128 --layers 2 --heads 4 --T 128 --steps 10000 --bs 16 --hid 451 --ffn moe --out runs/tiny10k_gpu.jsonl"
for cmd in \
  "python3 subj_moe.py $M --seed 0 --tag G_moe451_s0 > runs/G_moe451_s0.log 2>&1" \
  "python3 subj_moe.py $M --cl_embed lab8 --seed 0 --tag G_moe451L_s0 > runs/G_moe451L_s0.log 2>&1"; do
  while [ $(n) -ge 5 ]; do sleep 30; done
  zsh -c "$cmd" &
  sleep 45
done
wait
