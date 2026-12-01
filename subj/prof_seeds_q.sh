#!/bin/zsh
# Replicate the professor result (seed 0: subject 3.990 vs per-token 4.015). Starts a run only when fewer than 5 are alive.
#   GP_tokL128: per-token professor on a base that ALSO gets the true label as input (fully info-matched control)
n() { ps ax -o command | grep -c "^python3 subj_moe.py"; }
M="--d 128 --layers 2 --heads 4 --T 128 --steps 10000 --bs 16 --hid 384 --prof --budget 0.2 --subj_hid 128 --out runs/tiny10k_gpu.jsonl"
for cmd in \
  "python3 subj_moe.py $M --out_subj cluster --doc_route lab8 --seed 1 --tag GP_sub128_s1 > runs/GP_sub128_s1.log 2>&1" \
  "python3 subj_moe.py $M --out_subj token --seed 1 --tag GP_tok128_s1 > runs/GP_tok128_s1.log 2>&1" \
  "python3 subj_moe.py $M --out_subj token --cl_embed lab8 --seed 0 --tag GP_tokL128_s0 > runs/GP_tokL128_s0.log 2>&1" \
  "python3 subj_moe.py $M --out_subj cluster --doc_route lab8 --seed 2 --tag GP_sub128_s2 > runs/GP_sub128_s2.log 2>&1" \
  "python3 subj_moe.py $M --out_subj token --seed 2 --tag GP_tok128_s2 > runs/GP_tok128_s2.log 2>&1" \
  "python3 subj_moe.py $M --out_subj token --cl_embed lab8 --seed 1 --tag GP_tokL128_s1 > runs/GP_tokL128_s1.log 2>&1"; do
  while [ $(n) -ge 5 ]; do sleep 30; done
  zsh -c "$cmd" &
  sleep 60
done
wait
