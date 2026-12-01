#!/bin/zsh
# Professor gate, tiny 10k-step setup, seed 0. Base = per-token MoE 8x384 (same as K_moe). Professor = 8 experts after the
# base, consulted on 20% of tokens by a hard gate that sees the base's final state, its uncertainty and the subject;
# gate trained on where the professor actually helped; professor trained on the gap (base prediction fixed).
#   P_sub128 / P_tok128 : professor width 128, chosen by TRUE subject / per-token router (fair control, same gate inputs)
#   P_sub512 / P_tok512 : professor width 512 (avg compute 0.2 x 512 ~ 102 units/token, about the 128-wide always-on cost)
# Starts each run only when fewer than 4 tiny runs are alive.
export DEV=cpu OMP_NUM_THREADS=2
ncpu() { ps ax -o command | grep "^python3 subj_moe.py" | grep -c -- "--d 128"; }
M="--d 128 --layers 2 --heads 4 --T 128 --steps 10000 --bs 16 --hid 384 --prof --budget 0.2 --seed 0 --out runs/tiny10k.jsonl"
for cmd in \
  "python3 subj_moe.py $M --out_subj cluster --doc_route lab8 --subj_hid 128 --tag P_sub128_s0 > runs/P_sub128_s0.log 2>&1" \
  "python3 subj_moe.py $M --out_subj token --subj_hid 128 --tag P_tok128_s0 > runs/P_tok128_s0.log 2>&1" \
  "python3 subj_moe.py $M --out_subj cluster --doc_route lab8 --subj_hid 512 --tag P_sub512_s0 > runs/P_sub512_s0.log 2>&1" \
  "python3 subj_moe.py $M --out_subj token --subj_hid 512 --tag P_tok512_s0 > runs/P_tok512_s0.log 2>&1" \
  "python3 subj_moe.py --ffn hybrid --lam_mode warm --lam_src gen --hid 256 --subj_hid 128 --subj label --gen_drop 0.25 --d 128 --layers 2 --heads 4 --T 128 --steps 10000 --bs 16 --out runs/tiny10k.jsonl --seed 0 --tag K_gd_s0 > runs/K_gd_s0.log 2>&1" \
  "python3 subj_moe.py --ffn hybrid --lam_mode warm --lam_src gen --hid 256 --subj_hid 128 --subj label --subj_first 0.25 --d 128 --layers 2 --heads 4 --T 128 --steps 10000 --bs 16 --out runs/tiny10k.jsonl --seed 0 --tag K_sf_s0 > runs/K_sf_s0.log 2>&1" \
  "python3 subj_moe.py --out_subj cluster --doc_route lab8 --out_boost --hid 384 --subj_hid 128 --d 128 --layers 2 --heads 4 --T 128 --steps 10000 --bs 16 --out runs/tiny10k.jsonl --seed 0 --tag K_ab_s0 > runs/K_ab_s0.log 2>&1" \
  "python3 subj_moe.py --out_subj token --out_boost --hid 384 --subj_hid 128 --d 128 --layers 2 --heads 4 --T 128 --steps 10000 --bs 16 --out runs/tiny10k.jsonl --seed 0 --tag K_abt_s0 > runs/K_abt_s0.log 2>&1" \
  "python3 subj_moe.py --ffn hybrid --lam_mode warm --lam_src gen --hid 256 --subj_hid 128 --subj label --d 128 --layers 2 --heads 4 --T 128 --steps 10000 --bs 16 --out runs/tiny10k.jsonl --seed 0 --tag K_orc_s0 > runs/K_orc_s0.log 2>&1"; do
  while [ $(ncpu) -ge 4 ]; do sleep 30; done
  zsh -c "$cmd" &
  sleep 90
done
wait
