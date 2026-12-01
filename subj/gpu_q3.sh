#!/bin/zsh
# Sequential GPU queue: start the next full-size run only when fewer than 2 full-size runs are alive
# (CPU tiny runs carry "--d 128" and are not counted). Full-size runs use ~8 GB each; 3 at once swaps.
ngpu() { ps ax -o command | grep "^python3 subj_moe.py" | grep -v -- "--d 128" | wc -l; }
C="--steps 6000 --bs 24 --seed 0 --out runs/hyblong.jsonl"
H="--ffn hybrid --subj doc --subj_hid 256 --doc_route pfx8 --lam_mode warm"
for cmd in \
  "python3 subj_moe.py --out_subj token $C --tag O_tok_s0 > runs/O_tok_s0.log 2>&1" \
  "python3 subj_moe.py $H --lam_src h $C --tag H_warm_s0 > runs/H_warm_s0.log 2>&1" \
  "python3 subj_moe.py --out_subj cluster --doc_route pfxsh8 $C --tag O_sh_s0 > runs/O_sh_s0.log 2>&1"; do
  sleep 60; while [ $(ngpu) -ge 2 ]; do sleep 30; done
  zsh -c "$cmd" &
done
wait
