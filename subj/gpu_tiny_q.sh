#!/bin/zsh
# Professor + remaining tiny methods on the GPU (same device as G_moe / G_moeL baselines). 3 at a time.
while pgrep -f "branch_early_gpu[.]sh" >/dev/null; do sleep 20; done
M="--d 128 --layers 2 --heads 4 --T 128 --steps 10000 --bs 16 --seed 0 --out runs/tiny10k_gpu.jsonl"
P="--hid 384 --prof --budget 0.2"
H="--ffn hybrid --lam_mode warm --lam_src gen --hid 256 --subj_hid 128 --subj label"
B="--out_boost --hid 384 --subj_hid 128"
{
echo "python3 subj_moe.py $M $P --out_subj cluster --doc_route lab8 --subj_hid 128 --tag GP_sub128_s0 > runs/GP_sub128_s0.log 2>&1"
echo "python3 subj_moe.py $M $P --out_subj token --subj_hid 128 --tag GP_tok128_s0 > runs/GP_tok128_s0.log 2>&1"
echo "python3 subj_moe.py $M $P --out_subj cluster --doc_route lab8 --subj_hid 512 --tag GP_sub512_s0 > runs/GP_sub512_s0.log 2>&1"
echo "python3 subj_moe.py $M $P --out_subj token --subj_hid 512 --tag GP_tok512_s0 > runs/GP_tok512_s0.log 2>&1"
echo "python3 subj_moe.py $M $H --gen_drop 0.25 --tag G_gd_s0 > runs/G_gd_s0.log 2>&1"
echo "python3 subj_moe.py $M $H --subj_first 0.25 --tag G_sf_s0 > runs/G_sf_s0.log 2>&1"
echo "python3 subj_moe.py $M --out_subj cluster --doc_route lab8 $B --tag G_ab_s0 > runs/G_ab_s0.log 2>&1"
echo "python3 subj_moe.py $M --out_subj token $B --tag G_abt_s0 > runs/G_abt_s0.log 2>&1"
echo "python3 subj_moe.py $M $H --tag G_orc_s0 > runs/G_orc_s0.log 2>&1"
} | xargs -P 3 -S 4096 -I{} zsh -c '{}'
