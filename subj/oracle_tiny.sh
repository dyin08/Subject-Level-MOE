#!/bin/zsh
# Oracle ceiling test, tiny model on CPU (d128, 2 layers, T128, 3000 steps x 16): can PERFECT subject knowledge
# make subject experts beat a matched MoE?
#   T_orc : gated hybrid (gen 8x256 + subject 8x128 chosen by TRUE subject label), lambda from general output, warm
#   T_sh  : same, random subject per document (shuffled control)
#   T_moe : per-token MoE 8x384  (identical params / per-token compute)
#   T_dn  : dense 384 (is the tiny model capacity-limited?)
export DEV=cpu OMP_NUM_THREADS=2
M="--d 128 --layers 2 --heads 4 --T 128 --steps 3000 --bs 16 --out runs/tiny.jsonl"
H="--ffn hybrid --lam_mode warm --lam_src gen --hid 256 --subj_hid 128"
{
for s in 0 1; do
echo "python3 subj_moe.py $H --subj label $M --seed $s --tag T_orc_s$s > runs/T_orc_s$s.log 2>&1"
echo "python3 subj_moe.py $H --subj doc --doc_route pfxsh8 $M --seed $s --tag T_sh_s$s > runs/T_sh_s$s.log 2>&1"
echo "python3 subj_moe.py --ffn moe --route token --hid 384 $M --seed $s --tag T_moe_s$s > runs/T_moe_s$s.log 2>&1"
done
echo "python3 subj_moe.py --ffn dense --hid 384 $M --seed 0 --tag T_dn_s0 > runs/T_dn_s0.log 2>&1"
} | xargs -P 3 -S 4096 -I{} zsh -c '{}'
grep -h RESULT runs/T_*.log | cut -c1-80
