#!/bin/zsh
# Gated subject experts (6000 steps, seed 0). Waits for hyb_long.sh to finish (2 runs at a time: memory).
#   H_warm   : hybrid (gen 8x512 + subject 8x256, pfx8), lambda from layer input h, forced on for 30% then learned
#   H_wgen   : same, lambda computed from the GENERAL EXPERT'S OUTPUT
#   O_cl     : plain per-token MoE + output-level subject expert (8x256, pfx8 cluster), gate reads the final state and
#              the main prediction's entropy; forced on 30%, then learned with a small cost for opening
#   O_tok    : same output module but per-token routed (identical params/compute)  -> fair control for O_cl
#   O_sh     : output module with random per-document clusters                     -> meaningless-subject control
C="--steps 6000 --bs 24 --seed 0 --out runs/hyblong.jsonl"
H="--ffn hybrid --subj doc --subj_hid 256 --doc_route pfx8 --lam_mode warm"
{
echo "python3 subj_moe.py $H --lam_src gen $C --tag H_wgen_s0 > runs/H_wgen_s0.log 2>&1"
echo "while pgrep -f 'tag H_tok768_s0' >/dev/null; do sleep 20; done; python3 subj_moe.py --out_subj cluster --doc_route pfx8 $C --tag O_cl_s0 --save ckpt/O_cl_s0.pt > runs/O_cl_s0.log 2>&1"
echo "python3 subj_moe.py --out_subj token $C --tag O_tok_s0 > runs/O_tok_s0.log 2>&1"
echo "python3 subj_moe.py $H --lam_src h $C --tag H_warm_s0 > runs/H_warm_s0.log 2>&1"
echo "python3 subj_moe.py --out_subj cluster --doc_route pfxsh8 $C --tag O_sh_s0 > runs/O_sh_s0.log 2>&1"
} | xargs -P 2 -S 4096 -I{} zsh -c '{}'
grep -h RESULT runs/H_*.log runs/O_*.log | cut -c1-90
