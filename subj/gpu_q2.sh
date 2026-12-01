#!/bin/zsh
C="--steps 6000 --bs 24 --seed 0 --out runs/hyblong.jsonl"
H="--ffn hybrid --subj doc --subj_hid 256 --doc_route pfx8 --lam_mode warm"
{
echo "python3 subj_moe.py --out_subj cluster --doc_route pfx8 $C --tag O_cl_s0 --save ckpt/O_cl_s0.pt > runs/O_cl_s0.log 2>&1"
echo "while pgrep -f 'tag H_wgen_s[0]' >/dev/null; do sleep 20; done; python3 subj_moe.py --out_subj token $C --tag O_tok_s0 > runs/O_tok_s0.log 2>&1"
echo "python3 subj_moe.py $H --lam_src h $C --tag H_warm_s0 > runs/H_warm_s0.log 2>&1"
echo "python3 subj_moe.py --out_subj cluster --doc_route pfxsh8 $C --tag O_sh_s0 > runs/O_sh_s0.log 2>&1"
} | xargs -P 2 -S 4096 -I{} zsh -c '{}'
