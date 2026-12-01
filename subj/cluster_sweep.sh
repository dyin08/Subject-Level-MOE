#!/bin/zsh
# c-BTM-style cluster routing vs random-cluster controls (same budget as phase1)
C="--steps 3000 --bs 24 --out runs/cluster.jsonl"
{
for spec in "cl_km_prev:--route cluster --cl_ctx prev" "cl_km_prefix:--route cluster --cl_ctx prefix" \
            "cl_km_window:--route cluster --cl_ctx window" "cl_rc_prev:--route cluster --cl_file randcent --cl_ctx prev" \
            "randchunk:--route randchunk" "randseq:--route randseq" \
            "cl_km_prev@1:--route cluster --cl_ctx prev" "randchunk@1:--route randchunk"; do
  tag=${spec%%:*}; a=${spec#*:}; seed=0; [[ $tag == *@1 ]] && { seed=1; tag=${tag%@1}; }
  echo "python3 subj_moe.py $a --seed $seed --tag ${tag}_s$seed --routes runs/${tag}_s$seed.npz --save ckpt/${tag}_s$seed.pt $C > runs/${tag}_s$seed.log 2>&1"
done
} | xargs -P 3 -I{} zsh -c '{}'
grep -h RESULT runs/cl_*.log runs/rand*.log
