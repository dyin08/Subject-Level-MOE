#!/bin/zsh
# Phase 0+1: baselines, label-routed upper bound, unsupervised chunk vs token, shared base, light label nudge
C="--steps 3000 --bs 24 --out runs/phase1.jsonl"
{
for spec in "label:--route label" "token:--route token" "chunk64:--route chunk --chunk 64" \
            "chunk64_delta:--route chunk --chunk 64 --delta_rank 32" "chunk64_nudge:--route chunk --chunk 64 --nudge 0.1" \
            "dense:--ffn dense" "dense608:--ffn dense --hid 608" "token_delta:--route token --delta_rank 32" \
            "chunk32:--route chunk --chunk 32" "chunk128:--route chunk --chunk 128"; do
  tag=${spec%%:*}; a=${spec#*:}
  echo "python3 subj_moe.py $a --seed 0 --tag ${tag}_s0 --routes runs/${tag}_s0.npz --save ckpt/${tag}_s0.pt $C > runs/${tag}_s0.log 2>&1"
done
for spec in "token:--route token" "chunk64:--route chunk --chunk 64" \
            "chunk64_delta:--route chunk --chunk 64 --delta_rank 32" "chunk64_nudge:--route chunk --chunk 64 --nudge 0.1"; do
  tag=${spec%%:*}; a=${spec#*:}
  echo "python3 subj_moe.py $a --seed 1 --tag ${tag}_s1 --routes runs/${tag}_s1.npz --save ckpt/${tag}_s1.pt $C > runs/${tag}_s1.log 2>&1"
done
} | xargs -P 2 -I{} zsh -c '{}'
grep -h RESULT runs/*_s?.log
