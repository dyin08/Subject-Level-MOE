#!/bin/zsh
# Hierarchical subject routing at 9000 steps, 32 experts (same params & active compute as flat 32-expert per-token MoE):
#   G_grp  : document-memory cluster (pfx8) picks a group of 4 experts, token router picks within it
#   G_grpsh: same with a random cluster per document (control)
#   G_tok  : flat per-token over 32 experts;  G_tokE: flat + cluster id as input embedding (info-matched)
C="--steps 9000 --bs 24 --experts 32"
{
echo "python3 subj_moe.py --route group --n_clusters 8 --doc_route pfx8 $C --seed 0 --tag G_grp_s0 --save ckpt/G_grp_s0.pt --out runs/long.jsonl > runs/G_grp_s0.log 2>&1"
echo "python3 subj_moe.py --route token $C --seed 0 --tag G_tok_s0 --save ckpt/G_tok_s0.pt --out runs/long.jsonl > runs/G_tok_s0.log 2>&1"
echo "python3 subj_moe.py --route group --n_clusters 8 --doc_route pfxsh8 $C --seed 0 --tag G_grpsh_s0 --out runs/long.jsonl > runs/G_grpsh_s0.log 2>&1"
echo "python3 subj_moe.py --route token --cl_embed pfx8 $C --seed 0 --tag G_tokE_s0 --out runs/long.jsonl > runs/G_tokE_s0.log 2>&1"
} | xargs -P 2 -S 4096 -I{} zsh -c '{}'
grep -h RESULT runs/G_*.log | cut -c1-90
