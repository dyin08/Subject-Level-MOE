#!/bin/zsh
# Document-memory clusters (cluster of the whole document so far, incl. text before the window; causal, ~free):
#   pfxd   : tweak 2 (per-token MoE 488 + per-cluster rank-16 adjustment), cluster = document memory
#   pfxe   : INFO-MATCHED CONTROL: per-token MoE 512 + the same cluster id as an input embedding
#   pfxdsh : tweak 2 with a random cluster per document (consistent, meaningless)
C="--steps 3000 --bs 24"
D="--ffn delta --hid 488 --subj doc --xm_out runs/xm.jsonl"
{
for seed in 0 1; do
  echo "python3 subj_moe.py $D --doc_route pfx8 $C --seed $seed --tag pfxd_s$seed --save ckpt/pfxd_s$seed.pt --out runs/pfx.jsonl > runs/pfxd_s$seed.log 2>&1"
  echo "python3 subj_moe.py --ffn moe --route token --cl_embed pfx8 $C --seed $seed --tag pfxe_s$seed --save ckpt/pfxe_s$seed.pt --out runs/pfx.jsonl > runs/pfxe_s$seed.log 2>&1"
  echo "python3 subj_moe.py $D --doc_route pfxsh8 $C --seed $seed --tag pfxdsh_s$seed --save ckpt/pfxdsh_s$seed.pt --out runs/pfx.jsonl > runs/pfxdsh_s$seed.log 2>&1"
done
} | xargs -P 3 -S 4096 -I{} zsh -c '{}'
grep -h RESULT runs/pfx*_s?.log | cut -c1-90
