#!/bin/zsh
# 2 runs at a time (3 x ~8 GB of GPU memory made the Mac swap). Waits for the current pfxd_s0 / pfxe_s0 pair.
#   film_pfx   : TWEAK 3, full-width per-token MoE (512) + per-cluster scale/shift of hidden units, document-memory clusters
#   pfxdsh     : tweak 2 with a random cluster per document (meaningless control)
#   pfxd/pfxe  : seed 1 of tweak 2 (doc memory) and of the info-matched control
#   film_pfxsh : tweak 3 with random per-document clusters (meaningless control)
while pgrep -f "tag pfxd_s0|tag pfxe_s0" >/dev/null; do sleep 20; done
C="--steps 3000 --bs 24"
D="--ffn delta --hid 488 --subj doc --xm_out runs/xm.jsonl"
FL="--ffn film --hid 512 --subj doc --xm_out runs/xm.jsonl"
{
echo "python3 subj_moe.py $FL --doc_route pfx8 $C --seed 0 --tag film_pfx_s0 --save ckpt/film_pfx_s0.pt --out runs/pfx.jsonl > runs/film_pfx_s0.log 2>&1"
echo "python3 subj_moe.py $D --doc_route pfxsh8 $C --seed 0 --tag pfxdsh_s0 --save ckpt/pfxdsh_s0.pt --out runs/pfx.jsonl > runs/pfxdsh_s0.log 2>&1"
echo "python3 subj_moe.py $FL --doc_route pfxsh8 $C --seed 0 --tag film_pfxsh_s0 --save ckpt/film_pfxsh_s0.pt --out runs/pfx.jsonl > runs/film_pfxsh_s0.log 2>&1"
echo "python3 subj_moe.py --ffn moe --route token --cl_embed pfx8 $C --seed 1 --tag pfxe_s1 --save ckpt/pfxe_s1.pt --out runs/pfx.jsonl > runs/pfxe_s1.log 2>&1"
echo "python3 subj_moe.py $FL --doc_route pfx8 $C --seed 1 --tag film_pfx_s1 --save ckpt/film_pfx_s1.pt --out runs/pfx.jsonl > runs/film_pfx_s1.log 2>&1"
echo "python3 subj_moe.py $D --doc_route pfx8 $C --seed 1 --tag pfxd_s1 --save ckpt/pfxd_s1.pt --out runs/pfx.jsonl > runs/pfxd_s1.log 2>&1"
} | xargs -P 2 -S 4096 -I{} zsh -c '{}'
grep -h RESULT runs/pfx*_s?.log runs/film_*_s?.log | cut -c1-90
