#!/bin/zsh
# Hybrid runs, FAIR comparisons first (same inference compute as per-token routing):
#   hyb_self : subject = cluster of the model's own embeddings over the previous chunk (free)
#   hyb_km   : subject = tf-idf cluster of the previous chunk (near free)
#   hyb_tok, hyb_randchunk : controls (second seeds)
# then reference-only runs: hyb_cl (needs a second small model), hyb_doc / hyb_label (oracles: whole document/label)
while pgrep -f -- "--ffn hybrid" >/dev/null; do sleep 30; done
H="--ffn hybrid --hid 256 --subj_hid 256 --steps 3000 --bs 24 --xm_out runs/xm.jsonl"
CL="--subj cluster --cl_ctx prev --cl_file"
{
for spec in "hyb_self:--subj self" "hyb_km:$CL kmeans" "hyb_self@1:--subj self" \
            "hyb_km@1:$CL kmeans" "hyb_tok@1:--subj token" "hyb_randchunk@1:--subj randchunk" \
            "hyb_cl@1:$CL hid8_L3" "hyb_doc:--subj doc --doc_route mini8" "hyb_label:--subj label"; do
  tag=${spec%%:*}; a=${spec#*:}; seed=0; [[ $tag == *@1 ]] && { seed=1; tag=${tag%@1}; }
  echo "python3 subj_moe.py $H $a --seed $seed --tag ${tag}_s$seed --save ckpt/${tag}_s$seed.pt --out runs/hybrid.jsonl > runs/${tag}_s$seed.log 2>&1"
done
} | xargs -P 3 -I{} zsh -c '{}'
grep -h RESULT runs/hyb_*_s?.log | cut -c1-110
