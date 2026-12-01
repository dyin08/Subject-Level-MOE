#!/bin/zsh
# Hybrid general + subject experts, trained jointly from scratch. Compute- and parameter-matched to token routing
# (8 x 512 experts): 8 general x 256 (per-token router) + 8 subject x 256, one of each per token, y = G + lambda*S.
# Cluster routing first (subject expert = cluster of the previous 64-token chunk, causal):
#   hyb_cl        : hidden-state clusters (hid8_L3)          hyb_km   : tf-idf clusters
#   hyb_hidrc     : hidden-state random centres (weak meaning)   hyb_randchunk : random per chunk (no meaning)
#   hyb_tok       : subject bank has its own per-token router (two generic banks)
# then document-level oracles: hyb_doc (MiniLM doc cluster), hyb_docsh (shuffled doc cluster), hyb_label (true subject)
while pgrep -f doc_sweep.sh >/dev/null; do sleep 30; done
H="--ffn hybrid --hid 256 --subj_hid 256 --steps 3000 --bs 24 --xm_out runs/xm.jsonl"
CL="--subj cluster --cl_ctx prev --cl_file"
{
for spec in "hyb_cl:$CL hid8_L3" "hyb_tok:--subj token" "hyb_randchunk:--subj randchunk" \
            "hyb_cl@1:$CL hid8_L3" "hyb_tok@1:--subj token" "hyb_randchunk@1:--subj randchunk" \
            "hyb_km:$CL kmeans" "hyb_hidrc:$CL hidrc8_L3" "hyb_doc:--subj doc --doc_route mini8" \
            "hyb_docsh:--subj doc --doc_route minish8" "hyb_label:--subj label" "hyb_doc@1:--subj doc --doc_route mini8"; do
  tag=${spec%%:*}; a=${spec#*:}; seed=0; [[ $tag == *@1 ]] && { seed=1; tag=${tag%@1}; }
  echo "python3 subj_moe.py $H $a --seed $seed --tag ${tag}_s$seed --save ckpt/${tag}_s$seed.pt --out runs/hybrid.jsonl > runs/${tag}_s$seed.log 2>&1"
done
} | xargs -P 3 -I{} zsh -c '{}'
grep -h RESULT runs/hyb_*_s?.log | cut -c1-110
