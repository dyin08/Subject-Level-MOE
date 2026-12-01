#!/bin/zsh
# Next hybrid rounds (all fair: same inference compute as per-token routing), after the lambda=1 slide round:
#   hyb1_tok     : lambda=1, both banks per-token        -> the control under the same rule
#   hyb1_km      : lambda=1, subject = tf-idf cluster of previous chunk
#   hybf_slide   : lambda floor (0.5..1), sliding window -> can turn subject experts down but not off
#   hyb1_self    : lambda=1, own-embedding cluster of previous CHUNK -> isolates the sliding-window effect
while pgrep -f -- "--ffn hybrid" >/dev/null; do sleep 20; done
H="--ffn hybrid --hid 256 --subj_hid 256 --steps 3000 --bs 24 --xm_out runs/xm.jsonl"
CL="--subj cluster --cl_ctx prev --cl_file kmeans"
{
for spec in "hyb1_tok:--lam_mode one --subj token" "hyb1_km:--lam_mode one $CL" "hybf_slide:--lam_mode floor --subj slide" \
            "hyb1_self:--lam_mode one --subj self" "hyb1_km@1:--lam_mode one $CL" "hyb1_tok@1:--lam_mode one --subj token"; do
  tag=${spec%%:*}; a=${spec#*:}; seed=0; [[ $tag == *@1 ]] && { seed=1; tag=${tag%@1}; }
  echo "python3 subj_moe.py $H $a --seed $seed --tag ${tag}_s$seed --save ckpt/${tag}_s$seed.pt --out runs/hybrid.jsonl > runs/${tag}_s$seed.log 2>&1"
done
} | xargs -P 3 -S 4096 -I{} zsh -c '{}'
grep -h RESULT runs/hyb1_*_s?.log runs/hybf_*_s?.log | cut -c1-110
