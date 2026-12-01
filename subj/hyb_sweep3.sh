#!/bin/zsh
# Small round: sliding-window own-embedding subject router (per token, free) vs the chunk version.
while pgrep -f -- "--ffn hybrid" >/dev/null; do sleep 20; done
H="--ffn hybrid --hid 256 --subj_hid 256 --steps 3000 --bs 24 --xm_out runs/xm.jsonl"
{
for spec in "hyb_slide:--subj slide" "hyb_self:--subj self" "hyb_slide@1:--subj slide"; do
  tag=${spec%%:*}; a=${spec#*:}; seed=0; [[ $tag == *@1 ]] && { seed=1; tag=${tag%@1}; }
  echo "python3 subj_moe.py $H $a --seed $seed --tag ${tag}_s$seed --save ckpt/${tag}_s$seed.pt --out runs/hybrid.jsonl > runs/${tag}_s$seed.log 2>&1"
done
} | xargs -P 3 -I{} zsh -c '{}'
grep -h RESULT runs/hyb_slide_s?.log runs/hyb_self_s0.log | cut -c1-110
