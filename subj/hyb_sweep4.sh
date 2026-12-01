#!/bin/zsh
# Hybrid with the subject expert always fully on (lambda = 1): the learned gate switched cluster experts off.
H="--ffn hybrid --hid 256 --subj_hid 256 --steps 3000 --bs 24 --lam_mode one --xm_out runs/xm.jsonl"
{
for spec in "hyb1_slide:--subj slide" "hyb1_slide@1:--subj slide" "hyb1_randchunk:--subj randchunk"; do
  tag=${spec%%:*}; a=${spec#*:}; seed=0; [[ $tag == *@1 ]] && { seed=1; tag=${tag%@1}; }
  echo "python3 subj_moe.py $H $a --seed $seed --tag ${tag}_s$seed --save ckpt/${tag}_s$seed.pt --out runs/hybrid.jsonl > runs/${tag}_s$seed.log 2>&1"
done
} | xargs -P 3 -S 4096 -I{} zsh -c '{}'
grep -h RESULT runs/hyb1_*_s?.log | cut -c1-110
