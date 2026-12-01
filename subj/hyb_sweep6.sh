#!/bin/zsh
# Keep the subject experts learning before the gate can switch them off (all fair, sliding-window router unless noted):
#   hybw : lambda forced to 1 for the first 30% of training, then handed to the learned gate (starts at 0.9)
#   hybs : gate scales the output, but subject experts always get their full gradient
#   hybf : lambda floor 0.5..1
#   hybw_tok : warm-up with a second per-token bank instead of subject experts (control)
while pgrep -f -- "--ffn hybrid" >/dev/null; do sleep 20; done
H="--ffn hybrid --hid 256 --subj_hid 256 --steps 3000 --bs 24 --xm_out runs/xm.jsonl"
{
for spec in "hybw_slide:--lam_mode warm --subj slide" "hybs_slide:--lam_mode ste --subj slide" "hybw_tok:--lam_mode warm --subj token"; do
  tag=${spec%%:*}; a=${spec#*:}; seed=0; [[ $tag == *@1 ]] && { seed=1; tag=${tag%@1}; }
  echo "python3 subj_moe.py $H $a --seed $seed --tag ${tag}_s$seed --save ckpt/${tag}_s$seed.pt --out runs/hybrid.jsonl > runs/${tag}_s$seed.log 2>&1"
done
} | xargs -P 3 -S 4096 -I{} zsh -c '{}'
grep -h RESULT runs/hybw_*_s?.log runs/hybs_*_s?.log runs/hybf_*_s?.log | cut -c1-110
