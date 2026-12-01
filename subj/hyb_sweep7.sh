#!/bin/zsh
# Tweaks from the hybrid failures (compute- and parameter-matched to per-token routing, sliding-window clusters):
#   slot_slide    : subject expert as a 9th candidate in the per-token router (top-2 of 9, 256-wide)
#   delta_slide   : full per-token MoE (488-wide) + per-cluster rank-16 adjustment of the chosen expert
#   delta_randchunk : same as delta, clusters random per chunk (control: does cluster meaning matter?)
while pgrep -f "subj_moe.py" >/dev/null; do sleep 20; done
C="--steps 3000 --bs 24 --subj"
{
echo "python3 subj_moe.py --ffn slot --hid 256 $C slide --seed 0 --tag slot_slide_s0 --save ckpt/slot_slide_s0.pt --out runs/hybrid.jsonl > runs/slot_slide_s0.log 2>&1"
echo "python3 subj_moe.py --ffn delta --hid 488 --xm_out runs/xm.jsonl $C slide --seed 0 --tag delta_slide_s0 --save ckpt/delta_slide_s0.pt --out runs/hybrid.jsonl > runs/delta_slide_s0.log 2>&1"
echo "python3 subj_moe.py --ffn delta --hid 488 --xm_out runs/xm.jsonl $C randchunk --seed 0 --tag delta_randchunk_s0 --save ckpt/delta_randchunk_s0.pt --out runs/hybrid.jsonl > runs/delta_randchunk_s0.log 2>&1"
} | xargs -P 3 -S 4096 -I{} zsh -c '{}'
grep -h RESULT runs/slot_*_s0.log runs/delta_*_s0.log | cut -c1-110
