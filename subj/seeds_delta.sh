#!/bin/zsh
# Second seeds for tweak 2 and its random-chunk control, plus a third per-token baseline seed.
C="--steps 3000 --bs 24 --seed"
{
echo "python3 subj_moe.py --ffn delta --hid 488 --subj slide $C 1 --tag delta_slide_s1 --save ckpt/delta_slide_s1.pt --out runs/hybrid.jsonl > runs/delta_slide_s1.log 2>&1"
echo "python3 subj_moe.py --ffn delta --hid 488 --subj randchunk $C 1 --tag delta_randchunk_s1 --save ckpt/delta_randchunk_s1.pt --out runs/hybrid.jsonl > runs/delta_randchunk_s1.log 2>&1"
echo "python3 subj_moe.py --ffn moe --route token $C 2 --tag token_s2 --save ckpt/token_s2.pt --out runs/phase1.jsonl > runs/token_s2.log 2>&1"
} | xargs -P 3 -S 4096 -I{} zsh -c '{}'
grep -h RESULT runs/delta_*_s1.log runs/token_s2.log | cut -c1-90
