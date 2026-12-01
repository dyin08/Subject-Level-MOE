#!/bin/zsh
# Info-matched control for the oracle test: per-token MoE 8x384 + TRUE subject label as an input embedding.
export DEV=cpu OMP_NUM_THREADS=2
M="--d 128 --layers 2 --heads 4 --T 128 --steps 3000 --bs 16 --out runs/tiny.jsonl"
while pgrep -f oracle_tiny.sh >/dev/null; do sleep 20; done
{ for s in 0 1; do echo "python3 subj_moe.py --ffn moe --route token --hid 384 --cl_embed lab8 $M --seed $s --tag T_moeL_s$s > runs/T_moeL_s$s.log 2>&1"; done
} | xargs -P 2 -S 4096 -I{} zsh -c '{}'
grep -h RESULT runs/T_*.log | cut -c1-80
