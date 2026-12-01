#!/bin/zsh
# EDL at 10x lower weight (0.0005) + second seed of true-subject EDL
while pgrep -f followup_sweep.sh > /dev/null; do sleep 60; done
C="--steps 3000 --bs 24 --out runs/edl.jsonl"
{
for spec in "edl_subj_b0005:--route token --edl 0.0005 --edl_labels subject" \
            "edl_km8_b0005:--route token --edl 0.0005 --edl_labels kmeans" \
            "edl_rand8_b0005:--route token --edl 0.0005 --edl_labels random8" \
            "edl_subj@1:--route token --edl 0.005 --edl_labels subject"; do
  tag=${spec%%:*}; a=${spec#*:}; seed=0; [[ $tag == *@1 ]] && { seed=1; tag=${tag%@1}; }
  echo "python3 subj_moe.py $a --seed $seed --tag ${tag}_s$seed --routes runs/${tag}_s$seed.npz $C > runs/${tag}_s$seed.log 2>&1"
done
} | xargs -P 4 -I{} zsh -c '{}'
