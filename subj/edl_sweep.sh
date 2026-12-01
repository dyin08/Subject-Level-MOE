#!/bin/zsh
# EDL (expert divergence loss) with domain labels from: true subject, tf-idf k-means clusters (8 / 32),
# random-centre clusters, and pure random labels. Same budget as phase1. Baselines: token_s0/s1, chunk64_s0/s1.
C="--steps 3000 --bs 24 --out runs/edl.jsonl"
T="--route token --edl 0.005"
{
for spec in "edl_subj:$T --edl_labels subject" "edl_km8:$T --edl_labels kmeans" "edl_rand8:$T --edl_labels random8" \
            "edl_km32:$T --edl_labels kmeans32" "edl_rc8:$T --edl_labels randcent" \
            "edl_km8_b05:--route token --edl 0.05 --edl_labels kmeans" "edl_rand8_b05:--route token --edl 0.05 --edl_labels random8" \
            "ch_edl_km8:--route chunk --chunk 64 --edl 0.005 --edl_labels kmeans" \
            "ch_edl_rand8:--route chunk --chunk 64 --edl 0.005 --edl_labels random8" \
            "edl_km8@1:$T --edl_labels kmeans" "edl_rand8@1:$T --edl_labels random8"; do
  tag=${spec%%:*}; a=${spec#*:}; seed=0; [[ $tag == *@1 ]] && { seed=1; tag=${tag%@1}; }
  echo "python3 subj_moe.py $a --seed $seed --tag ${tag}_s$seed --routes runs/${tag}_s$seed.npz --save ckpt/${tag}_s$seed.pt $C > runs/${tag}_s$seed.log 2>&1"
done
} | xargs -P 3 -I{} zsh -c '{}'
grep -h RESULT runs/*edl*.log
