#!/bin/zsh
# Cluster-quality ladder with better (dense-LM hidden-state) clusters, for both fixed routing (c-BTM) and EDL labels;
# plus second seeds of the c-BTM runs that were stopped.
while pgrep -f edl_sweep.sh > /dev/null; do sleep 60; done
C="--steps 3000 --bs 24"
{
for spec in "cl_hid_prev:--route cluster --cl_file hid8_L3 --cl_ctx prev:cluster" \
            "cl_hidrc_prev:--route cluster --cl_file hidrc8_L3 --cl_ctx prev:cluster" \
            "edl_hid8:--route token --edl 0.005 --edl_labels hid8_L3:edl" \
            "edl_hidrc8:--route token --edl 0.005 --edl_labels hidrc8_L3:edl" \
            "cl_km_prev@1:--route cluster --cl_ctx prev:cluster" "randchunk@1:--route randchunk:cluster"; do
  tag=${spec%%:*}; rest=${spec#*:}; a=${rest%:*}; out=${rest##*:}
  seed=0; [[ $tag == *@1 ]] && { seed=1; tag=${tag%@1}; }
  echo "python3 subj_moe.py $a --seed $seed --tag ${tag}_s$seed --routes runs/${tag}_s$seed.npz --save ckpt/${tag}_s$seed.pt $C --out runs/$out.jsonl > runs/${tag}_s$seed.log 2>&1"
done
} | xargs -P 3 -I{} zsh -c '{}'
