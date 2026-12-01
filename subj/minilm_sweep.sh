#!/bin/zsh
# MiniLM document-embedding clusters: as EDL labels (each token gets its document's cluster) and as a fixed
# chunk router (MiniLM embedding of the previous 64-token chunk -> nearest cluster). Random-centre controls.
C="--steps 3000 --bs 24"
{
for spec in "edl_minidoc8:--route token --edl 0.005 --edl_labels doc:mini8:edl" \
            "cl_mini_prev:--route cluster --cl_file mini8 --cl_ctx prev:cluster" \
            "edl_minircdoc8:--route token --edl 0.005 --edl_labels doc:minirc8:edl" \
            "cl_minirc_prev:--route cluster --cl_file minirc8 --cl_ctx prev:cluster" \
            "edl_minidoc32:--route token --edl 0.005 --edl_labels doc:mini32:edl" \
            "edl_minidoc8@1:--route token --edl 0.005 --edl_labels doc:mini8:edl" \
            "cl_mini_prev@1:--route cluster --cl_file mini8 --cl_ctx prev:cluster"; do
  tag=${spec%%:*}; rest=${spec#*:}; a=${rest%:*}; out=${rest##*:}
  seed=0; [[ $tag == *@1 ]] && { seed=1; tag=${tag%@1}; }
  echo "python3 subj_moe.py $a --seed $seed --tag ${tag}_s$seed --routes runs/${tag}_s$seed.npz $C --out runs/$out.jsonl > runs/${tag}_s$seed.log 2>&1"
done
} | xargs -P 3 -I{} zsh -c '{}'
