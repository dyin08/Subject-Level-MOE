# Reads runs/slice.jsonl + runs/time.jsonl: for each part of the model trained, how much of the full copy's improvement it captures.
import json, os, numpy as np
from slice_cmds import ARMS, SUBJ, own
R = {}
for f in ("runs/time.jsonl", "runs/slice.jsonl"):
    for l in (open(f) if os.path.exists(f) else []):
        r = json.loads(l); R[r["tag"]] = r
def off(pre, base):  # mean loss on the seven other subjects, minus the fair reference's
    return np.mean([R[f"{pre}_{i}"]["loss_by_subject"][s] - base[s] for i in range(8) for j, s in enumerate(SUBJ) if j != i])
for seed in (0, 1):
    b10 = R[f"TQ_d384_base_s{seed}"]["loss_by_subject"]; b13 = R[f"TQ_d384_s{seed}"]["loss_by_subject"]
    L10, L13 = np.mean([b10[s] for s in SUBJ]), np.mean([b13[s] for s in SUBJ]); Lfull = own(R, f"TQ_branch_s{seed}")
    print(f"seed {seed}: general 10,000 steps {L10:.4f} | general 13,000 steps (fair reference) {L13:.4f} | full copy lr 3e-4 {Lfull:.4f}")
    print(f"  {'arm':8}{'lr':>6}{'trained':>9}{'share':>7}{'loss':>8}{'vs ref':>8}{'captured':>9}{'subj won':>9}{'others':>8}")
    rows = [("full", "3e-4", f"TQ_branch_s{seed}")] + [(a, lr, f"SL_{a}_lr{lr}_s{seed}") for a, (_, lrs) in ARMS.items() for lr in lrs]
    for arm, lr, pre in rows:
        if not all(f"{pre}_{i}" in R for i in range(8)): continue
        o = own(R, pre); n = R[f"{pre}_0"].get("trainable", R[f"{pre}_0"]["params"]); P = 904448
        won = sum(R[f"{pre}_{i}"]["loss_by_subject"][SUBJ[i]] < b13[SUBJ[i]] for i in range(8))
        print(f"  {arm:8}{lr:>6}{n:>9}{100 * n / P:>6.1f}%{o:>8.4f}{o - L13:>+8.4f}{100 * (L10 - o) / (L10 - Lfull):>8.0f}%{won:>7}/8{off(pre, b13):>+8.3f}")
