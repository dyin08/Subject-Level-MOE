# How small can a subject expert be? Prints the commands for slice_q.sh.
#   python3 slice_cmds.py grid     -> seed 0, every arm at every learning rate
#   python3 slice_cmds.py confirm  -> seed 1, each arm at the learning rate that was best on seed 0
# Each run: start from the 10,000-step general model (tiny dense 384, label fed), train 375 steps on one subject,
# but only the listed part of the model is allowed to change. Everything else stays shared.
import json, os, sys
SUBJ = "math,physics,biology,chemistry,cs,law,history,cooking".split(",")
B = "--d 128 --layers 2 --heads 4 --T 128 --bs 16 --cl_embed lab8 --hid 384 --ffn dense --steps 375 --out runs/slice.jsonl"
ARMS = {  # name: (environment, learning rates, parameters trained)
    "obias":  ("OUTBIAS=1 TRAINONLY=obias", ["1e-2", "3e-2", "1e-1"]),   # one number per vocabulary word: word-frequency shift only
    "bitfit": ("TRAINONLY=bitfit", ["1e-3", "3e-3", "1e-2"]),            # every bias and layer norm
    "s48":    ("FFSLICE=48", ["3e-4", "1e-3", "3e-3"]),                  # 12.5% of the hidden units of each dense layer
    "s96":    ("FFSLICE=96", ["3e-4", "1e-3"]),                          # 25%
    "s192":   ("FFSLICE=192", ["3e-4", "1e-3"]),                         # 50%
    "s384":   ("FFSLICE=384", ["3e-4", "1e-3"]),                         # all dense-layer hidden units
    "attn":   ("TRAINONLY=attn", ["3e-4", "1e-3"]),                      # attention only
    "emb":    ("TRAINONLY=emb", ["3e-4", "1e-3"]),                       # word embeddings (shared with the output layer) only
    "full":   ("", ["1e-4", "1e-3"]),                                    # whole copy; 3e-4 already exists as TQ_branch_s{seed}_{i}
}
def cmd(arm, lr, seed, i):
    tag = f"SL_{arm}_lr{lr}_s{seed}_{i}"
    return f"{ARMS[arm][0]} python3 subj_moe.py {B} --seed {seed} --lr {lr} --init ckpt/TQ_d384_s{seed}.pt --train_subj {i} --tag {tag} > runs/{tag}.log 2>&1".strip()
def own(R, pre):  # mean over subjects of each run's loss on its own subject
    return sum(R[f"{pre}_{i}"]["loss_by_subject"][SUBJ[i]] for i in range(8)) / 8
if __name__ == "__main__":
    if sys.argv[1] == "grid":
        for arm, (_, lrs) in ARMS.items():
            for lr in lrs:
                for i in range(8): print(cmd(arm, lr, 0, i))
    else:
        R = {}
        for f in ("runs/time.jsonl", "runs/slice.jsonl"):
            for l in (open(f) if os.path.exists(f) else []):
                r = json.loads(l); R[r["tag"]] = r
        for arm, (_, lrs) in ARMS.items():
            sc = {lr: own(R, f"SL_{arm}_lr{lr}_s0") for lr in lrs if all(f"SL_{arm}_lr{lr}_s0_{i}" in R for i in range(8))}
            if arm == "full": sc["3e-4"] = own(R, "TQ_branch_s0")
            if not sc: continue
            best = min(sc, key=sc.get)
            print(f"# {arm}: seed-0 scores {sc} -> {best}", file=sys.stderr)
            if arm == "full" and best == "3e-4": continue
            for i in range(8): print(cmd(arm, best, 1, i))
