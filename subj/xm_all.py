"""Run the exposure-matched expert test (subj_moe.py --load ... --xm_out) on saved checkpoints, rebuilding each
run's config from its results row. Usage: python3 xm_all.py [tag ...]  (default: every MoE checkpoint in ckpt/)."""
import glob, json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ARGS = ["ffn", "route", "chunk", "cl_file", "cl_ctx", "edl", "edl_labels", "experts", "delta_rank", "nudge", "aux",
        "d", "hid", "layers", "heads", "T", "bs", "steps", "spliced_frac", "seg_mean", "subjects", "seed"]
rows = {}
for f in ("phase1", "cluster", "edl", "rerun"):
    p = os.path.join(HERE, "runs", f + ".jsonl")
    if os.path.exists(p):
        for l in open(p): r = json.loads(l); rows[r["tag"]] = r
done = set()
if os.path.exists(os.path.join(HERE, "runs/xm.jsonl")):
    done = {json.loads(l)["tag"] for l in open(os.path.join(HERE, "runs/xm.jsonl"))}
tags = sys.argv[1:] or sorted(os.path.basename(c)[:-3] for c in glob.glob(os.path.join(HERE, "ckpt/*.pt")))
for t in tags:
    r = rows.get(t)
    if t in done or r is None or r.get("ffn") != "moe": print("skip", t, flush=True); continue
    cmd = ["python3", "subj_moe.py", "--load", f"ckpt/{t}.pt", "--xm_out", "runs/xm.jsonl", "--tag", t,
           "--eval_seqs", os.environ.get("XM_SEQS", "32"), "--out", "runs/xm_scratch.jsonl"]
    for a in ARGS:
        if a in r and r[a] is not None: cmd += [f"--{a}", str(r[a])]
    out = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
    print((out.stdout.strip().splitlines() or ["(no output)"])[-1] if out.returncode == 0 else f"FAIL {t}\n{out.stderr[-800:]}", flush=True)
