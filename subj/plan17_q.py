# plan 17 (plan.md, registered 12-11 13:15): GCSR's delete and add tests against a plain per-token MoE (A_flat) and walls (A_mix).
# Same memory guard as plan 15/16: at most 3 jobs, start only if all subj_moe.py processes stay under 11 GB with 3.3 GB to spare; above 11.2 GB the newest is requeued.
import os, re, subprocess, time
PY = "/opt/anaconda3/bin/python3"; os.chdir(os.path.dirname(os.path.abspath(__file__)))
B = "--d 128 --layers 2 --heads 4 --T 128 --bs 16 --hid 384 --ffn moe --cl_embed lab8".split()
SUB9 = ["--subjects", "math,physics,biology,chemistry,cs,law,history,cooking,philosophy"]
TR = ["--steps", "1500", "--spliced_frac", "0"]; EV = ["--eval_seqs", "128"]
W10 = ["--route", "group", "--n_clusters", "10"]
J = []  # (name, env, args, needs)
def train(n, env, a): J.append((n, env, a + ["--out", "runs/plan17.jsonl", "--tag", n, "--save", f"ckpt/{n}.pt"], []))
def score(n, env, a, ck, out): J.append((n, env, a + EV + ["--load", ck, "--tokloss_out", out], [ck]))
for s in (0, 1):
    F = B + SUB9 + TR + ["--seed", str(s)]
    train(f"P17_newexp_s{s}", {"FREEZE_OLD": "1"}, F + ["--experts", "94", "--lr", "1e-3", "--train_subj", "8", "--init", f"ckpt/A_flat_s{s}.pt"])
    score(f"sc17_newexp_s{s}", {}, B + SUB9 + ["--experts", "94"], f"ckpt/P17_newexp_s{s}.pt", f"tokloss/p17_newexp_s{s}.npz")
    train(f"P17_wgrp_s{s}", {"FREEZE_OLD": "1", "GSHARE": "40"}, F + W10 + ["--experts", "100", "--lr", "1e-3", "--train_subj", "8", "--init", f"ckpt/A_mix_s{s}.pt"])
    score(f"sc17_wgrp_s{s}", {"GSHARE": "40"}, B + SUB9 + W10 + ["--experts", "100"], f"ckpt/P17_wgrp_s{s}.pt", f"tokloss/p17_wgrp_s{s}.npz")
    train(f"P17_emb_s{s}", {"GCSR_TRAIN": "emb"}, F + ["--experts", "88", "--lr", "1e-3", "--train_subj", "8", "--init", f"ckpt/A_flat_s{s}.pt"])
    score(f"sc17_emb_s{s}", {}, B + SUB9 + ["--experts", "88"], f"ckpt/P17_emb_s{s}.pt", f"tokloss/p17_emb_s{s}.npz")
    train(f"P17_wbefore_s{s}", {"GSHARE": "40"}, B + SUB9 + ["--steps", "1", "--spliced_frac", "0", "--seed", str(s)] + W10 + ["--experts", "100", "--lr", "0", "--train_subj", "8", "--init", f"ckpt/A_mix_s{s}.pt"])
    score(f"sc17_wbefore_s{s}", {"GSHARE": "40"}, B + SUB9 + W10 + ["--experts", "100"], f"ckpt/P17_wbefore_s{s}.pt", f"tokloss/p17_wbefore_s{s}.npz")
    score(f"sc17_flat9_s{s}", {}, B + SUB9 + ["--experts", "88"], f"ckpt/A_flat_s{s}.pt", f"tokloss/p17_flat9_s{s}.npz")
    P15 = B + SUB9 + ["--experts", "94", "--steps", "1500", "--lr", "3e-4", "--spliced_frac", "0", "--seed", str(s), "--init", f"ckpt/A_flat_s{s}.pt", "--out", "runs/plan15.jsonl"]
    if s == 1:
        J.append(("PH_only_s1", {}, P15 + ["--train_subj", "8", "--tag", "PH_only_s1", "--save", "ckpt/PH_only_s1.pt"], []))
        J.append(("PH_rep_s1", {"NEWP": "0.5"}, P15 + ["--tag", "PH_rep_s1", "--save", "ckpt/PH_rep_s1.pt"], []))
    score(f"sc17_phonly_s{s}", {}, B + SUB9 + ["--experts", "94"], f"ckpt/PH_only_s{s}.pt", f"tokloss/p17_phonly_s{s}.npz")
    score(f"sc17_phrep_s{s}", {}, B + SUB9 + ["--experts", "94"], f"ckpt/PH_rep_s{s}.pt", f"tokloss/p17_phrep_s{s}.npz")
    for k in ("6", "1"):
        score(f"sc17_dflat{k}_s{s}", {"DROP": k, "DROP_OUT": f"runs/p17_drop_flat{k}_s{s}.json"}, B + ["--experts", "88"], f"ckpt/A_flat_s{s}.pt", f"tokloss/p17_flat8_d{k}_s{s}.npz")
    score(f"sc17_dwall_s{s}", {"DROP": "wall", "GSHARE": "40", "DROP_OUT": f"runs/p17_drop_wall_s{s}.json"},
          B + ["--experts", "88", "--route", "group", "--n_clusters", "8"], f"ckpt/A_mix_s{s}.pt", f"tokloss/p17_wall8_s{s}.npz")
def mem():  # MB over all subj_moe.py processes
    t = 0
    for pid in subprocess.run(["pgrep", "-f", "subj_moe.py"], capture_output=True, text=True).stdout.split():
        m = subprocess.run(["top", "-l", "1", "-pid", pid, "-stats", "mem"], capture_output=True, text=True).stdout.split()[-1:]
        v = re.match(r"([0-9.]+)([KMG])", m[0]) if m else None
        if v: t += float(v.group(1)) * {"K": 1 / 1024, "M": 1, "G": 1024}[v.group(2)]
    return t
log = open("runs/plan17_q.log", "a"); run, done, order = {}, set(), []
def say(m): log.write(time.strftime("%m-%d %H:%M ") + m + "\n"); log.flush()
def key(a): return ("--tag " + a[a.index("--tag") + 1]) if "--tag" in a else ("--tokloss_out " + a[a.index("--tokloss_out") + 1])
def outp(a): return a[a.index("--save") + 1] if "--save" in a else a[a.index("--tokloss_out") + 1]
ps_ = subprocess.run(["ps", "-axo", "command"], capture_output=True, text=True).stdout
for n, env, a, needs in J:
    if (key(a) + " ") in ps_ or ps_.rstrip().endswith(key(a)) or key(a) + "\n" in ps_: done.add(n); say(f"{n} already running; left to finish on its own")
    elif os.path.exists(outp(a)) and ("DROP_OUT" not in env or os.path.exists(env["DROP_OUT"])): done.add(n); say(f"{n} already done")
say("queue started")
while len(done) < len(J):
    for n, p in list(run.items()):
        if p.poll() is not None:
            del run[n]
            if p.returncode == 0: done.add(n); say(f"done {n}")
            else: say(f"FAILED {n} (exit {p.returncode}); see runs/{n}.log"); done.add(n)
    tot = mem()
    if tot > 11200 and order:
        n = order.pop(); run.pop(n).kill(); say(f"memory {tot:.0f}M: stopped {n}, requeued")
    for n, env, a, needs in J:
        if n in done or n in run or len(run) >= 3 or not all(os.path.exists(f) for f in needs): continue
        if mem() + 3300 > 11000: break
        e = dict(os.environ); e.update(BUCKET="1", EVAL_BS="8", PYTORCH_MPS_HIGH_WATERMARK_RATIO="0.09", PYTORCH_MPS_LOW_WATERMARK_RATIO="0.07"); e.update(env)
        if "GSHARE" in env: e.update(PYTORCH_MPS_HIGH_WATERMARK_RATIO="0.15", PYTORCH_MPS_LOW_WATERMARK_RATIO="0.12")  # walls: 0.09 ran out of GPU memory (P17_wgrp_s0, 13:56)
        run[n] = subprocess.Popen([PY, "subj_moe.py", *a], stdout=open(f"runs/{n}.log", "w"), stderr=subprocess.STDOUT, env=e, start_new_session=True)
        order.append(n); say(f"start {n}"); time.sleep(90)
    order = [n for n in order if n in run]
    time.sleep(20)
say("queue finished"); open("runs/plan17_done", "w").close()
