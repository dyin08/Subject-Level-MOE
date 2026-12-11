# plan 18 (plan.md, registered 12-11 14:58): plan 17's adding test at equal training. The plain (A_flat) and walled (A_mix) models get the
# same 3,000 extra steps GCSR had (lr 3e-4, no GCSR), then plain label row, plain 6 new experts, walls new private group. Same memory guard as plan 17.
import os, re, subprocess, time
PY = "/opt/anaconda3/bin/python3"; os.chdir(os.path.dirname(os.path.abspath(__file__)))
B = "--d 128 --layers 2 --heads 4 --T 128 --bs 16 --hid 384 --ffn moe --cl_embed lab8".split()
SUB9 = ["--subjects", "math,physics,biology,chemistry,cs,law,history,cooking,philosophy"]
TR = ["--steps", "1500", "--spliced_frac", "0"]; EV = ["--eval_seqs", "128"]
W10 = ["--route", "group", "--n_clusters", "10"]
J = []  # (name, env, args, needs)
def train(n, env, a, needs=()): J.append((n, env, a + ["--out", "runs/plan18.jsonl", "--tag", n, "--save", f"ckpt/{n}.pt"], list(needs)))
def score(n, env, a, ck, out): J.append((n, env, a + EV + ["--load", ck, "--tokloss_out", out], [ck]))
for s in (0, 1):
    CT, CW = f"ckpt/C_tok_s{s}.pt", f"ckpt/C_wall_s{s}.pt"
    train(f"C_tok_s{s}", {}, B + ["--experts", "88", "--steps", "3000", "--lr", "3e-4", "--seed", str(s), "--init", f"ckpt/A_flat_s{s}.pt"])
    train(f"C_wall_s{s}", {"GSHARE": "40"}, B + ["--experts", "88", "--route", "group", "--n_clusters", "8", "--steps", "3000", "--lr", "3e-4", "--seed", str(s), "--init", f"ckpt/A_mix_s{s}.pt"])
for s in (0, 1):
    CT, CW = f"ckpt/C_tok_s{s}.pt", f"ckpt/C_wall_s{s}.pt"; F = B + SUB9 + TR + ["--seed", str(s)]
    score(f"sc18_tok9_s{s}", {}, B + SUB9 + ["--experts", "88"], CT, f"tokloss/p18_tok9_s{s}.npz")
    train(f"P18_newexp_s{s}", {"FREEZE_OLD": "1"}, F + ["--experts", "94", "--lr", "1e-3", "--train_subj", "8", "--init", CT], [CT])
    score(f"sc18_newexp_s{s}", {}, B + SUB9 + ["--experts", "94"], f"ckpt/P18_newexp_s{s}.pt", f"tokloss/p18_newexp_s{s}.npz")
    train(f"P18_emb_s{s}", {"GCSR_TRAIN": "emb"}, F + ["--experts", "88", "--lr", "1e-3", "--train_subj", "8", "--init", CT], [CT])
    score(f"sc18_emb_s{s}", {}, B + SUB9 + ["--experts", "88"], f"ckpt/P18_emb_s{s}.pt", f"tokloss/p18_emb_s{s}.npz")
    train(f"P18_wgrp_s{s}", {"FREEZE_OLD": "1", "GSHARE": "40"}, F + W10 + ["--experts", "100", "--lr", "1e-3", "--train_subj", "8", "--init", CW], [CW])
    score(f"sc18_wgrp_s{s}", {"GSHARE": "40"}, B + SUB9 + W10 + ["--experts", "100"], f"ckpt/P18_wgrp_s{s}.pt", f"tokloss/p18_wgrp_s{s}.npz")
    train(f"P18_wbefore_s{s}", {"GSHARE": "40"}, B + SUB9 + ["--steps", "1", "--spliced_frac", "0", "--seed", str(s)] + W10 + ["--experts", "100", "--lr", "0", "--train_subj", "8", "--init", CW], [CW])
    score(f"sc18_wbefore_s{s}", {"GSHARE": "40"}, B + SUB9 + W10 + ["--experts", "100"], f"ckpt/P18_wbefore_s{s}.pt", f"tokloss/p18_wbefore_s{s}.npz")
def mem():  # MB over all subj_moe.py processes
    t = 0
    for pid in subprocess.run(["pgrep", "-f", "subj_moe.py"], capture_output=True, text=True).stdout.split():
        m = subprocess.run(["top", "-l", "1", "-pid", pid, "-stats", "mem"], capture_output=True, text=True).stdout.split()[-1:]
        v = re.match(r"([0-9.]+)([KMG])", m[0]) if m else None
        if v: t += float(v.group(1)) * {"K": 1 / 1024, "M": 1, "G": 1024}[v.group(2)]
    return t
log = open("runs/plan18_q.log", "a"); run, done, order = {}, set(), []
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
say("queue finished"); open("runs/plan18_done", "w").close()
