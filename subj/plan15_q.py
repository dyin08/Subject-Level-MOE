# plan 15 (plan.md, registered 12-11 11:02): philosophy add, GCSR arms, then scoring and removal. At most 2 jobs at once, and a new
# job starts only if all subj_moe.py processes together stay under 11 GB with 3.3 GB to spare; above 11.2 GB the newest plan 15 job is stopped and requeued
# (the user allows a little over 10 GB, 12-11 11:10). A restarted queue skips jobs already running and counts jobs whose output exists as done.
import os, re, subprocess, time
PY = "/opt/anaconda3/bin/python3"; os.chdir(os.path.dirname(os.path.abspath(__file__)))
B = "--d 128 --layers 2 --heads 4 --T 128 --bs 16 --hid 384 --ffn moe --cl_embed lab8".split()
S9 = "--subjects math,physics,biology,chemistry,cs,law,history,cooking,philosophy --experts 94 --steps 1500 --lr 3e-4 --spliced_frac 0".split()
E8, EV = ["--experts", "88"], ["--eval_seqs", "128"]
J = []  # (name, env, args, needs)
for s in (0, 1):
    F = B + S9 + ["--seed", str(s), "--init", f"ckpt/A_flat_s{s}.pt", "--out", "runs/plan15.jsonl"]
    J.append((f"PH_only_s{s}", {}, F + ["--train_subj", "8", "--tag", f"PH_only_s{s}", "--save", f"ckpt/PH_only_s{s}.pt"], []))
    J.append((f"PH_rep_s{s}", {"NEWP": "0.5"}, F + ["--tag", f"PH_rep_s{s}", "--save", f"ckpt/PH_rep_s{s}.pt"], []))
    for arm, env in (("gcsr", {"GCSR": "1"}), ("gen", {"GCSR": "gen"}), ("tok", {})):
        J.append((f"GC_{arm}_s{s}", env, B + E8 + ["--steps", "3000", "--lr", "3e-4", "--seed", str(s), "--init", f"ckpt/A_flat_s{s}.pt",
                  "--out", "runs/plan15.jsonl", "--tag", f"GC_{arm}_s{s}", "--save", f"ckpt/GC_{arm}_s{s}.pt"], []))
for s in (0, 1):  # scoring (128 windows per subject) and removal
    L9 = B + S9[:2] + ["--experts", "94"] + EV
    J.append((f"sc_ph_only_s{s}", {}, L9 + ["--load", f"ckpt/PH_only_s{s}.pt", "--tokloss_out", f"tokloss/p15_ph_only_s{s}.npz"], [f"ckpt/PH_only_s{s}.pt"]))
    J.append((f"sc_ph_rep_s{s}", {}, L9 + ["--load", f"ckpt/PH_rep_s{s}.pt", "--tokloss_out", f"tokloss/p15_ph_rep_s{s}.npz"], [f"ckpt/PH_rep_s{s}.pt"]))
    J.append((f"sc_base_s{s}", {"DROP": "6", "DROP_OUT": f"runs/p15_drop_flat_s{s}.json"}, B + E8 + EV + ["--load", f"ckpt/A_flat_s{s}.pt", "--tokloss_out", f"tokloss/p15_base_s{s}.npz"], []))
    J.append((f"sc_wall_s{s}", {"DROP": "wall", "GSHARE": "40", "DROP_OUT": f"runs/p15_drop_wall_s{s}.json"},
              B + E8 + EV + ["--route", "group", "--n_clusters", "8", "--load", f"ckpt/A_mix_s{s}.pt", "--tokloss_out", f"tokloss/p15_wall_s{s}.npz"], []))
    for arm, env in (("gcsr", {"GCSR": "1", "DROP": "gcsr", "DROP_OUT": f"runs/p15_drop_gcsr_s{s}.json"}), ("gen", {"GCSR": "gen"}), ("tok", {})):
        J.append((f"sc_gc_{arm}_s{s}", env, B + E8 + EV + ["--load", f"ckpt/GC_{arm}_s{s}.pt", "--tokloss_out", f"tokloss/p15_gc_{arm}_s{s}.npz"], [f"ckpt/GC_{arm}_s{s}.pt"]))
def mem():  # MB over all subj_moe.py processes
    t = 0
    for pid in subprocess.run(["pgrep", "-f", "subj_moe.py"], capture_output=True, text=True).stdout.split():
        m = subprocess.run(["top", "-l", "1", "-pid", pid, "-stats", "mem"], capture_output=True, text=True).stdout.split()[-1:]
        v = re.match(r"([0-9.]+)([KMG])", m[0]) if m else None
        if v: t += float(v.group(1)) * {"K": 1 / 1024, "M": 1, "G": 1024}[v.group(2)]
    return t
log = open("runs/plan15_q.log", "a"); run, done, order = {}, set(), []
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
        e = dict(os.environ, BUCKET="1", EVAL_BS="8", PYTORCH_MPS_HIGH_WATERMARK_RATIO="0.09", PYTORCH_MPS_LOW_WATERMARK_RATIO="0.07", **env)
        run[n] = subprocess.Popen([PY, "subj_moe.py", *a], stdout=open(f"runs/{n}.log", "w"), stderr=subprocess.STDOUT, env=e, start_new_session=True)
        order.append(n); say(f"start {n}"); time.sleep(90)
    order = [n for n in order if n in run]
    time.sleep(20)
say("queue finished"); open("runs/plan15_done", "w").close()
