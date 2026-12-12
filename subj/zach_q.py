# plan 19 queue (plan.md, registered 12-11 15:17): add q-bio to the small GCSR-SEM-K10 and TOKEN-4 bases, then score every model.
# The two bases train outside this queue (runs/zach/base_*_s0.log). Same memory guard as plans 15-18.
import os, re, subprocess, time
PY = "/opt/anaconda3/bin/python3"; os.chdir(os.path.dirname(os.path.abspath(__file__)))
BG, BT = "ckpt/zach/base_gcsr_s0.pt", "ckpt/zach/base_token_s0.pt"
J = []  # (name, env, args, needs)
def tr(n, init, add): J.append((n, {}, ["zach_train.py", "--init", init, "--add", add, "--tokens", "1.5e6", "--save", f"ckpt/zach/{n}.pt"], [init]))
def ev(n, ck, *x): J.append((n, {"EV": "1"}, ["zach_eval.py", "--ckpt", ck, "--out", f"runs/zach/{n}.npz", *x], [ck]))
tr("add_new_s0", BG, "new"); tr("add_newexp_s0", BT, "newexp"); tr("add_edit0_s0", BG, "edit:0")
ev("ev_base_gcsr", BG); ev("ev_base_token", BT)
tr("add_replay_s0", BG, "replay"); tr("add_tokreplay_s0", BT, "tokreplay")
for n in ("add_new_s0", "add_newexp_s0", "add_edit0_s0", "add_replay_s0", "add_tokreplay_s0"): ev("ev_" + n, f"ckpt/zach/{n}.pt")
for c in range(4): ev(f"ev_drop{c}", BG, "--drop", str(c))
for d in (0, 1, 2, 4):
    for k in (1, 4): ev(f"ev_ban{d}_{k}", BT, "--ban", f"{d}:{k}")
def mem():  # MB over all subj_moe.py processes
    t = 0
    for pid in subprocess.run(["pgrep", "-f", "zach_(train|eval).py"], capture_output=True, text=True).stdout.split():
        m = subprocess.run(["top", "-l", "1", "-pid", pid, "-stats", "mem"], capture_output=True, text=True).stdout.split()[-1:]
        v = re.match(r"([0-9.]+)([KMG])", m[0]) if m else None
        if v: t += float(v.group(1)) * {"K": 1 / 1024, "M": 1, "G": 1024}[v.group(2)]
    return t
def nproc(): return len(subprocess.run(["pgrep", "-f", "zach_(train|eval).py"], capture_output=True, text=True).stdout.split())
EST = {n: 11000 if n in ("add_newexp_s0", "add_tokreplay_s0") else 3500 for n, *_ in J}  # TOKEN-4 add jobs use ~11 GB: run alone
log = open("runs/zach/q.log", "a"); run, done, order = {}, set(), []
def say(m): log.write(time.strftime("%m-%d %H:%M ") + m + "\n"); log.flush()
def key(a): return ("--save " + a[a.index("--save") + 1]) if "--save" in a else ("--out " + a[a.index("--out") + 1])
def outp(a): return a[a.index("--save") + 1] if "--save" in a else a[a.index("--out") + 1]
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
    if tot > 15500 and len(order) > 1:  # never stop a job that runs alone
        n = order.pop(); run.pop(n).kill(); EST[n] = 11000; say(f"memory {tot:.0f}M: stopped {n}, requeued to run alone")
    for n, env, a, needs in J:
        if n in done or n in run or len(run) >= 3 or not all(os.path.exists(f) and ("--save " + f) not in subprocess.run(["ps", "-axo", "command"], capture_output=True, text=True).stdout for f in needs): continue
        if nproc() and mem() + EST[n] > 14500: continue
        e = dict(os.environ); e.update(PYTORCH_MPS_HIGH_WATERMARK_RATIO="0.25", PYTORCH_MPS_LOW_WATERMARK_RATIO="0.2"); e.update(env)
        if "EV" in env: e.update(PYTORCH_MPS_HIGH_WATERMARK_RATIO="0.15", PYTORCH_MPS_LOW_WATERMARK_RATIO="0.1")
        run[n] = subprocess.Popen([PY, *a], stdout=open(f"runs/zach/{n}.log", "w"), stderr=subprocess.STDOUT, env=e, start_new_session=True)
        order.append(n); say(f"start {n}"); time.sleep(90)
    order = [n for n in order if n in run]
    time.sleep(20)
say("queue finished"); open("runs/zach/q_done", "w").close()
