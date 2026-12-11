# plan 16 (plan.md, registered 12-11): tests on a small GCSR model. Base: MoE 88 continued 3,000 steps with the GCSR residual.
# Deletion: score with each subject's module dropped. Adding philosophy: emb only, new module, edit biology's module, half replay.
# At most 3 jobs; a job starts only if all subj_moe.py processes stay under 11 GB with 3.3 GB to spare; above 11.2 GB the newest is stopped and requeued.
import os, re, subprocess, time
PY = "/opt/anaconda3/bin/python3"; os.chdir(os.path.dirname(os.path.abspath(__file__)))
B = "--d 128 --layers 2 --heads 4 --T 128 --bs 16 --hid 384 --ffn moe --cl_embed lab8 --experts 88".split(); EV = ["--eval_seqs", "128"]
S9 = ["--subjects", "math,physics,biology,chemistry,cs,law,history,cooking,philosophy"]
AD = S9 + ["--steps", "1500", "--spliced_frac", "0"]
J = []  # (name, env, args, needs)
for s in (0, 1):
    base = f"ckpt/GC_gcsr_s{s}.pt"
    J.append((f"GC_gcsr_s{s}", {"GCSR": "1"}, B + ["--steps", "3000", "--lr", "3e-4", "--seed", str(s), "--init", f"ckpt/A_flat_s{s}.pt", "--out", "runs/plan16.jsonl",
              "--tag", f"GC_gcsr_s{s}", "--save", base], []))
    J.append((f"sc_gcsr_s{s}", {"GCSR": "1"}, B + EV + ["--load", base, "--tokloss_out", f"tokloss/p16_gcsr_s{s}.npz"], [base]))
    for x in range(8):
        J.append((f"sc_drop{x}_s{s}", {"GCSR": "1", "GCSR_DROP": str(x)}, B + EV + ["--load", base, "--tokloss_out", f"tokloss/p16_gcsr_drop{x}_s{s}.npz"], [base]))
    J.append((f"sc_base9_s{s}", {"GCSR": "1"}, B + S9 + EV + ["--load", base, "--tokloss_out", f"tokloss/p16_base9_s{s}.npz"], [base]))
    arms = (("emb", {"GCSR": "1", "GCSR_TRAIN": "emb", "GCSR_NOPRIOR": "1"}, ["--lr", "1e-3", "--train_subj", "8"]),
            ("new", {"GCSR": "1", "GCSR_K": "9", "GCSR_NEW": "1", "GCSR_TRAIN": "new", "GCSR_NOPRIOR": "1"}, ["--lr", "1e-3", "--train_subj", "8"]),
            ("edit", {"GCSR": "1", "GCSR_TRAIN": "edit:2", "GCSR_NOPRIOR": "1"}, ["--lr", "1e-3", "--train_subj", "8"]),
            ("rep", {"GCSR": "1", "GCSR_K": "9", "GCSR_NEW": "1", "GCSR_NOPRIOR": "1", "NEWP": "0.5"}, ["--lr", "3e-4"]))
    for arm, env, extra in arms:
        ck = f"ckpt/AD_{arm}_s{s}.pt"
        J.append((f"AD_{arm}_s{s}", env, B + AD + extra + ["--seed", str(s), "--init", base, "--out", "runs/plan16.jsonl", "--tag", f"AD_{arm}_s{s}", "--save", ck], [base]))
        se = {k: v for k, v in env.items() if k in ("GCSR", "GCSR_K", "GCSR_NEW")}
        J.append((f"sc_ad_{arm}_s{s}", se, B + S9 + EV + ["--load", ck, "--tokloss_out", f"tokloss/p16_ad_{arm}_s{s}.npz"], [ck]))
J.sort(key=lambda j: (not j[0].startswith("GC_"), j[0].startswith("sc_drop")))  # bases first, then adding arms and their scoring, deletion scoring last
def mem():
    t = 0
    for pid in subprocess.run(["pgrep", "-f", "subj_moe.py"], capture_output=True, text=True).stdout.split():
        m = subprocess.run(["top", "-l", "1", "-pid", pid, "-stats", "mem"], capture_output=True, text=True).stdout.split()[-1:]
        v = re.match(r"([0-9.]+)([KMG])", m[0]) if m else None
        if v: t += float(v.group(1)) * {"K": 1 / 1024, "M": 1, "G": 1024}[v.group(2)]
    return t
log = open("runs/plan16_q.log", "a")
def say(m): log.write(time.strftime("%m-%d %H:%M ") + m + "\n"); log.flush()
run, done, order = {}, set(), []
outp = lambda a: a[a.index("--save") + 1] if "--save" in a else a[a.index("--tokloss_out") + 1]
for n, env, a, needs in J:
    if os.path.exists(outp(a)): done.add(n); say(f"{n} already done")
say("queue started")
while len(done) < len(J):
    for n, p in list(run.items()):
        if p.poll() is not None:
            del run[n]; done.add(n); say(f"done {n}" if p.returncode == 0 else f"FAILED {n} (exit {p.returncode}); see runs/{n}.log")
    order = [n for n in order if n in run]
    if mem() > 11200 and order:
        n = order.pop(); run.pop(n).kill(); say(f"memory over 11.2 GB: stopped {n}, requeued")
    for n, env, a, needs in J:
        if n in done or n in run or len(run) >= 3 or not all(os.path.exists(f) for f in needs): continue
        if mem() + 3300 > 11000: break
        e = dict(os.environ, BUCKET="1", EVAL_BS="8", PYTORCH_MPS_HIGH_WATERMARK_RATIO="0.09", PYTORCH_MPS_LOW_WATERMARK_RATIO="0.07", **env)
        run[n] = subprocess.Popen([PY, "subj_moe.py", *a], stdout=open(f"runs/{n}.log", "w"), stderr=subprocess.STDOUT, env=e, start_new_session=True)
        order.append(n); say(f"start {n}"); time.sleep(60)
    time.sleep(20)
say("queue finished"); open("runs/plan16_done", "w").close()
