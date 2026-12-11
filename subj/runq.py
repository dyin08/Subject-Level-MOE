#!/opt/anaconda3/bin/python3
# runq.py (12-07 16:45; named so it cannot shadow the standard `queue` module, which torch imports): one resumable queue for plan.md stages 0-3. It replaces plan6c_q.sh, plan7_q.sh, plan8_q.sh, plan9_q.sh and
# plan10_q.sh with the same commands, recipes and registered predictions (see those scripts' headers). Why: five runs at once used about
# 19 GB (cap 10 GB) and ran no faster than two, because the M3 GPU is saturated by two.
# - At most N runs at once (N read from runs/slots every loop, default 2), highest priority first: plan 6, 7, 8, 9, 10.
# - A job is done when its output exists and no process is still writing it; finished work is never redone. Runs that were already
#   going when the queue started are found by their --tag / --tokloss_out and waited for, not restarted.
# - A run that ends without its output is retried up to twice, with a larger GPU memory allowance.
# - Runs on battery too (12-07 18:55, the user's call). Writing "pause" to runs/battery makes it pause running jobs (SIGSTOP) and start
#   nothing while on battery, as it did before. Every loop it resumes (SIGCONT) any job it is allowed to run, including runs paused
#   by an earlier copy of the queue.
# - Gates are decided by their scripts once their inputs exist: plan 9's branch (plan9_gate.py), plan 10's part (plan10_gate.py),
#   the grown rival's learning rate on seed 1.
# Log: runs/queue.log. Usage: ./runq.py (run) | ./runq.py --dry (show job states and exit).
import os, re, sys, time, signal, subprocess
os.chdir(os.path.dirname(os.path.abspath(__file__)))
PY = "/opt/anaconda3/bin/python3"
T = "--d 128 --layers 2 --heads 4 --T 128 --bs 16 --cl_embed lab8 --hid 384 --ffn moe".split()
C = T + "--eval_seqs 128 --out runs/_test.jsonl --tag _tl".split()
FW = "--layers 2 --d 256 --T 256 --bs 24 --hid 512 --heads 4 --ffn moe --experts 8 --cl_embed lab8".split()
CF = FW + "--eval_seqs 128 --out runs/_test.jsonl --tag _tl".split()
WM = [("0.15", "0.12"), ("0.2", "0.16"), ("0.2", "0.16")]  # GPU memory allowance by attempt (x 17.8 GB); two slots stay under 10 GB
DRY = "--dry" in sys.argv

def log(msg):
    line = time.strftime("%m-%d %H:%M ") + msg
    if DRY: print(line); return
    with open("runs/queue.log", "a") as f: f.write(line + "\n")

class Job:
    def __init__(s, name, args, done, deps=(), env=None, out=None, slot=True, prio=0, wm=0, post=None):
        s.name, s.args, s.done, s.deps, s.env, s.out = name, [str(a) for a in args], list(done), list(deps), dict(env or {}), out
        s.slot, s.prio, s.wm, s.post = slot, prio, wm, post
        s.proc, s.tries, s.failed, s.finished = None, 0, False, False
        tag = s.args[s.args.index("--tag") + 1] if "--tag" in s.args else None
        tl = s.args[s.args.index("--tokloss_out") + 1] if "--tokloss_out" in s.args else None
        s.pat = re.compile(re.escape("--tokloss_out " + tl) + r"(\s|$)") if tl else re.compile(re.escape("--tag " + tag) + r"(\s|$)") if tag and tag != "_tl" else None

JOBS, GENS, BY_OUT = [], [], {}
def add(j):
    if any(k.name == j.name for k in JOBS): return
    JOBS.append(j)
    for o in j.done: BY_OUT.setdefault(o, j)

def train(tag, args, prio, done_extra=(), deps=(), env=None, out=None, big=False):
    add(Job(tag, [PY, "subj_moe.py", *args, "--save", f"ckpt/{tag}.pt", "--tag", tag], [f"ckpt/{tag}.pt", *done_extra], deps, env,
            out or f"runs/{tag}.log", prio=prio, wm=1 if big else 0))
def score(name, base, experts, ckpt, prio, env=None, rm=False, log_to="runs/queue_score.log", big=False):
    add(Job("score:" + name, [PY, "subj_moe.py", *base, "--experts", experts, "--load", ckpt, "--tokloss_out", f"tokloss/{name}.npz"],
            [f"tokloss/{name}.npz"], [ckpt], env, log_to, prio=prio, wm=1 if big else 0, post=(lambda: os.remove(ckpt)) if rm else None))
def script(name, cmd, done, deps, prio):
    add(Job(name, ["zsh", "-c", cmd], [done], deps, slot=False, prio=prio, out="runs/queue_score.log"))
def pair_tf(tag, args, name, base, experts, prio, rm=False, env=None, deps=(), big=False, out=None):
    """A training run and its scoring; the run counts as done once its scores exist (its checkpoint may be deleted)."""
    train(tag, args, prio, done_extra=[f"tokloss/{name}.npz"], deps=deps, env=env, big=big, out=out)
    score(name, base, experts, f"ckpt/{tag}.pt", prio, env=env, rm=rm, big=big)

# ---- plan 6 (stage 0): seed 1 of the real-text claims ----
B1 = T + ["--seed", "1", "--out", "runs/seed1.jsonl"]
train("LT_m88_30k_s1", B1 + ["--experts", "88", "--steps", "30000"], 10)
pair_tf("CAP_m88gen_s1", B1 + "--experts 88 --init ckpt/LT_m88_30k_s1.pt --lr 1e-3 --steps 60000 --spliced_frac 0".split(),
        "lib_cap_m88gen_s1", C, 88, 10, deps=["ckpt/LT_m88_30k_s1.pt"])
for s in range(8):
    pair_tf(f"CAP_m8sub{s}_s1", B1 + f"--experts 8 --init ckpt/LT_m8_30k_s1.pt --lr 1e-3 --steps 7500 --train_subj {s}".split(),
            f"lib_cap_m8sub{s}_s1", C, 8, 11)
pair_tf("CAP_m8gen_s1", B1 + "--experts 8 --init ckpt/LT_m8_30k_s1.pt --lr 1e-3 --steps 60000 --spliced_frac 0".split(),
        "lib_cap_m8gen_s1", C, 8, 12)
add(Job("score:carve30k_k8_noft_s1", [PY, "subj_moe.py", *C, "--experts", "88", "--load", "ckpt/LT_m88_30k_s1.pt", "--tokloss_out",
        "tokloss/carve30k_k8_noft_s1.npz"], ["tokloss/carve30k_k8_noft_s1.npz"], ["ckpt/LT_m88_30k_s1.pt"], {"UNPAD": "3", "PRUNE": "8"},
        "runs/carve_k8_noft_s1.log", prio=12, wm=1))
script("carve_s1", f"{PY} carve.py runs/carve_k8_noft_s1.log ckpt/LT_m88_30k_s1.pt ckpt/CARVE_init_s1_ >> runs/plan6_q.log 2>&1",
       "ckpt/CARVE_init_s1_7.pt", ["tokloss/carve30k_k8_noft_s1.npz"], 12)
for s in range(8):
    pair_tf(f"CARVE_sub{s}_s1", B1 + f"--experts 8 --init ckpt/CARVE_init_s1_{s}.pt --lr 1e-3 --steps 7500 --train_subj {s}".split(),
            f"lib_carve_sub{s}_s1", C, 8, 13, deps=["ckpt/CARVE_init_s1_7.pt"])
P6 = [f"tokloss/lib_cap_m8sub{s}_s1.npz" for s in range(8)] + [f"tokloss/lib_carve_sub{s}_s1.npz" for s in range(8)] + \
     ["tokloss/lib_cap_m8gen_s1.npz", "tokloss/lib_cap_m88gen_s1.npz"]
script("an:plan6", f"{PY} seed1_an.py > runs/seed1_an.log 2>&1 && touch runs/plan6_done", "runs/plan6_done", P6, 14)

# ---- plan 7 (stage 0): the subject step on top of MoE 88 ----
for seed, sfx, init, out in ((0, "1e-3", "ckpt/LT_m88_30k.pt", "runs/cap2.jsonl"), (1, "s1", "ckpt/LT_m88_30k_s1.pt", "runs/seed1.jsonl")):
    for s in range(8):
        pair_tf(f"CAP_m88sub{s}_{sfx}", T + ["--seed", seed, "--out", out] + f"--experts 88 --init {init} --lr 1e-3 --steps 7500 --train_subj {s}".split(),
                f"lib_cap_m88sub{s}_{sfx}", C, 88, 20 + seed, deps=[init])
P7 = [f"tokloss/lib_cap_m88sub{s}_{x}.npz" for x in ("1e-3", "s1") for s in range(8)] + ["tokloss/lib_cap_m88gen_s1.npz"]
script("an:plan7", f"{PY} plan7_an.py > runs/plan7_an.log 2>&1 && touch runs/plan7_done", "runs/plan7_done", P7, 22)

# ---- plan 8 (stage 1): which part should be subject-level ----
B8 = T + ["--seed", "0", "--out", "runs/plan8.jsonl"]
P8 = []
def p8(b, E, prio, lrs, parts):
    for lr in lrs:
        pair_tf(f"P8_{b}_gen_{lr}", B8 + f"--experts {E} --init ckpt/CAP_{b}gen_1e-3.pt --lr {lr} --steps 20000 --spliced_frac 0".split(),
                f"p8_{b}_gen_{lr}", C, E, prio); P8.append(f"tokloss/p8_{b}_gen_{lr}.npz")
    for p in parts:
        for s in range(8):
            pair_tf(f"P8_{b}_{p}{s}", B8 + f"--experts {E} --init ckpt/CAP_{b}gen_1e-3.pt --lr 1e-3 --steps 2500 --train_subj {s}".split(),
                    f"p8_{b}_{p}{s}", C, E, prio, rm=(b == "m88"), env=None if p == "full" else {"TRAINONLY": p}); P8.append(f"tokloss/p8_{b}_{p}{s}.npz")
p8("m88", 88, 30, ("1e-3", "3e-4"), ("trunk", "emb"))
p8("m8", 8, 31, ("1e-3", "3e-4"), ("trunk", "emb", "ffn", "attn", "full"))
p8("m88", 88, 32, (), ("attn",))
script("an:plan8", f"{PY} plan8_an.py > runs/plan8_an.log 2>&1 && touch runs/plan8_done", "runs/plan8_done", P8, 33)

# ---- label-free chooser, seed 1 (stage 2, either branch) ----
for k in range(8):
    score(f"lf_m8sub{k}_s1", C, 8, f"ckpt/CAP_m8sub{k}_s1.pt", 34, env={"EVALLAB": f"tokloss/evallab_const{k}_T128.npy"})
score("lf_m8gen_s1", C, 8, "ckpt/CAP_m8gen_s1.pt", 34, env={"EVALLAB": "tokloss/evallab_unigram_T128.npy"})
score("lf_m88gen_s1", C, 88, "ckpt/CAP_m88gen_s1.pt", 34, env={"EVALLAB": "tokloss/evallab_unigram_T128.npy"})
script("an:lf_s1", f"{PY} lf_an.py s1 > runs/lf_s1.log 2>&1", "runs/lf_s1.log",
       [f"tokloss/lf_m8sub{k}_s1.npz" for k in range(8)] + ["tokloss/lf_m8gen_s1.npz", "tokloss/lf_m88gen_s1.npz"] + P6, 34)

# ---- plan 9 (stage 2): gate, then claim B or Wikipedia ----
def gen_plan9():
    out = subprocess.run([PY, "plan9_gate.py"], capture_output=True, text=True).stdout
    open("runs/plan9_gate.log", "w").write(out); _, part, glr = out.strip().splitlines()[-1].split()
    log(f"plan 9 gate: part={part} generalist lr={glr}")
    if part != "none":
        E2 = 113 if part == "trunk" else 107
        b0, b1 = T + ["--seed", "0", "--out", "runs/plan9.jsonl"], T + ["--seed", "1", "--out", "runs/plan9.jsonl"]
        pair_tf("P9_m88_gen_s1", b1 + f"--experts 88 --init ckpt/CAP_m88gen_s1.pt --lr {glr} --steps 20000 --spliced_frac 0".split(),
                "p9_m88_gen_s1", C, 88, 35, deps=["ckpt/CAP_m88gen_s1.pt"])
        for s in range(8):
            pair_tf(f"P9_m88_{part}{s}_s1", b1 + f"--experts 88 --init ckpt/CAP_m88gen_s1.pt --lr 1e-3 --steps 2500 --train_subj {s}".split(),
                    f"p9_m88_{part}{s}_s1", C, 88, 35, rm=True, env={"TRAINONLY": part}, deps=["ckpt/CAP_m88gen_s1.pt"])
        for lr in ("1e-3", "3e-4"):
            pair_tf(f"P9_grow{E2}_{lr}_s0", b0 + f"--experts {E2} --init ckpt/CAP_m88gen_1e-3.pt --lr {lr} --steps 20000 --spliced_frac 0".split(),
                    f"p9_grow{E2}_{lr}_s0", C, E2, 36)
        pair_tf(f"P9_scr{E2}_s0", b0 + f"--experts {E2} --steps 110000 --spliced_frac 0".split(), f"p9_scr{E2}_s0", C, E2, 36)
        def gen_grow_s1():
            import numpy as np
            m = {lr: np.load(f"tokloss/p9_grow{E2}_{lr}_s0.npz")["loss"].mean() for lr in ("1e-3", "3e-4")}; lr = min(m, key=m.get)
            log(f"plan 9 grown rival, seed 1 lr: {lr}")
            pair_tf(f"P9_grow{E2}_s1", b1 + f"--experts {E2} --init ckpt/CAP_m88gen_s1.pt --lr {lr} --steps 20000 --spliced_frac 0".split(),
                    f"p9_grow{E2}_s1", C, E2, 36, deps=["ckpt/CAP_m88gen_s1.pt"])
        GENS.append(([f"tokloss/p9_grow{E2}_{lr}_s0.npz" for lr in ("1e-3", "3e-4")], gen_grow_s1))
        need = ["tokloss/p9_m88_gen_s1.npz", f"tokloss/p9_grow{E2}_1e-3_s0.npz", f"tokloss/p9_grow{E2}_3e-4_s0.npz",
                f"tokloss/p9_grow{E2}_s1.npz", f"tokloss/p9_scr{E2}_s0.npz"] + [f"tokloss/p9_m88_{part}{s}_s1.npz" for s in range(8)]
        script("an:plan9", f"{PY} plan9_an.py {part} {E2} > runs/plan9_an.log 2>&1 && touch runs/plan9_done", "runs/plan9_done", need, 37)
    else:
        wenv = {"DATADIR": "data_wiki"}; L = ["--subjects", "en,fr,es,de,it,pt,nl,sv"]
        W, CW = L + T + ["--experts", "8", "--seed", "0", "--out", "runs/plan9w.jsonl"], L + C
        train("P9W_m8_30k", W + ["--steps", "30000"], 35, env=wenv)
        pair_tf("P9W_gen", W + "--init ckpt/P9W_m8_30k.pt --lr 1e-3 --steps 60000 --spliced_frac 0".split(), "p9w_gen", CW, 8, 35,
                env=wenv, deps=["ckpt/P9W_m8_30k.pt"])
        for s in range(8):
            pair_tf(f"P9W_sub{s}", W + f"--init ckpt/P9W_m8_30k.pt --lr 1e-3 --steps 7500 --train_subj {s}".split(), f"p9w_sub{s}", CW, 8, 35,
                    env=wenv, deps=["ckpt/P9W_m8_30k.pt"])
        script("an:plan9", f"{PY} plan9w_an.py > runs/plan9_an.log 2>&1 && touch runs/plan9_done", "runs/plan9_done",
               ["tokloss/p9w_gen.npz"] + [f"tokloss/p9w_sub{s}.npz" for s in range(8)], 37)
GENS.append(([f"tokloss/p8_m88_gen_{lr}.npz" for lr in ("1e-3", "3e-4")] + [f"tokloss/p8_m88_{p}{s}.npz" for p in ("trunk", "emb") for s in range(8)]
             + ["runs/plan6_done"], gen_plan9))

# ---- plan 10 (stage 3): full width ----
F = FW + ["--seed", "0", "--out", "runs/plan10.jsonl"]
train("P10_base", F + ["--steps", "45000"], 40, big=True)
score("p10_base", CF, 8, "ckpt/P10_base.pt", 40, big=True)
for lr in ("1e-3", "3e-4"):
    pair_tf(f"P10_gen_{lr}", F + f"--init ckpt/P10_base.pt --lr {lr} --steps 16000 --spliced_frac 0".split(), f"p10_gen_{lr}", CF, 8, 40,
            deps=["ckpt/P10_base.pt"], big=True)
for s in range(8):
    pair_tf(f"P10_full{s}", F + f"--init ckpt/P10_base.pt --lr 1e-3 --steps 2000 --train_subj {s}".split(), f"p10_full{s}", CF, 8, 41,
            deps=["ckpt/P10_base.pt"], big=True)
def gen_plan10():
    out = subprocess.run([PY, "plan10_gate.py"], capture_output=True, text=True).stdout
    open("runs/plan10_gate.log", "w").write(out); part = out.strip().splitlines()[-1].split()[1]
    log(f"plan 10 part: {part}")
    for s in range(8):
        pair_tf(f"P10_{part}{s}", F + f"--init ckpt/P10_base.pt --lr 1e-3 --steps 2000 --train_subj {s}".split(), f"p10_{part}{s}", CF, 8, 41,
                env={"TRAINONLY": part}, deps=["ckpt/P10_base.pt"], big=True)
    need = ["tokloss/p10_base.npz"] + [f"tokloss/p10_gen_{lr}.npz" for lr in ("1e-3", "3e-4")] + \
           [f"tokloss/p10_{p}{s}.npz" for p in ("full", part) for s in range(8)]
    script("an:plan10", f"{PY} plan10_an.py {part} > runs/plan10_an.log 2>&1 && touch runs/plan10_done", "runs/plan10_done", need, 42)
GENS.append(([f"tokloss/p8_m8_gen_{lr}.npz" for lr in ("1e-3", "3e-4")] + [f"tokloss/p8_m8_{p}{s}.npz" for p in ("trunk", "emb", "ffn", "attn") for s in range(8)],
             gen_plan10))

# ---- plan 11 (stage 3b): plan 10 on seed 1, registered 12-09 18:20 in plan.md ----
F1 = FW + ["--seed", "1", "--out", "runs/plan11.jsonl"]
train("P11_base", F1 + ["--steps", "45000"], 50, big=True)
pair_tf("P11_gen_3e-4", F1 + "--init ckpt/P11_base.pt --lr 3e-4 --steps 16000 --spliced_frac 0".split(), "p11_gen_3e-4", CF, 8, 50,
        deps=["ckpt/P11_base.pt"], big=True)
for s in range(8):
    pair_tf(f"P11_full{s}", F1 + f"--init ckpt/P11_base.pt --lr 1e-3 --steps 2000 --train_subj {s}".split(), f"p11_full{s}", CF, 8, 51,
            deps=["ckpt/P11_base.pt"], big=True)
script("an:plan11", f"{PY} plan11_an.py > runs/plan11_an.log 2>&1 && touch runs/plan11_done", "runs/plan11_done",
       ["tokloss/p11_gen_3e-4.npz"] + [f"tokloss/p11_full{s}.npz" for s in range(8)], 52)

# ---- plan 12 (stage 3c): plan 9 (Wikipedia) on seed 1, registered 12-10 02:15 in plan.md ----
WENV, WL = {"DATADIR": "data_wiki"}, ["--subjects", "en,fr,es,de,it,pt,nl,sv"]
W1, CW1 = WL + T + ["--experts", "8", "--seed", "1", "--out", "runs/plan12.jsonl"], WL + C
train("P12W_m8_30k", W1 + ["--steps", "30000"], 60, env=WENV)
pair_tf("P12W_gen", W1 + "--init ckpt/P12W_m8_30k.pt --lr 1e-3 --steps 60000 --spliced_frac 0".split(), "p12w_gen", CW1, 8, 60,
        env=WENV, deps=["ckpt/P12W_m8_30k.pt"])
for s in range(8):
    pair_tf(f"P12W_sub{s}", W1 + f"--init ckpt/P12W_m8_30k.pt --lr 1e-3 --steps 7500 --train_subj {s}".split(), f"p12w_sub{s}", CW1, 8, 61,
            env=WENV, deps=["ckpt/P12W_m8_30k.pt"])
script("an:plan12", f"{PY} plan12_an.py > runs/plan12_an.log 2>&1 && touch runs/plan12_done", "runs/plan12_done",
       ["tokloss/p12w_gen.npz"] + [f"tokloss/p12w_sub{s}.npz" for s in range(8)], 62)

# ---- plan 13 (plan.md, registered 12-10 06:52): equal disk on Wikipedia, MoE 88 with the Stack Exchange recipe, both seeds ----
for sd in (0, 1):
    W13 = WL + T + ["--experts", "88", "--seed", str(sd), "--out", "runs/plan13.jsonl"]
    train(f"P13W_m88_30k_s{sd}", W13 + ["--steps", "30000"], 64, env=WENV)
    pair_tf(f"P13W_m88gen_s{sd}", W13 + f"--init ckpt/P13W_m88_30k_s{sd}.pt --lr 1e-3 --steps 60000 --spliced_frac 0".split(), f"p13w_m88gen_s{sd}",
            CW1, 88, 64, env=WENV, deps=[f"ckpt/P13W_m88_30k_s{sd}.pt"])
script("an:plan13", f"{PY} plan13_an.py > runs/plan13_an.log 2>&1 && touch runs/plan13_done", "runs/plan13_done",
       ["tokloss/p13w_m88gen_s0.npz", "tokloss/p13w_m88gen_s1.npz"], 65)

# ---- plan 14 (plan.md, registered 12-10 20:06): conflict data, walls + shared expert against a top-2 per-token MoE of equal weights and
#      expert passes (33 experts, TOPK=2, no shared expert), seeds 0-2. One run at a time, after plan 13, to stay under 10 GB. ----
M14 = "--layers 2 --d 256 --T 256 --bs 24 --hid 512 --heads 4 --ffn moe --experts 33 --cl_embed lab8".split()
CE14 = {"CONFLICT": "3796", "UNPAD": "3", "TOPK": "2", "BUCKET": "1"}  # BUCKET=1 (12-11 00:40): fixed shapes; without it host memory grew past 10 GB
prev14 = ["tokloss/p13w_m88gen_s0.npz", "tokloss/p13w_m88gen_s1.npz"]
for sd in (0, 1, 2):
    pair_tf(f"FX33L2K2_flat_c3796_s{sd}", M14 + ["--steps", "9000", "--seed", str(sd), "--out", "runs/conf.jsonl"], f"fx33l2k2_flat_c3796_s{sd}",
            M14 + "--eval_seqs 128 --out runs/_test.jsonl --tag _tl".split(), 33, 70, env=CE14, big=True,
            deps=prev14 if sd < 2 else ["tokloss/fx33l2k2_flat_c3796_s0.npz"])  # two at a time (12-11 01:20): BUCKET=1 runs take 4.4 GB
script("an:plan14", f"{PY} conflict_rep_an.py > runs/plan14_an.log 2>&1 && touch runs/plan14_done", "runs/plan14_done",
       [f"tokloss/fx33l2k2_flat_c3796_s{sd}.npz" for sd in range(3)], 71)

# ---- scheduler ----
def ps():
    out = subprocess.run(["ps", "-Ao", "pid=,command="], capture_output=True, text=True).stdout.splitlines()
    return [(int(l.split(None, 1)[0]), l.split(None, 1)[1]) for l in out if "subj_moe.py" in l or "carve.py" in l]
def pids(j, P):
    if j.proc is not None and j.proc.poll() is None: return [j.proc.pid]
    return [p for p, c in P if j.pat and j.pat.search(c)] if j.pat else []
def producer_done(f):
    j = BY_OUT.get(f)
    return os.path.exists(f) and (j is None or j.finished or not running(j))
RUN_CACHE = {}
def running(j): return bool(RUN_CACHE.get(j.name))
def is_done(j): return not running(j) and any(os.path.exists(o) for o in j.done)
def start(j):
    hi, lo = WM[min(j.wm + j.tries, len(WM) - 1)]
    env = dict(os.environ, PATH="/opt/anaconda3/bin:" + os.environ.get("PATH", ""), PYTORCH_MPS_HIGH_WATERMARK_RATIO=hi,
               PYTORCH_MPS_LOW_WATERMARK_RATIO=lo, EVAL_BS="8", **j.env)
    for k in ("TRAINONLY", "UNPAD", "PRUNE", "EVALLAB", "DATADIR"):
        if k not in j.env: env.pop(k, None)
    f = open(j.out, "a" if j.out in ("runs/queue_score.log", "runs/plan6_q.log") else "w")
    j.proc = subprocess.Popen(j.args, stdout=f, stderr=subprocess.STDOUT, env=env, start_new_session=True); j.tries += 1
    log(f"start {j.name} (attempt {j.tries}, memory {hi})")

paused = set()
if DRY:
    P = ps()
    for j in JOBS: RUN_CACHE[j.name] = pids(j, P)
    for j in sorted(JOBS, key=lambda j: j.prio):
        st = "running" if running(j) else "done" if is_done(j) else "ready" if all(producer_done(d) for d in j.deps) else "waiting"
        print(f"{j.prio:3d} {st:8} {j.name}")
    print("gates pending:", sum(1 for g in GENS), "| slots", open("runs/slots").read().strip() if os.path.exists("runs/slots") else 2)
    sys.exit()
subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
log("queue started")
fired = set()
while True:
    P = ps()
    for j in JOBS: RUN_CACHE[j.name] = pids(j, P)
    for i, (deps, fn) in enumerate(GENS):
        if i not in fired and all(producer_done(d) for d in deps): fired.add(i); fn()
    for j in JOBS:
        if j.proc is not None and j.proc.poll() is not None:
            j.proc = None; RUN_CACHE[j.name] = []
            if any(os.path.exists(o) for o in j.done):
                j.finished = True; log(f"done {j.name}")
                if j.post:
                    try: j.post()
                    except OSError: pass
            elif j.tries >= 3: j.failed = True; log(f"FAILED {j.name} after {j.tries} attempts")
            else: log(f"no output from {j.name}; retrying with more memory")
    on_ac = "AC Power" in subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    live = [p for j in JOBS for p in RUN_CACHE.get(j.name, [])]
    pause_on_batt = os.path.exists("runs/battery") and open("runs/battery").read().strip() == "pause"
    if not on_ac and pause_on_batt:
        for p in live:
            if p not in paused:
                try: os.kill(p, signal.SIGSTOP); paused.add(p)
                except OSError: pass
        time.sleep(30); continue
    for p in live:
        try: os.kill(p, signal.SIGCONT)
        except OSError: pass
    paused.clear()
    slots = int(open("runs/slots").read()) if os.path.exists("runs/slots") else 2
    busy = sum(1 for j in JOBS if j.slot and running(j))
    for j in sorted(JOBS, key=lambda j: j.prio):
        if running(j) or j.failed or is_done(j) or not all(producer_done(d) for d in j.deps): continue
        if j.slot:
            if busy >= slots: continue
            busy += 1
        start(j); RUN_CACHE[j.name] = [j.proc.pid]
    if all(j.failed or is_done(j) for j in JOBS) and len(fired) == len(GENS):
        log("queue finished"); break
    time.sleep(30)
