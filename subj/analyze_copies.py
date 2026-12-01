# Patterns in the subject-copy runs (runs/time.jsonl, timemid.jsonl, timefull.jsonl): per-subject gain, what each copy
# loses on the other subjects, subject distinctness (unigram KL to all subjects), and gain against base loss.
import json, numpy as np
R = {}
for f in ('runs/time.jsonl', 'runs/timemid.jsonl', 'runs/timefull.jsonl'):
    for l in open(f):
        r = json.loads(l); R[r['tag']] = r
S = list(R['TQ_d384_s0']['loss_by_subject'])
sets = [('TQ_d384_s0', 'TQ_branch_s0', 'tiny d384 s0'), ('TQ_d384_s1', 'TQ_branch_s1', 'tiny d384 s1'), ('TQ_d768_s0', 'TQ_branch768_s0', 'tiny d768'),
        ('TQ_d3072_s0', 'TQ_branch3072_s0', 'tiny d3072'), ('TM_d384', 'TM_d384_branch', 'mid d384 s0'), ('TM1_d384', 'TM1_d384_branch', 'mid d384 s1'),
        ('TM_d768', 'TM_d768_branch', 'mid d768 s0'), ('TM1_d768', 'TM1_d768_branch', 'mid d768 s1'), ('TM_d3072', 'TM_d3072_branch', 'mid d3072 s0'),
        ('TM1_d3072', 'TM1_d3072_branch', 'mid d3072 s1'), ('TM_m8', 'TM_m8_branch', 'mid m8 s0'), ('TM1_m8', 'TM1_m8_branch', 'mid m8 s1'),
        ('TM_m88', 'TM_m88_branch', 'mid m88 s0'), ('TM1_m88', 'TM1_m88_branch', 'mid m88 s1'), ('TF_d512', 'TF_d512_branch', 'full d512'),
        ('TF_d2048', 'TF_d2048_branch', 'full d2048'), ('TF_m8', 'TF_m8_branch', 'full m8 s0'), ('TF1_m8', 'TF1_m8_branch', 'full m8 s1'),
        ('TF1_d2048', 'TF1_d2048_branch', 'full d2048 s1')]
G, Ms, labs, wins, tot = [], [], [], 0, 0
print(' ' * 16, ' '.join(f'{s[:5]:>6}' for s in S), '  base   gain  other')
for b, p, lab in sets:
    if b not in R or f'{p}_7' not in R: continue
    base = np.array([R[b]['loss_by_subject'][s] for s in S])
    M = np.array([[R[f'{p}_{i}']['loss_by_subject'][s] for s in S] for i in range(8)]) - base[None]  # M[i,j]: copy i's change on subject j
    own = -np.diag(M); off = (M.sum() - np.trace(M)) / 56
    G.append(own); Ms.append(M); labs.append(lab); wins += (own > 0).sum(); tot += 8
    print(f'{lab:16}', ' '.join(f'{g:6.3f}' for g in own), f' {R[b]["loss_nat"]:.3f}  {own.mean():.3f}  {off:+.3f}')
G = np.array(G); print('copies better on', wins, 'of', tot)
print('mean gain by subject', dict(zip(S, G.mean(0).round(3))))
Md = np.mean([m for m, l in zip(Ms, labs) if ' d' in l], 0)
print('change in loss, dense average (rows: copy trained on; columns: subject scored)'); print(' ' * 8, ' '.join(f'{s[:5]:>6}' for s in S))
for i, s in enumerate(S): print(f'{s[:7]:8}', ' '.join(f'{v:+6.2f}' for v in Md[i]))
dg = np.mean([g.mean() for g, l in zip(G, labs) if ' d' in l]); do = (Md.sum() - np.trace(Md)) / 56
print(f'dense: own gain {dg:.3f}, damage elsewhere {do:.3f}, break-even subject accuracy {do / (do + dg):.2f}')
V = json.load(open('data/meta.json'))['vocab']
cnt = [np.bincount(np.load(f'data/{s}_train.npy').astype(np.int64), minlength=V) + 1.0 for s in S]
g = sum(cnt) / sum(c.sum() for c in cnt); kl = np.array([(c / c.sum() * np.log(c / c.sum() / g)).sum() for c in cnt])
print('distinctness (KL to all subjects)', dict(zip(S, kl.round(3))), 'corr with gain', np.corrcoef(kl, G.mean(0))[0, 1].round(2))
for size in ('tiny', 'mid', 'full'):
    pts = {}
    for (b, p, lab), own in zip([s for s in sets if s[2] in labs], G):
        if lab.startswith(size): pts.setdefault(lab.split()[1], []).append((R[b]['loss_nat'], own.mean()))
    x = np.array([np.mean([a for a, _ in v]) for v in pts.values()]); y = np.array([np.mean([c for _, c in v]) for v in pts.values()])
    a, c = np.polyfit(x, y, 1); print(f'{size}: gain = {a:.3f} * (base loss - {-c / a:.3f}), r = {np.corrcoef(x, y)[0, 1]:.3f}, bases {list(pts)}')
