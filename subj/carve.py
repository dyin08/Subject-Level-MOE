# plan5: carve per-subject 8-expert models out of the 30,000-step MoE 88 (ckpt/LT_m88_30k.pt).
# Reads the kept-expert lists that PRUNE=8 printed (each subject's 8 most-used experts per layer, counted on 256 of its training
# windows) and writes ckpt/CARVE_init_s{s}.pt: an ordinary MoE-8 state dict (same keys and shapes as ckpt/LT_m8_30k.pt) holding
# those experts' w1 / w2 and router rows, with attention, embeddings and the label table copied unchanged.
import ast, sys, torch
log = open(sys.argv[1]).read()
line = [l for l in log.splitlines() if l.startswith("PRUNE 8 kept per subject and layer:")][-1]
keep = ast.literal_eval(line.split(":", 1)[1].strip())          # [subject][layer] -> 8 expert ids
src = torch.load(sys.argv[2] if len(sys.argv) > 2 else "ckpt/LT_m88_30k.pt", map_location="cpu")  # optional: source MoE-88 checkpoint
ref = torch.load("ckpt/LT_m8_30k.pt", map_location="cpu")
for s, kp in enumerate(keep):
    sd = {}
    for k, v in src.items():
        if k.endswith((".ff.w1", ".ff.w2", ".ff.router.weight")):
            l = int(k.split(".")[1]); sd[k] = v[torch.tensor(kp[l])].clone()
        else: sd[k] = v.clone()
    assert sd.keys() == ref.keys() and all(sd[k].shape == ref[k].shape for k in sd), "carved dict does not match a MoE-8 checkpoint"
    torch.save(sd, (sys.argv[3] if len(sys.argv) > 3 else "ckpt/CARVE_init_s") + f"{s}.pt")  # optional argv[3]: output prefix
    print("subject", s, "layers' kept experts", kp)
