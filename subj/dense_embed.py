"""Frozen dense LM (ckpt/dense_s0.pt) as a window embedder: mean residual stream after block `layer`, L2-normalised."""
import torch, torch.nn.functional as F


class DenseEmbed:
    def __init__(s, path, dev, heads=4, layer=-1):
        s.sd = {k: v.to(dev).float() for k, v in torch.load(path, map_location="cpu").items()}
        s.L = len({k.split(".")[1] for k in s.sd if k.startswith("blocks.")}); s.heads = heads
        s.layer = layer if layer >= 0 else s.L - 1

    @torch.no_grad()
    def __call__(s, x):  # x [B, n] token ids -> [B, d]
        W = s.sd; B, n = x.shape
        h = W["emb.weight"][x] + W["pos.weight"][:n]
        for i in range(s.layer + 1):
            p = f"blocks.{i}."; d = h.shape[-1]
            a = F.layer_norm(h, (d,), W[p + "ln1.weight"], W[p + "ln1.bias"])
            q, k, v = F.linear(a, W[p + "qkv.weight"], W[p + "qkv.bias"]).view(B, n, 3, s.heads, d // s.heads).permute(2, 0, 3, 1, 4)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, n, d)
            h = h + F.linear(a, W[p + "proj.weight"], W[p + "proj.bias"])
            a = F.layer_norm(h, (d,), W[p + "ln2.weight"], W[p + "ln2.bias"])
            h = h + F.linear(F.gelu(F.linear(a, W[p + "ff.l1.weight"], W[p + "ff.l1.bias"])), W[p + "ff.l2.weight"], W[p + "ff.l2.bias"])
        z = h.mean(1)
        return z / z.norm(dim=1, keepdim=True).clamp_min(1e-9)
