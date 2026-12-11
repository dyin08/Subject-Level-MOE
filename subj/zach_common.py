# Loads Zach's GCSR bundle code (zach_bundle/src/csr, unchanged) for the Mac GPU. Two shims, no change to the arithmetic:
# guard.ROOT points at the bundle, and RoPE angles are computed in float64 on the CPU (the Mac GPU has no float64), then moved.
import sys
from pathlib import Path
import torch
R = Path(__file__).resolve().parent / "zach_bundle"
sys.path.insert(0, str(R / "src"))
from csr import guard
guard.ROOT = R
from csr import model as _m, fgl_model as _fm
from csr import fgl_lib as L  # noqa: E402  (paths read guard.ROOT at import)
_rope = _m.rope_cos_sin
def rope_cos_sin(positions, head_dim, base, dtype):
    c, s = _rope(positions.cpu(), head_dim, base, torch.float32)
    return c.to(device=positions.device, dtype=dtype), s.to(device=positions.device, dtype=dtype)
_m.rope_cos_sin = rope_cos_sin; _fm.rope_cos_sin = rope_cos_sin
FGLConfig, FGLModel = _fm.FGLConfig, _fm.FGLModel
