"""A permutation-equivariant, two-action residual model over public shadow projections."""

import ctypes as c
from pathlib import Path
import struct
import numpy as np
import torch
from torch import nn


class Shadow:
    def __init__(self):
        path = Path(__file__).resolve().parents[1] / "target/release/taerbot.dll"
        self.dll = c.CDLL(str(path))
        self.fn = self.dll.taer_features
        self.fn.argtypes = [
            c.c_char_p,
            c.c_size_t,
            c.c_size_t,
            c.c_size_t,
            c.c_float,
            c.c_float,
            c.c_void_p,
        ]
        self.fn.restype = c.c_int

    def __call__(self, data, a, b, logit, gap):
        out = np.empty((4, 32), np.float32)
        ret = self.fn(bytes(data), len(data), a, b, logit, gap, out.ctypes.data)
        if ret != 0:
            raise ValueError(f"unsupported observation or action pair ({ret})")
        return out


class Block(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.ff = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim)
        )

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, n, 3, 4, d // 4).permute(2, 0, 3, 1, 4).unbind()
        h = nn.functional.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, d)
        x = x + self.proj(h)
        return x + self.ff(x)


class RiskNet(nn.Module):
    """Shared action/afterstate embedding; the same scoring head sees both branches.

    Outputs per branch: short-term change in win probability, deterioration risk logit.
    No ID, seed, future or teacher rank enters either branch.
    """

    def __init__(self):
        super().__init__()
        d = 48
        self.embed = nn.Linear(32, d)
        self.pair = nn.Linear(2 * d, d)
        self.encoder = nn.Sequential(Block(d), Block(d), nn.LayerNorm(d))
        self.head = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, 2))

    def forward(self, x):
        x = self.embed(x).reshape(-1, 2, 2, 48)
        shared = self.pair(x.flatten(2))
        x = x + shared.unsqueeze(2)
        z = self.encoder(x.flatten(1, 2))
        return self.head(z.reshape(-1, 2, 96))


def correction(output):
    # Downweight actions associated with large value collapses.
    return output[..., 0] - 0.55 * output[..., 1].sigmoid()


def load_adapter(file):
    if file.suffix != ".taer":
        return torch.load(file, map_location="cpu", weights_only=True)
    raw = file.read_bytes()
    if len(raw) != 196056 or raw[:8] != b"TAERv001":
        raise ValueError("invalid risk file")
    limit, scale = struct.unpack_from("<ff", raw, 8)
    values = torch.from_numpy(np.frombuffer(raw, dtype="<f4", offset=16).copy())
    if not torch.isfinite(values).all() or not 0 <= limit <= 1.5 or not 0 < scale <= 100:
        raise ValueError("invalid risk parameters")
    model = RiskNet()
    nn.utils.vector_to_parameters(values, model.parameters())
    return {"schema": 1, "limit": limit, "scale": scale, "weights": model.state_dict()}


class Reranker:
    def __init__(self, file):
        ck = load_adapter(file)
        if ck["schema"] != 1:
            raise ValueError("unknown adapter")
        self.shadow = Shadow()
        self.limit = ck["limit"]
        self.scale = ck["scale"]
        model = RiskNet().eval()
        model.load_state_dict(ck["weights"])
        self.net = torch.jit.freeze(torch.jit.trace(model, torch.zeros(1, 4, 32)))

    @torch.inference_mode()
    def choose(self, data, a, b, logit, gap, *, guard=False):
        if gap > self.limit:
            return a
        x = self.shadow(data, a, b, logit, gap)
        if guard and (x[1, 1] <= 0 or x[3, 2] > x[1, 2]):
            return a
        # Only compare genuine alternatives. Equal projections have no usable signal.
        if np.array_equal(x[:2], x[2:]):
            return a
        scores = correction(self.net(torch.from_numpy(x[None])))[0]
        gain = (scores[1] - scores[0]).item()
        # Cap deviations and require a minimum margin, even at a teacher tie.
        return b if self.scale * gain > gap + 0.045 else a
