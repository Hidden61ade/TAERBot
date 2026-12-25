"""Fit a treatment-effect model from randomized public trajectories."""

import argparse
import json
import math
from pathlib import Path
import zlib

import numpy as np
import torch
from torch.nn import functional as F
from risk import RiskNet, Shadow, correction
from play import HOME, RECORD


def samples(folder, shadow):
    args = json.loads((folder / "args.json").read_text())
    if (args["mode"], args["split"]) != ("collect", "train"):
        raise ValueError("only randomized training trajectories are allowed")
    result = folder / "train" / (folder.name + ".episodes.jsonl")
    summary = json.loads((folder / "train" / (folder.name + ".json")).read_text())
    if summary["partial"] or any(d["result"] not in ("win", "loss") for d in summary["episodes"]):
        raise ValueError("training data contains incomplete games")
    for line in result.read_text().splitlines():
        row = json.loads(line)
        if row["result"] not in ("win", "loss"):
            raise ValueError("invalid training record")
        key = (row["seed"], row["ascension"])
        path = folder / f"{key[0]}-{key[1]}.bin"
        records = []
        with path.open("rb") as file:
            while header := file.read(RECORD.size):
                size, logit, gap, a, b, pick = RECORD.unpack(header)
                x = shadow(zlib.decompress(file.read(size)), a, b, logit, gap) if size else None
                records.append((x, float(pick == b), logit))
        if len(records) != row["decisions"]:
            raise ValueError(f"incomplete trajectory: {path}")
        values = [1 / (1 + math.exp(-logit)) for _, _, logit in records]
        values.extend([float(row["result"] == "win")] * 32)
        batch = []
        for i, (x, pick, _) in enumerate(records):
            if x is None or np.array_equal(x[:2], x[2:]):
                continue
            # Small horizons get the greatest weight. Terminal wins replace missing future estimates.
            delta = sum(
                w * (values[i + n] - values[i])
                for n, w in [(1, 0.45), (4, 0.30), (12, 0.15), (32, 0.10)]
            )
            collapse = min(values[i + 1 : i + 13]) < values[i] - 0.075
            batch.append((x, pick, np.clip(delta * 12, -2.0, 2.0), float(collapse)))
        yield key, batch


def fit(data, train_idx, val_idx, epochs, device):
    torch.manual_seed(8137)
    model = RiskNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.02)
    x, choice, target, risk = data
    sign = 1 - 2 * choice
    best = (float("inf"), None, 0)

    def loss(idx):
        out = model(x[idx])
        factual = out[torch.arange(len(idx), device=device), choice[idx].long()]
        # Random assignment makes the signed residual an unbiased estimator
        # of the branch contrast. Also regress the observed branch directly.
        contrast = out[:, 0, 0] - out[:, 1, 0]
        y = target[idx]
        return (
            F.smooth_l1_loss(factual[:, 0], y, beta=0.3)
            + 0.25 * F.mse_loss(contrast, 2 * sign[idx] * y)
            + 0.20 * F.binary_cross_entropy_with_logits(factual[:, 1], risk[idx])
        )

    for epoch in range(epochs):
        model.train()
        order = train_idx[torch.randperm(len(train_idx), device=device)]
        for idx in order.split(256):
            opt.zero_grad(set_to_none=True)
            obj = loss(idx)
            if not torch.isfinite(obj):
                raise RuntimeError("nonfinite loss")
            obj.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            value = loss(val_idx).item()
            print(
                f"epoch {epoch + 1:02d} train={loss(train_idx[:4096]).item():.6f} validation={value:.6f}",
                flush=True,
            )
            if value < best[0]:
                best = (
                    value,
                    {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    epoch + 1,
                )
    model.load_state_dict(best[1])
    with torch.no_grad():
        s = correction(model(x[val_idx]))
        alt = (s[:, 1] - s[:, 0]) * 4 > x[val_idx, 0, 31] + 0.045
        alt &= x[val_idx, 0, 31] <= 0.6
        # Randomized evaluation on validation data, relative to always taking the top logit.
        effect = torch.where(alt, -2 * sign[val_idx] * target[val_idx], 0.0).mean().item()
        print(f"val switches {int(alt.sum())}/{len(alt)}, signed proxy gain {effect:.6f}")
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--out", default="risk.pt")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    if args.epochs < 1 or Path(args.out).name != args.out or not args.out.endswith(".pt"):
        ap.error("expected positive epochs and a checkpoint filename")
    dest = HOME / args.out
    if dest.exists():
        raise FileExistsError(dest)
    torch.set_num_threads(2)
    device = "cpu" if args.cpu else "cuda"
    shadow = Shadow()
    rows, labels, seen = [], [], set()
    for folder in args.folders:
        for key, batch in samples(HOME / "runs" / folder, shadow):
            if key in seen:
                raise ValueError(f"duplicate training game {key}")
            seen.add(key)
            rows.extend(batch)
            labels.extend([key[0]] * len(batch))
    # Group all levels of a given seed into the same fold.
    ids = sorted(set(labels))
    val = set(ids[::5])
    train_idx = torch.tensor([i for i, s in enumerate(labels) if s not in val], device=device)
    val_idx = torch.tensor([i for i, s in enumerate(labels) if s in val], device=device)
    if min(len(train_idx), len(val_idx)) == 0:
        raise ValueError("need at least two distinct training seeds")
    data = tuple(
        torch.as_tensor(np.stack(col), dtype=torch.float32, device=device) for col in zip(*rows)
    )
    print(
        f"{device} games={len(seen)}, seeds={len(ids)}, train={len(train_idx)}, val={len(val_idx)}",
        flush=True,
    )
    score, weights, epoch = fit(data, train_idx, val_idx, args.epochs, device)
    ck = {
        "schema": 1,
        "weights": weights,
        "limit": 0.6,
        "scale": 4.0,
        "validation_loss": score,
        "epoch": epoch,
        "train_seeds": sorted(set(ids) - val),
        "validation_seeds": sorted(val),
        "games": len(seen),
        "examples": len(train_idx),
        "validation_examples": len(val_idx),
    }
    tmp = dest.with_suffix(".pt.partial")
    torch.save(ck, tmp)
    tmp.replace(dest)
    print(dest, "best epoch", epoch, "parameters", sum(v.numel() for v in weights.values()))


if __name__ == "__main__":
    main()
