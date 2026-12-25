"""Export just the locally trained risk adapter and verify a Rust/PyTorch round trip."""

import argparse
from pathlib import Path
import struct
import subprocess
import zlib
import torch
import numpy as np
from risk import RiskNet, Shadow, correction
from play import RECORD, HOME

ROOT = Path(__file__).resolve().parents[1]


def check(model, ck, target, folder, exe):
    inputs = bytearray()
    arrays = []
    picks = []
    shadow = Shadow()
    for file in sorted(folder.glob("*.bin")):
        with file.open("rb") as f:
            while header := f.read(RECORD.size):
                size, logit, gap, a, b, _ = RECORD.unpack(header)
                if size:
                    frame = zlib.decompress(f.read(size))
                    x = shadow(frame, a, b, logit, gap)
                    y = shadow(frame, b, a, logit, gap)
                    np.testing.assert_array_equal(x, np.roll(y, 2, axis=0))
                    inputs.extend(struct.pack("<IIIff", len(frame), a, b, logit, gap))
                    inputs.extend(frame)
                    arrays.append(x)
                    picks.append((a, b, gap))
                if len(arrays) >= 1024:
                    break
        if len(arrays) >= 1024:
            break
    if not arrays:
        raise ValueError("missing trajectory data")
    out = subprocess.run([exe, target], input=inputs, capture_output=True, check=True)
    actual = np.array([[float(x) for x in line.split()] for line in out.stdout.splitlines()])
    with torch.inference_mode():
        ref = correction(model(torch.from_numpy(np.stack(arrays)))).numpy()
    np.testing.assert_allclose(actual[:, :2], ref, rtol=2e-5, atol=5e-6)
    expected = [
        b if gap <= ck["limit"] and (s[1] - s[0]) * ck["scale"] > gap + 0.045 else a
        for s, (a, b, gap) in zip(ref, picks)
    ]
    np.testing.assert_array_equal(actual[:, 2], expected)
    guarded = subprocess.run([exe, target, "--guard"], input=inputs, capture_output=True, check=True)
    decisions = [int(line.split()[2]) for line in guarded.stdout.splitlines()]
    gated = [
        a if x[1, 1] <= 0 or x[3, 2] > x[1, 2] else chosen
        for x, (a, _, _), chosen in zip(arrays, picks, expected)
    ]
    np.testing.assert_array_equal(decisions, gated)
    print(f"{len(ref)} matches, max score error {np.abs(ref - actual[:, :2]).max():.3g}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="risk.pt")
    ap.add_argument("--out", type=Path, default=ROOT / "models/risk-v1.taer")
    ap.add_argument("--folder", default="train1")
    ap.add_argument("--exe", type=Path, default=ROOT / "target/release/taer-score.exe")
    args = ap.parse_args()
    ck = torch.load(HOME / args.model, map_location="cpu", weights_only=True)
    model = RiskNet().eval()
    model.load_state_dict(ck["weights"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    buf = struct.pack("<8sff", b"TAERv001", ck["limit"], ck["scale"])
    buf += b"".join(v.detach().numpy().astype("<f4").tobytes() for v in model.parameters())
    tmp = args.out.with_suffix(".partial")
    tmp.write_bytes(buf)
    check(model, ck, tmp, HOME / "runs" / args.folder, args.exe)
    tmp.replace(args.out)


if __name__ == "__main__":
    main()
