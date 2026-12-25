"""Validate public scorecards without the game, PyTorch or private logs."""

from pathlib import Path
import hashlib
import json
import struct
import math
from report import compare

ROOT = Path(__file__).resolve().parents[1]


def check_adapter():
    data = (ROOT / "models/risk-v1.taer").read_bytes()
    if (
        hashlib.sha256(data).hexdigest()
        != "000e257f49148b13dfa682807272f03fa23aae7ce0e09a8a1a3a6af09e43dca6"
    ):
        raise ValueError("unexpected risk-v1 weights")
    if len(data) != 196056 or not data.startswith(b"TAERv001"):
        raise ValueError("bad adapter layout")
    if not all(math.isfinite(v[0]) for v in struct.iter_unpack("<f", data[8:])):
        raise ValueError("non-finite adapter")


def check_panel(panel):
    a, b = {}, {}
    for item in panel["pairs"]:
        key = item["seed"], item["ascension"]
        if key in a or not (1 <= key[1] <= 10):
            raise ValueError("duplicate or out-of-range test game")
        for table, label in [(a, "base"), (b, "hybrid")]:
            if item[label] not in ("loss", "win"):
                raise ValueError("invalid outcome")
            table[key] = {"result": item[label]}
    if compare(a, b) != panel["all"]:
        raise ValueError("panel summary differs from pairs")
    levels = {level for _, level in a}
    if {str(level) for level in levels} != set(panel["levels"]):
        raise ValueError("inconsistent levels")
    for level in levels:
        subsets = ({k: v for k, v in scores.items() if k[1] == level} for scores in (a, b))
        if compare(*subsets) != panel["levels"][str(level)]:
            raise ValueError(f"A{level} differs from pairs")
    return {key[0] for key in a}


if __name__ == "__main__":
    check_adapter()
    seen = set()
    ladder = None
    for file in sorted((ROOT / "results").glob("*.json")):
        panel = json.loads(file.read_text(encoding="utf-8"))
        ids = check_panel(panel)
        # The guarded ablation intentionally reuses the same cross-level
        # baseline. It is not a second independent panel.
        baseline = {(p["seed"], p["ascension"]): (p["base"], p["base_floor"]) for p in panel["pairs"]}
        if file.name == "ascensions.json":
            ladder = baseline
        if file.name == "guard-ladder.json":
            if not panel["guard"] or baseline != ladder:
                raise ValueError("ladder ablation must use the original baseline")
        elif seen.intersection(ids):
            raise ValueError(f"{file.name} repeats seeds from another panel")
        seen.update(ids)
        r = panel["all"]
        print(
            f"{file.name}: {r['baseline']} vs {r['hybrid']} of {r['games']}, gains={r['gains']}, regressions={r['losses']}, p={r['p_two_sided']:.4f}"
        )
    if not seen:
        raise ValueError("missing scorecards")
    print(f"Verified {len(seen)} distinct evaluation seeds and the adapter checksum.")
