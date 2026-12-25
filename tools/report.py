"""Paired evaluation with an exact two-sided sign permutation by independent seed."""

from collections import Counter, defaultdict
import argparse
import json
import math
import os
from pathlib import Path


def load(path, mode):
    panel = json.loads((path / "panel.json").read_text())
    if panel["name"] not in ("dev", "blind", "confirm", "smoke") or panel["lineups"] != ["DEFECT"]:
        raise ValueError("evaluation panel required")
    data = json.loads((path / panel["name"] / (path.name + ".json")).read_text())
    if data["policy"]["mode"] != mode or data["partial"]:
        raise ValueError("wrong policy or partial run")
    expected = {(s, a) for s in panel["seeds"] for a in panel["ascensions"]}
    episodes = {}
    for row in data["episodes"]:
        key = (row["seed"], row["ascension"])
        if (
            key in episodes
            or row["lineup"] != "DEFECT"
            or (row["version_first"], row["version_last"]) != (31332, 31332)
        ):
            raise ValueError("duplicate or unexpected record")
        if row["result"] not in ("win", "loss"):
            raise ValueError(f"invalid episode {key}, investigate technical failures")
        if row["result"] == "win" and row["bosses_won"] < (4 if key[1] == 10 else 3):
            raise ValueError("win without the required bosses")
        episodes[key] = row
    if expected != episodes.keys():
        raise ValueError("missing or extra episodes")
    return episodes


def exact(differences):
    # A shared seed across several levels counts as one cluster. For one
    # level per seed this reduces to the exact two-sided McNemar test.
    total = abs(sum(differences))
    counts = Counter({0: 1})
    for d in differences:
        if not d:
            continue
        nxt = Counter()
        for balance, n in counts.items():
            nxt[balance + d] += n
            nxt[balance - d] += n
        counts = nxt
    return sum(n for d, n in counts.items() if abs(d) >= total) / sum(counts.values())


def wilson(w, n):
    p = w / n
    z = 1.95996398454
    mid = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round(100 * (mid + s * half) / (1 + z * z / n), 2) for s in (-1, 1)]


def compare(base, hybrid):
    if not base or base.keys() != hybrid.keys():
        raise ValueError("expected identical, nonempty panels")
    count = [0] * 4
    by_seed = defaultdict(int)
    for key, row in base.items():
        a = int(row["result"] == "win")
        b = int(hybrid[key]["result"] == "win")
        count[2 * a + b] += 1
        by_seed[key[0]] += b - a
    n = len(base)
    a, b = count[2] + count[3], count[1] + count[3]
    p = exact(list(by_seed.values()))
    return dict(
        games=n,
        seeds=len(by_seed),
        baseline=a,
        hybrid=b,
        gains=count[1],
        losses=count[2],
        delta_pp=round(100 * (b - a) / n, 3),
        p_two_sided=p,
        superior=b > a and p < 0.05,
        hybrid_ci95=wilson(b, n) if n == len(by_seed) else None,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline")
    ap.add_argument("hybrid")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    root = Path(os.environ["TAER_HOME"]) / "runs"
    a, b = load(root / args.baseline, "base"), load(root / args.hybrid, "hybrid")
    report = {
        "all": compare(a, b),
        "levels": {},
        "guard": json.loads((root / args.hybrid / "args.json").read_text()).get("guard", False),
    }
    for level in sorted({k[1] for k in a}):
        aa, bb = ({k: v for k, v in d.items() if k[1] == level} for d in (a, b))
        report["levels"][str(level)] = compare(aa, bb)
    report["pairs"] = [
        dict(
            seed=k[0],
            ascension=k[1],
            base=a[k]["result"],
            hybrid=b[k]["result"],
            base_floor=a[k]["floor"],
            hybrid_floor=b[k]["floor"],
        )
        for k in sorted(a)
    ]
    if args.json:
        args.json.parent.mkdir(exist_ok=True, parents=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["all"]))
    for level, val in report["levels"].items():
        print(f"A{level}  {val['baseline']} -> {val['hybrid']} / {val['games']}")


if __name__ == "__main__":
    main()
