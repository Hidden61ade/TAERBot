"""Collect randomized trajectories, run a frozen baseline or evaluate the hybrid policy."""

import argparse
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import random
import struct
import time
import zlib

import numpy as np
import torch
from spire.actor import TorchPolicy
from spire.evalpanel import evaluate, load_policy_net, make_panel
from spire.host import real_host_spec
from spire.train import HostSection, make_hosts

HOME = Path(os.environ["TAER_HOME"])
# Each phase uses a separate seed namespace and an independent RNG for interventions.
SPLITS = {"smoke": 4513, "train": 71013, "dev": 84319, "blind": 92831, "confirm": 167029}
RECORD = struct.Struct("<Iffiii")  # compressed bytes, win logit, gap, first, second, executed


class Teacher(TorchPolicy):
    def finish(self, handle):
        out = super().finish(handle)
        self.rows = iter(zip(out.logits, out.pwin_logit))
        return out


class Controller:
    def __init__(self, args, path, teacher):
        self.teacher = teacher
        self.args = args
        self.path = path
        self.logs = {}
        self.rng = {}
        self.count = self.changed = self.candidates = 0
        if args.mode == "hybrid":
            from risk import Reranker

            if args.model == "risk-v1.taer":
                path = Path(__file__).resolve().parents[1] / "models" / args.model
            else:
                path = Path(args.model) if Path(args.model).is_file() else HOME / args.model
            self.policy = Reranker(path)

    def on_job(self, env, job):
        if env in self.logs:
            self.logs.pop(env).close()
        if job is None:
            return
        if self.args.mode == "collect":
            self.logs[env] = (self.path / f"{job.seed}-{job.ascension}.bin").open("xb")
            self.rng[env] = random.Random(f"explore:{job.seed}:{job.ascension}")

    def __call__(self, env, f, sample, scores, banned):
        # Scores are the exact post-mask rows used by the greedy teacher.
        full, win = next(self.teacher.rows)
        if full.ctypes.data != scores.ctypes.data:
            raise RuntimeError("evaluation callback row mismatch")
        self.count += 1
        if self.count % 5000 == 0:
            print("decisions", self.count, "close", self.candidates, "changed", self.changed, flush=True)
        if self.args.mode == "base":
            return None
        a = int(scores.argmax())
        b = int(np.argsort(-scores, kind="stable")[1]) if len(scores) > 1 else a
        gap = float(scores[a] - scores[b]) if a != b else math.inf
        eligible = gap <= 1.5 and f.gvals[0] in (1, 2, 5, 8) and b not in banned
        if eligible:
            self.candidates += 1
        pick = a
        if self.args.mode == "collect":
            if eligible and self.rng[env].random() < 0.5:
                pick = b
            blob = zlib.compress(f.payload, 1) if eligible else b""
            stream = self.logs[env]
            stream.write(RECORD.pack(len(blob), win, gap, a, b, pick))
            if blob:
                stream.write(blob)
        elif eligible:
            pick = self.policy.choose(f.payload, a, b, float(win), gap, guard=self.args.guard)
        self.changed += int(pick != a)
        return pick

    def close(self):
        for stream in self.logs.values():
            stream.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["base", "collect", "hybrid"])
    ap.add_argument("split", choices=SPLITS)
    ap.add_argument("--levels", default="1,2,3,4,5,6,7,8,9,10")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--envs", type=int, default=10)
    ap.add_argument("--name", default="")
    ap.add_argument("--model", default="risk-v1.taer")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--no-graphs", action="store_true")
    ap.add_argument(
        "--guard",
        action="store_true",
        help="Only intervene under incoming HP loss and avoid increasing projected immediate loss",
    )
    args = ap.parse_args()
    if args.guard and args.mode != "hybrid":
        ap.error("--guard requires hybrid")
    if args.mode == "collect" and args.split != "train":
        ap.error("collect only uses train")
    levels = tuple(map(int, args.levels.split(",")))
    if not levels or not all(1 <= a <= 10 for a in levels) or len(set(levels)) != len(levels):
        ap.error("expected unique levels 1..10")
    if min(args.seeds, args.envs) < 1 or args.offset < 0:
        ap.error("invalid panel size")
    panel = make_panel(
        args.split, args.offset + args.seeds, ("DEFECT",), levels, rng_seed=SPLITS[args.split]
    )
    panel = replace(panel, seeds=panel.seeds[args.offset :])
    tag = args.name or args.mode
    if not tag.replace("-", "").replace("_", "").isalnum():
        ap.error("invalid name")
    out = HOME / "runs" / tag
    out.mkdir(parents=True, exist_ok=False)
    (out / "panel.json").write_text(json.dumps(panel.to_dict(), indent=2))
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))
    torch.set_num_threads(2)
    spec = real_host_spec()
    net, tok, version, extra = load_policy_net(
        HOME / "baseline.pt",
        device="cpu" if args.cpu else "cuda",
        vocab_path=spec.vocab,
        catalog_path=spec.catalog,
    )
    tok.config = replace(
        tok.config,
        commit_select=True,
        removal_rule=True,
        removal_ratings=str(HOME / "removal.json"),
        rules_mode="free",
    )
    net.rules_mode = "free"
    policy = Teacher(
        net,
        tok,
        mode="greedy",
        version=version,
        seed=12,
        include_pwin=True,
        use_graphs=not (args.no_graphs or args.cpu),
    )
    ctrl = Controller(args, out, policy)
    print(
        f"{tag}: {len(panel.seeds) * len(levels)} games, {args.envs} hosts, {policy.device}, v{version}",
        flush=True,
    )
    flags = int(extra.get("actor_reset_flags") or 6939)
    if flags & 1024:
        raise ValueError("hidden information forbidden")
    hosts = make_hosts(
        HostSection(
            real=True, priority="below_normal", max_restarts=0, step_timeout=45, reset_timeout=90
        ),
        min(args.envs, len(panel.seeds) * len(levels)),
        seed=12,
        log_dir=out / "logs",
        name="sim",
        expected_hashes=(tok.vocab.hash, extra["catalog_hash"]),
    )
    start = time.monotonic()

    def report(d):
        print(
            d["seed"],
            d["ascension"],
            d["result"],
            d["floor"],
            d["decisions"],
            d.get("detail", ""),
            f"elapsed={time.monotonic() - start:.1f}",
            flush=True,
        )
        return None

    try:
        res, file = evaluate(
            panel,
            policy,
            tok,
            hosts,
            tag=tag,
            policy_info=vars(args),
            out_dir=out,
            on_job=ctrl.on_job,
            override=ctrl,
            reset_flags=flags,
            episode_extra=report,
            round_budget_s=86400,
        )
        print(file, "decisions", ctrl.count, "changed", ctrl.changed, flush=True)
        (out / "decisions.json").write_text(
            json.dumps(
                {"total": ctrl.count, "candidates": ctrl.candidates, "changed": ctrl.changed}, indent=2
            )
        )
        if res.partial or any(d["result"] not in ("win", "loss") for d in res.episodes):
            raise RuntimeError("incomplete or non-natural results, inspect episode log")
    finally:
        ctrl.close()
        for host in hosts:
            host.close()
        policy.close()


if __name__ == "__main__":
    main()
