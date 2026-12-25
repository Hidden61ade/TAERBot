"""Create a new private checkpoint with the v0.115.0 catalog, preserving IDs and weights."""

from pathlib import Path
import json
import os
import hashlib
import torch
from spire.vocab import Vocab, Catalog
from spire.removal import build_table
from spire.vocab_migration import migrate_checkpoint_vocab

home = Path(os.environ["TAER_HOME"])
sp = home / "spire"
old = sp / "host/vocab/vocab.json"
new = sp / "host/out/bin/SpireHost/release/vocab"
source = home / "DEFECT-S48-v31332-ema.pt"
if (
    hashlib.sha256(source.read_bytes()).hexdigest()
    != "2d01ed05a3e529097b34e0dc906e9ce9b97beb3f5f1f783fbfcf468b24be774f"
):
    raise ValueError("Unexpected teacher checkpoint")
v = Vocab.load(new / "vocab.json")
cat = Catalog.load(new / "catalog.json", v)
if (v.hash, cat.hash) != (-730061003, 435026937):
    raise ValueError("Unexpected exported game data")
rule = home / "removal.json"
ratings = json.loads((sp / "py/configs/removal-ratings.json").read_text())["ratings"]
rule.write_text(json.dumps(build_table(v, cat, ratings)), encoding="utf-8")
torch.set_num_threads(3)
dst = home / "baseline.pt"
if not dst.exists():
    print(
        migrate_checkpoint_vocab(
            source,
            dst,
            old_vocab_path=old,
            new_vocab_path=new / "vocab.json",
            new_catalog_path=new / "catalog.json",
            removal_ratings_path=rule,
        )
    )
a, b = (torch.load(file, map_location="cpu", weights_only=True) for file in (source, dst))
if a["ema"].keys() != b["ema"].keys() or not all(
    torch.equal(t, b["ema"][k]) for k, t in a["ema"].items()
):
    raise ValueError("Migrated EMA weights differ!")
print(f"Verified {len(a['ema'])} tensors, CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(), (torch.ones(8, device="cuda") * 2).sum().item())
