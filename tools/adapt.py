"""Port a private checkout of SpireHost to one specific, unmodified Steam build."""

import sys
import re
from pathlib import Path

root = Path(sys.argv[1]) / "host"
pins = {
    "v0.114.0": "v0.115.0",
    "a7b9a9c0": "5b7e59a8",
    "ddceb87905b6096deb7be975922e24a53992453675df26df545b1c46b1826c5d": "395dc11003ea6abed934d9ce13cec62c151715b30399a0d7805978a4e3bdbbf0",
    "930ad636b677c4088f68aa3490191884b474cc43877fa27d872951e9524fd6eb": "8032728c0cbe221caa4208aabb7773d76cced0a9ad1981beb87661beae56cf3f",
    "dae3f5c34f045ef580fe2ae7731383d3eae8831fa8363829cca35f47e63373b2": "4ce873e0237b31ed719c4c24c8eeac08b2a85faac501748b6f11d2566b19a4bb",
}


def edit(name, replacements):
    path = root / name
    text = path.read_text(encoding="utf-8")
    for old, new in replacements.items():
        text = text.replace(old, new)
    if path.read_text(encoding="utf-8") != text:
        path.write_text(text, encoding="utf-8")


for file in [
    "SpireHost.Core/Boot/GameAssemblies.cs",
    "SpireHost.Core/Boot/Bootstraps.cs",
    "tools/prepare_game_dir.py",
    "make-publicized.ps1",
]:
    edit(file, pins)

edit(
    "SpireHost.Core/Boot/VeteranProfile.cs",
    {
        "cs.TotalWins": "cs.StandardStats.TotalWins",
        "cs.TotalLosses": "cs.StandardStats.TotalLosses",
        "p.NumberOfRuns": "p.GetTotalNumberOfRuns()",
    },
)

for file in ["SpireHost.Driver/HookCache.Previews.cs", "SpireHost.Obs/Encoding/ObsEncoder.Calc.cs"]:
    path = root / file
    text = path.read_text(encoding="utf-8")
    text = re.sub(
        r"(CreatureCmd\.GetDamageResultsPreview\([^;]+?)(?<!Immediate)\);",
        r"\1, MegaCrit.Sts2.Core.Entities.Creatures.DamagePreviewTiming.Immediate);",
        text,
    )
    if path.read_text(encoding="utf-8") != text:
        path.write_text(text, encoding="utf-8")

edit(
    "SpireHost.Obs/Encoding/ObsEncoder.Calc.cs",
    {
        "MelodyCmd.PlayedChoThisTurn": "MelodyCmd.HasChoMelody",
        "MelodyCmd.PlayedKiThisTurn": "MelodyCmd.HasKiMelody",
    },
)
edit("SpireHost.Obs/Encoding/ObsEncoder.Combat.cs", {"MelodyCmd.PlayedThisTurn": "MelodyCmd.HasMelody"})
edit(
    "SpireHost.Obs/Encoding/ObsEncoder.PublicV2.cs",
    {
        "!cb._triggeredThisTurn": "cb._triggeredCompletions.Count == 0",
    },
)
edit(
    "SpireHost.Obs/Tests/PublicInputsV2Tests.cs",
    {
        "OfType<ConductorsBaton>().First()._triggeredThisTurn = true": "OfType<ConductorsBaton>().First()._triggeredCompletions.Add(1)",
    },
)
