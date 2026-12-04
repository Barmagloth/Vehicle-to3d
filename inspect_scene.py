"""Remeasure the open .blend with no reconstruction or changes to the model."""
import json
import sys
from pathlib import Path

import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from interface_rules import relations
from interface_audit import Inspector


def inspection_inputs():
    inputs = bpy.data.texts.get("assembly-inspection.json")
    if inputs is None:
        raise ValueError("No inspection inputs packed. Rebuild with --interfaces repair or audit.")
    raw = json.loads(inputs.as_string())
    for probe in raw["probes"]:
        for key in ("ray", "mid"):
            if key in probe:
                probe[key] = Vector(probe[key])
        for key in ("starts", "capture"):
            if key in probe:
                probe[key] = [Vector(p) for p in probe[key]]
    return raw["recipe"], raw["probes"]


def inspect():
    recipe, probes = inspection_inputs()
    parts = {p["id"]: p for p in recipe["parts"]}
    inspector = Inspector(bpy.data.collections["Assembly"], parts)
    return inspector.report(probes, relations(recipe), parts, [])


if __name__ == "__main__":
    output = Path(sys.argv[sys.argv.index("--") + 1])
    report = inspect()
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Reinspected", report["review"]["coverage"])
