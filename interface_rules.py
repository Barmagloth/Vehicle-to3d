"""Resolve functional relations separately from the scene's transform hierarchy."""
import math

KINDS = ("glazing", "louver", "seat", "clearance", "engagement", "wheel_clearance", "fitted_seat", "tube_port", "surface_mark", "recess_insert", "surface_mount", "edging", "relief_fit")
INTERFACES_SCHEMA = {"type": "array", "items": {
    "type": "object", "properties": {
        "kind": {"enum": list(KINDS)}, "part": {"type": "string"}, "host": {"type": "string"},
        "surround_material":{"type":"string"}, "carrier": {"type": "string"}, "basis": {"enum": ["reference", "function", "both"]},
        "part_meshes": {"type":"array","items":{"type":"string"}}, "host_meshes":{"type":"array","items":{"type":"string"}},
        "reason": {"type": "string"}, "end":{"enum":["start","end","both"]}, "max_move_d":{"type":"number"}, "recess_d":{"type":"number"}, "min_d": {"type": "number"}, "max_d": {"type": "number"}
    }, "required": ["kind", "part", "host", "basis", "reason"], "additionalProperties": False}}


def relations(recipe):
    parts = {p["id"]: p for p in recipe["parts"]}
    bases={m["id"]:m["base"] for m in recipe.get("materials",[])}
    material=lambda p:bases.get(p["material"],p["material"])
    declared = recipe.get("interfaces", [])
    if not isinstance(declared, list):
        raise ValueError("interfaces must be a list")
    rows = {}
    constructors = set()
    for item in declared:
        if not isinstance(item, dict):
            raise ValueError("Invalid interface record")
        kind, key, host = (item.get(k) for k in ("kind", "part", "host"))
        if kind not in KINDS or key not in parts or host not in parts or (key == host and kind != "relief_fit"):
            raise ValueError("Unknown or self-referential interface: " + str((kind, key, host)))
        if item.get("basis") not in ("reference", "function", "both") or not str(item.get("reason") or "").strip():
            raise ValueError("Each interface needs an evidence basis and a reason")
        for field in ("part_meshes","host_meshes"):
            if field in item and (kind!="relief_fit" or not isinstance(item[field],list) or
                    not item[field] or not all(isinstance(n,str) and n for n in item[field])):
                raise ValueError("Invalid mesh selectors: "+key)
        if key==host and ("part_meshes" not in item or "host_meshes" not in item):
            raise ValueError("Internal relief needs two distinct sets of surfaces")
        signature=(kind,key,host,item.get("end","both"),tuple(item.get("part_meshes",[])),tuple(item.get("host_meshes",[])))
        if signature in rows:
            raise ValueError("Duplicate interface: " + key)
        if kind in ("glazing", "louver"):
            if key in constructors or parts[host]["kind"] != "shell" or (
                kind == "glazing" and (parts[key]["kind"] != "shell" or material(parts[key]) != "glass")
            ) or (kind == "louver" and parts[key]["kind"] != "grille"):
                raise ValueError("Invalid aperture relation: " + key)
            constructors.add(key)
        if "carrier" in item and (kind != "glazing" or parts.get(item["carrier"], {}).get("kind") != "shell"
                                  or item["carrier"] in (key, host)):
            raise ValueError("Invalid load-bearing window surround")
        if kind == "wheel_clearance" and (parts[key]["kind"] != "wheel" or parts[host]["kind"] != "shell"):
            raise ValueError("Wheel clearance needs a tyre and a stationary shell")
        lo, hi = item.get("min_d", 0), item.get("max_d", 2)
        if not all(type(v) in (int, float) and math.isfinite(v) for v in (lo, hi)) or lo > hi:
            raise ValueError("Invalid interface limits: " + key)
        if kind in ("clearance", "wheel_clearance", "engagement") and lo < 0:
            raise ValueError("Clearance and engagement cannot have a negative target")
        if kind in ("surface_mark","surface_mount","recess_insert","fitted_seat","edging") and parts[host]["kind"]!="shell":
            raise ValueError("A pocket or surface mark needs a solid shell host")
        if kind in ("surface_mark","surface_mount","recess_insert") and parts[key]["kind"]!="shell":
            raise ValueError("Insert or paint film requires a shell profile")
        if kind in ("tube_port","edging") and (parts[key]["kind"]!="tube" or parts[host]["kind"]!="shell"
                                 or item.get("end","both") not in ("start","end","both")):
            raise ValueError("A tube port needs a curve endpoint and a physical host")
        for field in ("max_move_d","recess_d"):
            if field in item and not (type(item[field]) in (int,float) and 0<item[field]<=.5):
                raise ValueError("Invalid interface distance: "+field)
        rows[signature] = dict(item)
    for p in parts.values():
        h = parts.get(p["parent"], {})
        kind = None
        if p["id"] not in constructors and h.get("kind") == "shell":
            if p["kind"] == "grille":
                kind = "louver"
            elif p["kind"] == "shell" and material(p) == "glass" and material(h) == "rubber":
                kind = "glazing"
        if kind:
            rule = dict(kind=kind, part=p["id"], host=h["id"], basis="function",
                        reason="Open throat and supported blade ends" if kind == "louver"
                               else "Fixed pane retained by the perimeter gasket")
            if kind == "glazing" and parts.get(h["parent"], {}).get("kind") == "shell":
                rule["carrier"] = h["parent"]
            rows[kind, p["id"], h["id"]] = rule
    return list(rows.values())
