"""Perturb real geometry in memory and verify the saved-scene checks detect the faults."""
import sys
from pathlib import Path

import bpy
from mathutils import Vector

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from inspect_scene import inspection_inputs
from interface_audit import Inspector
from marking import assess_mark


recipe, probes = inspection_inputs()
parts = {p["id"]: p for p in recipe["parts"]}


def inspector():
    return Inspector(bpy.data.collections["Assembly"],parts)


def move_object(obj,check):
    old = obj.location.copy()
    assert check(), obj.name+" failed before injection"
    try:
        obj.location.x += .17
        assert not check(), obj.name+" accepted a displaced fastening"
    finally:
        obj.location = old
        bpy.context.view_layer.update()


wheel = next(q for q in probes if q["kind"]=="wheel_mount")
move_object(bpy.data.objects[wheel["id"]+".stud.1"],lambda:inspector().wheel(wheel)["passed"])
glass = next(q for q in probes if q["kind"]=="glazing" and q["id"]!="windscreen")
move_object(bpy.data.objects[glass["pane"]],lambda:inspector().glass(glass)["passed"])
vent = next(q for q in probes if q["kind"]=="louver" and q["blades"])
blade = bpy.data.objects[vent["blades"][0]]
group = blade.vertex_groups["Support A"]
cap = [v for v in blade.data.vertices if any(g.group==group.index for g in v.groups)]
original = [v.co.copy() for v in cap]
assert inspector().louver(vent)["passed"]
try:
    for v in cap:
        v.co = v.co.lerp(Vector((0,0,0)),.45)
    blade.data.update()
    assert not inspector().louver(vent)["passed"], "accepted a louver with a free end"
finally:
    for v,p in zip(cap,original): v.co=p
    blade.data.update()

decal = next(p for p in parts.values() if p["kind"]=="decal")
mark = bpy.data.objects[decal["id"]+".mark"]
assert assess_mark(decal,inspector().geo)["passed"]
mark.location.y-=.02
assert not assess_mark(decal,inspector().geo)["passed"], "accepted floating paint"
print("Detected all four injected faults. The on-disk assembly was not changed.")
