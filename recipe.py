"""Data contract and Ollama image-to-recipe adapter. Coordinates use the original image."""
import base64
import json
import math
import re
import urllib.error
import urllib.request
from statistics import median

from interface_rules import INTERFACES_SCHEMA, relations
from wheel_spec import resolve as resolve_wheel, schema as wheel_schema


KINDS = ("wheel", "shell", "tube", "grille", "decal")
MATERIALS = ("ivory", "light", "graphite", "rubber", "steel", "alloy", "bluegray",
             "glass", "red", "oxide", "amber", "ink")
PAIR = {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}
PART_FIELDS = {
    "id": {"type": "string"}, "parent": {"type": "string"}, "label": {"type": "string"},
    "kind": {"type": "string", "enum": list(KINDS)},
    "points": {"type": "array", "items": PAIR, "minItems": 2, "maxItems": 64},
    "depth": PAIR, "material": {"type": "string"},
    "size": {"type": "number", "minimum": 0, "maximum": 0.3},
    "mirror": {"type": "boolean"}, "evidence": {"type": "string", "enum": ["seen", "assumed"]},
}
FRONT_ROLES = ("nose","bumper","blade","glass","accent","crease","vent")
FRONT_SCHEMA = {"type":"object","properties":{r:{"type":"string"} for r in FRONT_ROLES},
                "required":list(FRONT_ROLES),"additionalProperties":False}
DESIGN_SCHEMA = {"type":"object","properties":{
    "family":{"type":"string"}, "skin_template":{"enum":["faceted_cab"]},
    "width_priors":{"type":"array","items":{"type":"object","additionalProperties":False,
        "properties":{"metric":{"enum":["track_to_base","width_to_base","width_to_length"]},"ratio":{"type":"number"},
        "tolerance":{"type":"number"},"label":{"type":"string"},"source":{"type":"string"}},
        "required":["metric","ratio","tolerance","label","source"]}},
    "cab":{"type":"string"},"direction":{"enum":["left","right"]},
    "fit_regions":{"type":"array","maxItems":8,"items":{"type":"object","properties":{
        "id":{"type":"string"},"box":{"type":"array","items":{"type":"number"},"minItems":4,"maxItems":4}},
        "required":["id","box"],"additionalProperties":False}},
    "edge_runs":{"type":"array","maxItems":32,"items":{"type":"object","properties":{
        "id":{"type":"string"},"part":{"type":"string"},"indices":{"type":"array","items":{"type":"integer"},"minItems":2,"maxItems":32},
        "axis":{"enum":["x","y"]},"polarity":{"enum":["light_above","light_below","dark_above","dark_below","solid_before","solid_after"]},
        "radius_d":{"type":"number","exclusiveMinimum":0,"maximum":.25}},
        "required":["id","part","indices","axis","polarity","radius_d"],"additionalProperties":False}},
    "evidence":{"type":"array","items":{"type":"string"}},"front":FRONT_SCHEMA,
    "service_surfaces":{"type":"object","properties":{k:{"type":"string"} for k in ("roof","rear","grille","loop")},
                        "required":["roof","rear","grille","loop"],"additionalProperties":False},
    "camera":{"type":"object","properties":{"principal":PAIR,"distance_d":{"type":"number","minimum":3,"maximum":40}},
              "required":["principal","distance_d"],"additionalProperties":False}},
    "required":["family","direction","evidence"],"additionalProperties":False}
SECTION_SCHEMA = {"type": "array", "minItems": 2, "maxItems": 12,
                  "items": {"type":"array","items":{"type":"number"},"minItems":5,"maxItems":5}}
FIELDS = {
    "coord_space": {"type": "string", "enum": ["permille"]},
    "reference_wheel": {"type": "string"}, "interpretation": {"type": "string"},
    "unknowns": {"type": "array", "items": {"type": "string"}},
    "parts": {"type": "array", "minItems": 0, "maxItems": 65535,
              "items": {"type": "object", "properties": {**PART_FIELDS, "feature":{"enum":["bonded_glass_strip"]},"wheel_spec": wheel_schema(), "sections": SECTION_SCHEMA, "construction": {
                  "type":"object","properties":{"form":{"enum":["closed_shell","perimeter_band"]},"wall_d":{"type":"number","exclusiveMinimum":0,"maximum":.12}},
                  "required":["form","wall_d"],"additionalProperties":False}, "hub_recess":{"type":"number","minimum":.05,"maximum":.8}}, "required": list(PART_FIELDS),
                        "additionalProperties": False}},
}
MATERIAL_SCHEMA = {"type":"array","items":{"type":"object","additionalProperties":False,"properties":{
    "id":{"type":"string"},"base":{"enum":list(MATERIALS)},"color":{"type":"string","pattern":"^#[0-9A-Fa-f]{6}$"},
    "metallic":{"type":"number","minimum":0,"maximum":1},"roughness":{"type":"number","minimum":0,"maximum":1}},
    "required":["id","base","color"]}}
SCHEMA = {"type": "object", "properties": {**FIELDS,"materials":MATERIAL_SCHEMA,"design":DESIGN_SCHEMA,"interfaces":INTERFACES_SCHEMA}, "required": list(FIELDS), "additionalProperties": False}
PROMPT = """Inspect this single sketch of a wheeled vehicle in approximate side elevation.
Return a component assembly recipe. Give both x and y in 0..1000 relative to width and height,
with origin at the top left. Trace the large visible volumes first, then their details. Keep
separate parts at design seams and preserve open spaces under the chassis and around the tyres.
Use neutral descriptive names for parts of unknown function. Record competing interpretations
in unknowns. Explain evidence in the labels. Exclude signatures, the floor and cast shadows.
All id values are distinct lower-case ASCII slugs. Use "" for a root parent.
The reference_wheel is the id of a visible near-side wheel template. One unit of world depth
equals this wheel's outer diameter. depth=[near,far] increases AWAY from the camera, with
zero on vehicle centerline. Depth estimates and reflected counterparts are design assumptions.
Use a centered depth such as [-0.4,0.4] for a full-width shell; use a narrow interval near
the shell surface for an applique. Mirror only when the reflected counterpart is a useful
layout assumption. Ensure every child has an existing parent and cycles are absent.
wheel: exactly three xy points [visible hub center, top of outer tyre, ground contact]. One
wheel entry per near-side axle position. The two depths bound the NEAR tyre; mirror=true
adds the opposite wheel on the same axle. The wheel material is the color of its rim.
shell: closed side profile without repeating the first point, at least three boundary points,
extruded between the two depths. size is the bevel radius in world units, typically 0.01..0.04.
tube: two or more xy points on the centerline, all at the average specified depth; size is its
radius, typically 0.01..0.03. grille: exactly two opposite box corners, at the indicated depth.
decal: exactly two opposite corners of a small mark on a near-side, flat panel. Parent is the
receiving panel. Use ink or red. Never transcribe illegible lettering, never use a whole
vehicle image as a decal. size=0 for wheels, grilles and decals. Set evidence=seen for visible
outlines or marks and assumed for entirely inferred supports. Identify the vehicle family in your
own words. Material IDs may use a built-in finish or a recipe material with a base class and RGB.
Use feature=bonded_glass_strip only for an observed strip bonded directly to a glass pane.
Use wheel_spec for a visible or explicitly hypothesized mount, stud count, brake, rim openings or
tread. A bolted_cartridge requires an independent bolt_count and a reason. Never deduce mechanical
features from paint. Omit hidden features without evidence; missing brakes and mounts remain unspecified.
Use width_priors only for justified body width/base, track/base or width/length proportions with
a tolerance and a named source. Otherwise estimate depth per part. The optional faceted_cab skin
is a particular editable construction template requiring explicit motif donors for all front
roles; omit it unless the silhouette and design genuinely support that construction.
Optionally supply fit_regions as registered xyxy boxes
and edge_runs as monotone subsequences of existing shell vertex indices. axis is the coordinate
to adjust; solid_before means the occupied shape is on the smaller-coordinate side of an exposed
silhouette edge. Use radius_d about .03 to .06. A recessed hub can include hub_recess, a fraction
of the near tyre width inward from its outer surface. Keep functional unseen details tentative. Supply a near-profile off-axis camera only with evidence
of depth-dependent overlap. Otherwise default to orthographic. scope: profile-view wheeled
vehicles only. Add interfaces for geometrically adjacent parts whose function justifies contact,
clearance or engagement. State the visible cue or functional reason and distinguish seen from inferred.
Use glazing for a fixed side pane and its gasket, carrier for the surrounding cab structure;
louver for an actual vent and its host; wheel_clearance for an evidenced tyre arch or an inferred
stationary shroud. Seat is surface contact; clearance must remain open; engagement is an intentional
insertion. For an inferred socket or mating panel joint use fitted_seat (preserve part, pocket host);
For a hollow casing use construction.form=closed_shell; for a perimeter band use perimeter_band,
with wall_d in wheel diameters. Solid blocks should represent bulk material or a deliberately unresolved volume.
Use tube_port with end=start/end/both only for a supported endpoint, surface_mark for a painted
film, surface_mount for a proud attached detail, edging for a strip along an edge, and recess_insert for a registered shallow inset. Include max_move_d when a seat correction is bounded.
Overlap in projection alone never establishes interpenetration or a joint. Ranges min_d and
max_d are in reference wheel diameters; omit unknown limits. If unsuitable, return an empty parts list rather than manufacturing a vehicle."""


def points_px(part, recipe, width, height):
    sx, sy = (width / 1000, height / 1000) if recipe["coord_space"] == "permille" else (1, 1)
    return [(x * sx, y * sy) for x, y in part["points"]]


def wheel_frame(recipe, width, height):
    wheels = {p["id"]: points_px(p, recipe, width, height) for p in recipe["parts"]
              if p["kind"] == "wheel"}
    ref = wheels[recipe["reference_wheel"]]
    ground = median(points[2][1] for points in wheels.values())
    return ref[0][0], ground, ref[2][1] - ref[1][1]


def check(recipe, width, height):
    def require(valid, why):
        if not valid:
            raise ValueError(why)

    require(isinstance(recipe, dict) and recipe.get("coord_space") in ("pixels", "permille"),
            "coord_space must be pixels or permille")
    require(isinstance(recipe.get("unknowns"), list) and isinstance(recipe.get("interpretation"), str),
            "Missing interpretation or list of unknowns")
    if recipe["coord_space"] == "pixels":
        require(recipe.get("image_size") == [width, height], "Pixel recipe does not match input resolution")
    parts = recipe.get("parts")
    require(isinstance(parts, list) and 2 <= len(parts) <= 65535,
            "Expected 2 to 65535 parts (16-bit part identifiers)")
    numeric = lambda n: type(n) in (int,float) and math.isfinite(n)
    materials=set(MATERIALS)
    finishes=recipe.get("materials",[])
    require(isinstance(finishes,list),"materials must be a list")
    for item in finishes:
        require(isinstance(item,dict) and isinstance(item.get("id"),str) and
                re.fullmatch(r"[a-z][a-z0-9_]{0,39}",item["id"]) and item["id"] not in materials and
                item.get("base") in MATERIALS and isinstance(item.get("color"),str) and
                re.fullmatch(r"#[a-fA-F0-9]{6}",item["color"]),"Invalid or duplicate material")
        require(all(numeric(item[k]) and 0<=item[k]<=1 for k in ("metallic","roughness") if k in item),
                "Invalid material response")
        materials.add(item["id"])
    by_id = {}
    for part in parts:
        require(isinstance(part, dict) and not set(PART_FIELDS) - part.keys(), "Part fields missing")
        key, kind = part["id"], part["kind"]
        require(isinstance(key, str) and re.fullmatch(r"[a-z][a-z0-9_]{0,63}", key) and key not in by_id,
                "Invalid or duplicate part id: " + str(key))
        by_id[key] = part
        require(kind in KINDS and part["material"] in materials and part["evidence"] in ("seen", "assumed"),
                key + ": unknown kind, material or evidence")
        require(isinstance(part["mirror"], bool) and isinstance(part["parent"], str) and isinstance(part["label"], str),
                key + ": invalid part attributes")
        require(numeric(part["size"]) and 0 <= part["size"] <= 0.3, key + ": invalid radius")
        if kind == "tube":
            require(part["size"] > 0, key + ": zero tube radius")
        d = part["depth"]
        require(isinstance(d, list) and len(d) == 2 and all(numeric(n) and abs(n) <= 4 for n in d)
                and d[0] <= d[1] and (kind not in ("shell","wheel","grille") or d[1] > d[0]),
                key + ": invalid depth interval")
        if part["mirror"]:
            require(d[1] <= 0 and kind != "decal", key + ": mirror a near-side part only")
        pts = part["points"]
        require(isinstance(pts, list) and 2 <= len(pts) <= 64 and all(isinstance(q, list) and len(q) == 2
                and all(numeric(v) for v in q) for q in pts), key + ": invalid point list")
        xy = points_px(part, recipe, width, height)
        require(all(0 <= x <= width and 0 <= y <= height for x, y in xy), key + ": outside image")
        if kind == "wheel":
            require(len(xy) == 3 and xy[1][1] < xy[0][1] < xy[2][1] and xy[2][1] - xy[1][1] >= 4,
                    key + ": wheels require hub, top and contact, in this order")
        elif kind in ("decal", "grille"):
            require(len(xy) == 2 and min(abs(b - a) for a, b in zip(*xy)) >= 1,
                    key + ": box has no area")
        elif kind == "shell":
            area2 = sum(a[0]*b[1] - b[0]*a[1] for a,b in zip(xy,xy[1:]+xy[:1]))
            require(len(xy) >= 3 and abs(area2) >= 2, key + ": profile has no area")
        if "wheel_spec" in part:
            resolve_wheel(part,materials)
        if "construction" in part:
            c=part["construction"]
            require(kind=="shell" and isinstance(c,dict) and c.get("form") in ("closed_shell","perimeter_band") and
                    numeric(c.get("wall_d")) and 0<c["wall_d"]<=.12,key+": invalid shell construction")
        if "sections" in part:
            cuts=part["sections"]
            require(kind=="shell" and isinstance(cuts,list) and 2<=len(cuts)<=12
                    and all(isinstance(v,list) and len(v)==5 and all(numeric(n) for n in v)
                            and 0<v[1]<=3 and 0<v[2]<=3 and max(abs(v[3]),abs(v[4]))<=2 for v in cuts),
                    key + ": invalid loft sections")
            require(cuts[0][0]==0 and cuts[-1][0]==1 and all(a[0]<b[0] for a,b in zip(cuts,cuts[1:])),
                    key + ": loft sections must span 0 to 1 in order")
    require(recipe.get("reference_wheel") in by_id and by_id[recipe["reference_wheel"]]["kind"] == "wheel",
            "reference_wheel must identify a visible wheel")
    for key, part in by_id.items():
        parent = part["parent"]
        if "feature" in part:
            base={m["id"]:m["base"] for m in finishes}
            host_mat=by_id.get(parent,{}).get("material")
            require(part["feature"]=="bonded_glass_strip" and part["kind"]=="tube" and
                    base.get(host_mat,host_mat)=="glass","A bonded glass strip needs a glass parent")
        if part["kind"] == "decal":
            require(parent in by_id and by_id[parent]["kind"] == "shell", key + ": decal needs a shell parent")
        seen = {key}
        while parent:
            require(parent in by_id and parent not in seen, key + ": missing or cyclic parent: " + parent)
            seen.add(parent)
            parent = by_id[parent]["parent"]

    design=recipe.get("design",{})
    require(isinstance(design,dict),"design must be an object")
    if design:
        require(design.get("direction") in ("left","right"),"Missing or invalid vehicle direction")
        require(isinstance(design.get("family",""),str),"family is a descriptive label")
        require(design.get("skin_template") in (None,"faceted_cab"),"Unknown skin template")
        if design.get("skin_template"):
            require("front" in design,"The faceted cab template needs explicit front roles")
        priors=design.get("width_priors",[])
        require(isinstance(priors,list),"width_priors must be a list")
        for v in priors:
            require(isinstance(v,dict) and v.get("metric") in ("track_to_base","width_to_base","width_to_length")
                    and numeric(v.get("ratio")) and v["ratio"]>0 and numeric(v.get("tolerance")) and v["tolerance"]>0
                    and all(isinstance(v.get(k),str) and v[k].strip() for k in ("label","source")),"Invalid width prior")
        if "cab" in design:
            require(design["cab"] in by_id and by_id[design["cab"]]["kind"]=="shell","Unknown width reference shell")
        if "camera" in design:
            cam=design["camera"]
            require(isinstance(cam,dict) and numeric(cam.get("distance_d")) and 3<=cam["distance_d"]<=40
                    and len(cam.get("principal",[]))==2 and all(numeric(v) for v in cam["principal"]),
                    "Invalid off-axis camera")
        if "front" in design:
            roles=design["front"]
            require(all(roles.get(k) in by_id for k in FRONT_ROLES),"Front treatment requires valid motif donors")
            require(all(by_id[roles[k]]["kind"]=="shell" for k in ("nose","bumper","blade","glass")),
                    "Front hosts must be shells")
            require(by_id[roles["vent"]]["kind"]=="grille","Vent donor must be a grille")
        if "service_surfaces" in design:
            donors=design["service_surfaces"]
            require(all(donors.get(k) in by_id for k in ("roof","rear","grille","loop")),"Unknown service-surface donor")
            require(all(by_id[donors[k]]["kind"]=="shell" for k in ("roof","rear")),"Service details require solid hosts")
        for run in design.get("edge_runs",[]):
            p=by_id.get(run.get("part"),{})
            idx=run.get("indices",[])
            require(p.get("kind")=="shell" and len(idx)>=2 and all(type(v) is int and 0<=v<len(p["points"]) for v in idx)
                    and run.get("polarity") in ("light_above","light_below","dark_above","dark_below","solid_before","solid_after")
                    and run.get("axis","y") in ("x","y") and 0<run.get("radius_d",0)<=.25,"Invalid visible edge guide")
        for region in design.get("fit_regions",[]):
            box=region.get("box",[])
            require(len(box)==4 and all(numeric(n) for n in box) and box[0]<box[2] and box[1]<box[3],
                    "Invalid local scoring region")
    for relation in relations(recipe):
        if "surround_material" in relation:
            require(relation["kind"]=="glazing" and relation["surround_material"] in materials,"Invalid glazing surround finish")
    for p in parts:
        if "hub_recess" in p:
            require(p["kind"]=="wheel" and numeric(p["hub_recess"]) and .05<=p["hub_recess"]<=.8,
                    "Hub recess must lie within the tyre")


def infer(image_bytes, width, height, endpoint, model):
    message = {"role": "user", "content": PROMPT, "images": [base64.b64encode(image_bytes).decode("ascii")]}
    messages = [message]
    for attempt in range(2):
        payload = {"model": model, "stream": False, "messages": messages, "format": SCHEMA,
                   "options": {"temperature": 0, "num_predict": 10000, "num_ctx": 16384}}
        req = urllib.request.Request(endpoint.rstrip("/") + "/api/chat", json.dumps(payload).encode(),
                                     {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=900) as response:
                reply = json.load(response)
        except urllib.error.HTTPError as exc:
            raise RuntimeError("Ollama: " + exc.read().decode(errors="replace")[:500]) from exc
        except (OSError, TimeoutError) as exc:
            raise RuntimeError("Cannot reach the selected Ollama endpoint: " + str(exc)) from exc
        try:
            raw = reply["message"]["content"]
        except KeyError as exc:
            raise RuntimeError("Ollama returned no assistant message") from exc
        try:
            data = json.loads(raw)
            if isinstance(data,dict) and data.get("parts")==[]:
                raise RuntimeError("The vision model found no supported side-view vehicle parts.")
            check(data, width, height)
            return data
        except (ValueError, KeyError, TypeError) as exc:
            if attempt:
                raise ValueError("Unusable vision recipe: " + str(exc)) from exc
            messages.extend([{"role": "assistant", "content": raw},
                             {"role": "user", "content": "Return a corrected full recipe. Error: " + str(exc)}])
