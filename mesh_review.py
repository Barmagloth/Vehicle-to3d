"""Broad and narrow phase over every physical mesh, including siblings in the same assembly."""
from itertools import combinations
from collections import defaultdict
import math

CONTACT_D = .003
PENETRATION_D = .003


def full_review(inspector,parts,rules,checks):
    owners={mesh:key for key,names in inspector.by_part.items() for mesh in names}
    declared=defaultdict(list)
    for rule in rules:
        declared[tuple(sorted([rule["part"],rule["host"]]))].append(rule)
    contacts=defaultdict(set)
    penetrations=[]
    by_part=defaultdict(set)
    for row in checks:
        for key in row.get("parts",[]):
            by_part[key].add(row["id"])
    failed=defaultdict(set)
    unknown=defaultdict(set)
    for row in checks:
        for key in row.get("parts",[]): unknown[key].update(row.get("unresolved",[]))
        if not row["passed"]:
            for key in row.get("parts",[]): failed[key].add(row["id"])
    broad=narrow=crossings=0
    for a,b in combinations(sorted(inspector.geo),2):
        sa,sb=inspector.geo[a],inspector.geo[b]
        if sa.bounds_dist(sb)>CONTACT_D:
            broad+=1
            continue
        narrow+=1
        m=inspector.measure(a,b)
        if m["triangle_crossing"]: crossings+=1
        if m["gap_d"]<=CONTACT_D:
            contacts[a].add(b); contacts[b].add(a)
        d=m["penetration_sample_d"]
        if d<=PENETRATION_D: continue
        oa,ob=owners[a],owners[b]
        physical=declared[tuple(sorted([oa,ob]))]
        justified=[r for r in physical if r["kind"]=="engagement" and r.get("min_d",.001)<=d<=r.get("max_d",math.inf)]
        penetrations.append(dict(meshes=[a,b],parts=[oa,ob],sample_d=round(d,7),within_assembly=oa==ob,
                                 declared_kinds=sorted(set(r["kind"] for r in physical)),
                                 disposition="specified engagement" if justified else "review"))
    penetrations.sort(key=lambda x:-x["sample_d"])
    pending=[o for o in penetrations if o["disposition"]=="review"]
    collisions=defaultdict(list)
    for obj in pending:
        a,b=obj["meshes"]
        collisions[a].append(b); collisions[b].append(a)
    isolated=[]
    for name,shape in inspector.geo.items():
        if contacts[name]: continue
        nearest=None; upper=math.inf
        # Vertex/triangle distances provide upper bounds. Once every remaining box exceeds
        # the best upper bound, it cannot contain a closer surface.
        choices=sorted((shape.bounds_dist(s),n) for n,s in inspector.geo.items() if n!=name)
        for lower,other in choices:
            if lower>upper: break
            dist=inspector.measure(name,other)["gap_d"]
            if dist<upper: upper,nearest=dist,other
        isolated.append(dict(mesh=name,part=owners[name],closest_mesh=nearest,
                             sampled_gap_d=round(upper,7) if math.isfinite(upper) else None))
    isolated_names={v["mesh"] for v in isolated}
    roots={p["id"] for p in parts.values() if not p["parent"]}
    components=[]
    unseen=set(inspector.geo)
    unanchored=set()
    while unseen:
        first=min(unseen)
        stack=[first]
        members=set()
        while stack:
            name=stack.pop()
            if name in members: continue
            members.add(name)
            stack.extend(contacts[name]-members)
        unseen-=members
        anchors=sorted({owners[n] for n in members}&roots)
        if not anchors:
            unanchored.update(members)
        components.append(dict(mesh_count=len(members),roots=anchors,meshes=sorted(members)))
    mesh_rows={}
    for name in sorted(inspector.geo):
        mesh_rows[name]=dict(part=owners[name],role="physical",neighbours=len(contacts[name]),
                             penetration_flags=collisions[name],isolated=name in isolated_names,has_contact_path_to_root=name not in unanchored,
                             closed_surface=inspector.geo[name].closed)
    for key,name in inspector.marks.items():
        mesh_rows[name]=dict(part=key,role="surface marking",host=parts[key]["parent"])
    rows={}
    for key,p in parts.items():
        names=list(inspector.by_part.get(key,[]))
        if key in inspector.marks: names.append(inspector.marks[key])
        flags=[]
        if not names: flags.append("missing geometry")
        if not by_part[key]: flags.append("no functional relation assigned")
        if failed[key]: flags.append("failed functional check")
        if unknown[key]: flags.append("unspecified mechanism: "+", ".join(sorted(unknown[key])))
        if any(collisions[n] for n in names): flags.append("interpenetration to review")
        if any(n in inspector.geo and not inspector.geo[n].closed for n in names): flags.append("surface closure to review")
        if any(n in unanchored for n in names): flags.append("no contact path to assembly root")
        if any(n in isolated_names for n in names): flags.append("separated mesh to review")
        rows[key]=dict(kind=p["kind"],meshes=names,checks=sorted(by_part[key]),failed_checks=sorted(failed[key]),
                       status="review" if flags else "pass",reasons=flags)
    return dict(coverage=dict(recipe_parts=len(parts),parts_with_geometry=sum(bool(r["meshes"]) for r in rows.values()),
                 parts_with_functional_checks=sum(bool(r["checks"]) for r in rows.values()),
                 scene_geometry_objects=inspector.scene_count,physical_meshes=len(inspector.geo),
                 open_physical_surfaces=sorted(n for n,s in inspector.geo.items() if not s.closed),
                 contact_components=len(components),meshes_without_root_contact_path=len(unanchored),
                 contact_tolerance_d=CONTACT_D,penetration_review_threshold_d=PENETRATION_D,
                 surface_markings=len(inspector.marks),empty_meshes=inspector.empty,unowned=inspector.unowned,
                 all_physical_pairs=broad+narrow,rejected_by_bounds=broad,narrow_phase=narrow,triangle_crossing_pairs=crossings),
                parts=rows,meshes=mesh_rows,contact_components=components,penetrations=penetrations,isolated_meshes=isolated,
                unclassified_intersections=[o for o in pending if not o["declared_kinds"]],
                parts_without_detected_contact=sorted(set(z["part"] for z in isolated)),
                method="All pairs of evaluated physical objects including siblings. Gap and material depth use sampled vertices/face centres and BVH triangle intersections. Depths are lower bounds; gaps between sampled surfaces are estimates. Ink uses UV/host checks separately.")
