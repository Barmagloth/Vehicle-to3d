"""Bounded, opt-in fixes for named physical mates. Edits are performed on evaluated 3D geometry."""
from statistics import median

import bpy
from mathutils import Vector
from joint_geometry import Surface, subtract, solid_loops
from interface_audit import pair_measure


def primary(group, kind):
    keys={group.name+".body",group.name+".opposite"}
    if kind=="wheel":
        keys={group.name+".axle"}
    return [o for o in group.children if o.name in keys and o.type in ("MESH","CURVE")]


def select_geometry(rule,field):
    from fnmatch import fnmatchcase
    group=bpy.data.objects[rule[field]]
    patterns=rule.get(field+"_meshes")
    if not patterns:
        return primary(group,group.get("constructor","shell"))
    result=[]
    for o in group.children_recursive:
        owner=o.parent
        while owner is not None and not owner.get("constructor"): owner=owner.parent
        if owner==group and o.type in ("MESH","CURVE") and any(fnmatchcase(o.name,p) for p in patterns):
            result.append(o)
    return result


def volume(s):
    return abs(sum(s.vertices[i].dot(s.vertices[j].cross(s.vertices[k])) for i,j,k in s.tris))/6


def cut_seat(row,mates,hosts,deps,offset=0.0,min_retained=.35,robust=False):
    name=row["part"]+" / "+row["host"]
    changes=[]
    for host in hosts:
        for mate in mates:
            bpy.context.view_layer.update()
            a,b=Surface(mate,deps),Surface(host,deps)
            if a.bounds_dist(b)>.00001:
                continue
            pre=pair_measure(a,b)
            if pre["penetration_sample_d"]<(.0024 if robust else .001):
                continue
            backup=bpy.data.meshes.new_from_object(host.evaluated_get(deps),depsgraph=deps)
            def restore():
                candidate=host.data
                host.data=backup
                if not candidate.users:
                    bpy.data.meshes.remove(candidate)
            if robust:
                from robust_fit import difference
                if not a.closed or not b.closed or not difference(host,b,a):
                    bpy.data.meshes.remove(backup)
                    continue
            else:
                subtract(host,[(a.vertices,a.tris)],orient_tools=False,inflate=offset)
            bpy.context.view_layer.update()
            c=None
            try:
                c=Surface(host,deps)
                retained=volume(c)/max(volume(b),1e-10)
                post=pair_measure(a,c)
            except ValueError:
                retained=0
            if retained<min_retained or retained>1.025 or (b.closed and not c.closed) or post["penetration_sample_d"]>pre["penetration_sample_d"]-.0003:
                restore()
                changes.append(dict(interface=name,action="pocket rejected",host=host.name,mate=mate.name,
                                    retained_volume_fraction=retained,closed_before=b.closed,closed_after=bool(c and c.closed)))
                continue
            if not backup.users: bpy.data.meshes.remove(backup)
            changes.append(dict(interface=name,action="formed mating pocket",host=host.name,mate=mate.name,
                                solver="CGAL" if robust else "Blender",
                                retained_volume_fraction=retained,before_d=pre["penetration_sample_d"],
                                after_d=post["penetration_sample_d"]))
    return changes


def refine_pockets(rules,parts,groups):
    """Limit retries to constructed fits and routed ports. Preserve unrelated material."""
    deps=bpy.context.evaluated_depsgraph_get()
    changes=[]
    for r in rules:
        kind=r["kind"]
        if kind not in ("relief_fit","fitted_seat","tube_port","edging"):
            continue
        mates=select_geometry(r,"part")
        hosts=select_geometry(r,"host")
        if set(mates)&set(hosts): continue
        for host in hosts:
            if host.type!="MESH": continue
            changes+=cut_seat(r,mates,[host],deps,.00036,min_retained=.73)
            changes+=cut_seat(r,mates,[host],deps,.00082,min_retained=.73)
            changes+=cut_seat(r,mates,[host],deps,min_retained=.73,robust=True)
    return changes


def route_outside(rules):
    """Keep intermediate points of visible side hoses outside the connected housing."""
    deps=bpy.context.evaluated_depsgraph_get()
    by_curve={}
    for row in rules:
        if row["kind"]=="tube_port":
            by_curve.setdefault(row["part"], []).append(row)
    moves=[]
    for key, rows in by_curve.items():
        for curve in select_geometry(rows[0],"part"):
            if curve.type!="CURVE": continue
            hosts={o.name:o for row in rows for o in select_geometry(row,"host")}
            bodies=[Surface(o,deps) for o in hosts.values()]
            sign=1 if curve.name.endswith(".opposite") else -1
            direction=Vector((0,sign,0))
            radius=curve.data.bevel_depth
            for p in list(curve.data.splines[0].bezier_points)[1:-1]:
                point=curve.matrix_world@p.co
                targets=[]
                for body in bodies:
                    query=point.copy(); query.y=body.hi.y+1 if sign>0 else body.lo.y-1
                    hit=body.hit(query,-direction)
                    if hit is None: continue
                    delta=(hit-point).dot(direction)+radius+.001
                    if 0<delta<=min(.12,5*radius): targets.append(delta)
                if targets:
                    p.co=curve.matrix_world.inverted()@(point+direction*max(targets))
                    moves.append(dict(action="route outside casing",curve=curve.name,offset_d=max(targets)))
    return moves


def tube_ends(curve,mode):
    pts=curve.data.splines[0].bezier_points
    if mode=="start": return [pts[0]]
    if mode=="end": return [pts[-1]]
    return [pts[0],pts[-1]]


def fit_attachments(rules,parts,groups):
    deps=bpy.context.evaluated_depsgraph_get()
    changes=[]
    for r in rules:
        kind=r["kind"]
        if kind not in ("fitted_seat","tube_port","surface_mark","recess_insert","surface_mount","edging"):
            continue
        bpy.context.view_layer.update()
        mates=primary(groups[r["part"]],parts[r["part"]]["kind"])
        hosts=primary(groups[r["host"]],parts[r["host"]]["kind"])
        if not hosts or not mates:
            continue
        if kind=="fitted_seat":
            changes+=cut_seat(r,mates,hosts,deps)
            continue
        surfaces={o:Surface(o,deps) for o in hosts}
        budget=r.get("max_move_d",.16)
        for mate in mates:
            if kind=="edging":
                points=mate.data.splines[0].bezier_points
                for vertex in points:
                    pos=mate.matrix_world@vertex.co
                    hit=min((s.tree.find_nearest(pos) for s in surfaces.values()),key=lambda v:v[3])
                    if hit[3]<=budget:
                        vertex.co=mate.matrix_world.inverted()@(hit[0]+hit[1]*mate.data.bevel_depth*.65)
                changes.append(dict(interface=r["part"],action="seat continuous edging"))
                continue
            if kind=="tube_port":
                for end in tube_ends(mate,r.get("end","both")):
                    p=mate.matrix_world@end.co
                    near=min((s.tree.find_nearest(p) for s in surfaces.values()),key=lambda hit:hit[3])
                    target,n,_,distance=near
                    if distance>budget:
                        changes.append(dict(interface=r["part"],action="endpoint beyond search limit",distance_d=distance))
                        continue
                    end.co=mate.matrix_world.inverted()@target
                    changes.append(dict(interface=r["part"],action="seated endpoint",distance_d=distance))
                continue
            sign=1 if mate.name.endswith(".opposite") else -1
            host=next((o for o in hosts if o.name.endswith(".opposite")==mate.name.endswith(".opposite")),hosts[0])
            surf=surfaces[host]; outward=Vector((0,sign,0))
            n=len(parts[r["part"]]["points"])
            if len(mate.data.vertices)!=2*n:
                continue
            old=[mate.matrix_world@v.co for v in mate.data.vertices[:n]]
            hits=[]
            for p in old:
                query=p.copy()
                query.y=surf.lo.y-1 if sign<0 else surf.hi.y+1
                target=surf.hit(query,-outward)
                hits.append(target if target is not None and abs((target-p).dot(outward))<=budget else None)
            valid=[h for h in hits if h is not None]
            if kind=="surface_mount" and len(valid)>=.5*n and len(valid)<n:
                # A rigid mounting flange can overhang a seam if it bears on a single local plane.
                levels=sorted(h.y for h in valid)
                if levels[-1]-levels[0]<.02:
                    datum=median(levels)
                    hits=[Vector((q.x,datum,q.z)) for q in old]
            if any(h is None for h in hits):
                changes.append(dict(interface=r["part"],action="incomplete supported footprint"))
                continue
            if kind=="recess_insert":
                walls=[]
                for point in hits:
                    other=surf.hit(point-outward*.00003,-outward,.18)
                    if other is not None: walls.append((other-point).length)
                wall=min(walls) if walls else .04
                depth=min(r.get("recess_d",.012),wall*.35)
                thickness=min(.002,wall*.40)
                floor=[p-outward*(depth+thickness) for p in hits]
                subtract(host,[solid_loops([p+outward*.04 for p in hits],floor)])
                outer=[p-outward*depth for p in hits]
                inner=floor
            elif kind=="surface_mount":
                far=[mate.matrix_world@v.co for v in mate.data.vertices[n:]]
                outer=[p+outward*max(.001,abs((a-b).dot(outward))) for p,a,b in zip(hits,old,far)]
                inner=hits
            else:
                outer=[p+outward*.0006 for p in hits]
                inner=hits
            layers=(outer,inner) if sign<0 else (inner,outer)
            mate.modifiers.clear()
            inv=mate.matrix_world.inverted()
            for v,p in zip(mate.data.vertices,layers[0]+layers[1]):
                v.co=inv@p
            mate.data.update()
            changes.append(dict(interface=r["part"],action=kind,
                                median_move_d=median(abs((p-q).dot(outward)) for p,q in zip(hits,old))))
    return changes
