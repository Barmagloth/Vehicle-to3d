"""Check actual evaluated surfaces. Unknown pairs are review findings, never inferred welds."""
import math
from collections import defaultdict
import bpy
from mathutils import Vector, geometry
from joint_geometry import Surface, band_faces, subtract
from wheel_end import BOLT_CIRCLE

EPS=.0015                 # D, numerical contact tolerance for the illustrated model


def wheel_envelopes(key):
    # Repeated studs/nuts sweep the same annulus. Fixed backing plates are a separate packaging check.
    return [key+"."+label for label in ("tyre","lip","trim","vented_rim","hub","cap",
            "brake_drum","backing_plate","inner_plate","stud.1","lug.1") if bpy.data.objects.get(key+"."+label)]


def swept_tool(shape,mid,gap):
    from mathutils.bvhtree import BVHTree
    meridian={ (round(math.hypot(v.x-mid.x,v.z-mid.z),6),round(v.y-mid.y,6)) for v in shape.vertices}
    points=[Vector(p) for p in meridian]
    hull=[points[i] for i in geometry.convex_hull_2d(points)]
    padded=[Vector((max(.00001,p.x+gap*math.cos(i*math.tau/20)),p.y+gap*math.sin(i*math.tau/20)))
            for p in hull for i in range(20)]
    profile=[padded[i] for i in geometry.convex_hull_2d(padded)]
    vs=[mid+Vector((r*math.cos(i*math.tau/96),y,r*math.sin(i*math.tau/96))) for r,y in profile for i in range(96)]
    fs=band_faces(96,len(profile),True)
    return vs,fs,BVHTree.FromPolygons(vs,fs),profile


def enters_sweep(tool,host,mid):
    vs,fs,tree,poly=tool
    if tree.overlap(host.tree):
        return True
    if any(host.inside(p) for p in vs[::max(1,len(vs)//28)]):
        return True
    # Check containment of a stationary mesh even when its triangles never cross the envelope.
    for p in host.vertices[::max(1,len(host.vertices)//64)]:
        q=Vector((math.hypot(p.x-mid.x,p.z-mid.z),p.y-mid.y))
        signs=[(b-a).cross(q-a) for a,b in zip(poly,poly[1:]+poly[:1])]
        if min(signs)>1e-9 or max(signs)<-1e-9:
            return True
    return False


def relief(rules,groups):
    bpy.context.view_layer.update()
    deps=bpy.context.evaluated_depsgraph_get()
    operations=[]; cache={}
    for row in rules:
        if row["kind"]!="wheel_clearance":
            continue
        for side in ("near","far"):
            key=row["part"]+"."+side
            pivot=bpy.data.objects.get(key)
            if pivot is None: continue
            mid=pivot.matrix_world.translation
            gap=row.get("min_d",.006)
            for ob in groups[row["host"]].children:
                if ob.type!="MESH" or ob.name not in (row["host"]+".body",row["host"]+".opposite"):
                    continue
                for name in wheel_envelopes(key):
                    if (name,gap) not in cache:
                        sh=Surface(bpy.data.objects[name],deps)
                        cache[name,gap]=swept_tool(sh,mid,gap+.0012)
                    tool=cache[name,gap]
                    body=Surface(ob,deps)
                    if enters_sweep(tool,body,mid):
                        from seat_fitting import volume
                        backup=bpy.data.meshes.new_from_object(ob.evaluated_get(deps),depsgraph=deps)
                        subtract(ob,[(tool[0],tool[1])])
                        bpy.context.view_layer.update()
                        try:
                            candidate=Surface(ob,deps)
                            retained=volume(candidate)/max(volume(body),1e-10)
                            sound=(not body.closed or candidate.closed) and .35<=retained<=1.025
                        except ValueError:
                            retained=0
                            sound=False
                        if not sound:
                            rejected=ob.data
                            ob.data=backup
                            if not rejected.users: bpy.data.meshes.remove(rejected)
                            bpy.context.view_layer.update()
                        elif not backup.users:
                            bpy.data.meshes.remove(backup)
                        operations.append(dict(action="running clearance" if sound else "clearance cut rejected",
                                               host=ob.name,wheel=name,clearance_d=gap,retained_volume_fraction=retained))
    return operations


def crossings(s, origin, direction, length):
    dist=[]; pos=origin.copy()
    for _ in range(14):
        hit=s.hit(pos,direction,length)
        if hit is None or (hit-origin).dot(direction)>length:
            break
        dist.append((hit-origin).dot(direction))
        pos=hit+direction*.000009
    return dist


def pair_measure(a,b):
    lower=a.bounds_dist(b)
    samples=[(p,target) for s,target in ((a,b),(b,a)) for p in s.samples]
    depths=[]; separations=[]
    for p,target in samples:
        d=target.distance(p)
        separations.append(d)
        if lower==0 and d>1e-5 and target.inside(p):
            depths.append(d)
    crossed=lower==0 and bool(a.tree.overlap(b.tree))
    return dict(gap_d=0 if crossed or depths else min(separations),
                penetration_sample_d=max(depths,default=0),triangle_crossing=crossed)


class Inspector:
    def __init__(self,vehicle,parts):
        bpy.context.view_layer.update()
        deps=bpy.context.evaluated_depsgraph_get()
        self.geo={}
        self.by_part=defaultdict(list)
        self.sweep_cache={}; self.measurements={}
        self.scene_count=0; self.marks={}; self.empty=[]; self.unowned=[]
        for obj in vehicle.objects:
            if obj.type not in ("MESH","CURVE"):
                continue
            self.scene_count+=1
            node=obj
            while node and node.name not in parts:
                node=node.parent
            if node is not None and parts[node.name]["kind"]=="decal":
                self.marks[node.name]=obj.name
                continue
            if node is None: self.unowned.append(obj.name)
            try:
                self.geo[obj.name]=Surface(obj,deps)
            except ValueError:
                self.empty.append(obj.name)
                continue
            self.by_part[node.name if node else "@unowned"].append(obj.name)

    def measure(self,a,b):
        key=tuple(sorted((a,b)))
        if key not in self.measurements:
            self.measurements[key]=pair_measure(self.geo[a],self.geo[b])
        return self.measurements[key]

    def louver(self,q):
        surfaces=[self.geo[n] for n in q["hosts"]+q["members"] if n in self.geo]
        # Nearby third-party shells can plug an otherwise open cassette.
        points=q["starts"]+[p+q["ray"]*q["length"] for p in q["starts"]]
        lo=[min(p[k] for p in points) for k in range(3)]
        hi=[max(p[k] for p in points) for k in range(3)]
        nearby=[s for s in self.geo.values() if all(lo[k]<=s.hi[k] and hi[k]>=s.lo[k] for k in range(3))]
        open_rays=sum(not any(s.hit(p,q["ray"],q["length"]) is not None for s in nearby)
                      for p in q["starts"])
        frame=self.geo.get(q["frame"])
        steps=[]
        for name in q["blades"]:
            ob=bpy.data.objects.get(name)
            if not frame or ob is None:
                continue
            for key in ("Support A", "Support B"):
                mark = ob.vertex_groups.get(key)
                if mark is None: continue
                cap = [ob.matrix_world @ v.co for v in ob.data.vertices
                       if any(g.group == mark.index for g in v.groups)]
                if len(cap) == 4:
                    steps.append(frame.distance(sum(cap, Vector((0,0,0))) / len(cap)))
        ratio=open_rays/len(q["starts"])
        return dict(passed=bool(surfaces) and ratio>.12 and len(steps)==2*q["nominal_count"] and max(steps,default=1)<.004,
                    open_rays=open_rays,total_rays=len(q["starts"]),open_fraction=ratio,probe_depth_d=q["length"],
                    supported_ends=sum(d<.004 for d in steps),expected_ends=2*q["nominal_count"],
                    max_end_gap_d=max(steps,default=None),footprint_scale=q.get("fitted_footprint",1))

    def glass(self,q):
        frame=[self.geo[n] for n in q["frames"] if n in self.geo]
        host=[self.geo[n] for n in q["hosts"] if n in self.geo]
        pane=self.geo.get(q["pane"]); ray=q["ray"]
        unobstructed=0; reached=0; captured=0; section_error=[]
        if pane:
            for pos in q["starts"]:
                hits=crossings(pane,pos,ray,.28)
                if len(hits)<2:
                    continue
                reached+=1
                unobstructed+=not any(s.hit(pos,ray,hits[-1]+.085) is not None for s in frame+host)
            for pos in q.get("capture",[]):
                glass=crossings(pane,pos,ray,.16)
                seal=sorted(v for s in frame for v in crossings(s,pos,ray,.16))
                error=max(min(abs(v-glass[k]) for v in seal) for k in (0,-1)) if len(glass)>=2 and len(seal)>=4 else None
                section_error.append(error)
                captured+=error is not None and error<EPS
        n=len(q["starts"]); m=len(q.get("capture",[]))
        return dict(passed=unobstructed==n and m>0 and captured>=math.ceil(.85*m),visible_pane_samples=reached,
                    clear_to_cabin=unobstructed,sightlines=n,captured_sections=captured,section_samples=m,section_error_d=section_error)

    def wheel_envelope(self,q):
        key=q["id"]
        names=[key+"."+item for item in ("tyre","lip","vented_rim","cap")]
        if not all(name in self.geo for name in names):
            return dict(passed=False,detail="Missing visible wheel surface",unresolved=["wheel attachment"])
        tyre=self.geo[names[0]]
        radius_error=max(abs((tyre.hi[i]-tyre.lo[i])*.5-q["r"]) for i in (0,2))
        bead=self.measure(names[0],names[1])["gap_d"]
        return dict(passed=radius_error<.003 and bead<.003,radial_error_d=radius_error,bead_gap_d=bead,
                    unresolved=["wheel attachment"]+(["brake"] if q.get("brake","unspecified")=="unspecified" else []))

    def wheel(self,q):
        key=q["id"]; mid=q["mid"]; r=q["r"]; h=q["half"]; sign=q["sign"]; nb=q["lugs"]
        outward=Vector((0,sign,0)); face=(.68-q["shift"])*h; back=face-.12*h
        def obj(label):
            return self.geo.get(key+"."+label)
        disc,hub=obj("vented_rim"),obj("hub")
        lug_bores=0; seats=[]; nut_seats=[]; fasteners=0
        def at(ang,rad):
            return mid+Vector((math.cos(ang)*rad,0,math.sin(ang)*rad))
        def axial(s, point, direction):
            if not s: return None
            hit=s.hit(point-direction*2,direction,4)
            return (hit-mid).dot(outward) if hit is not None else None
        for i in range(nb):
            ang=math.tau*i/nb
            arm=at(ang+math.pi/nb,.304*r)
            dh,hh=axial(disc,arm,outward),axial(hub,arm,-outward)
            if dh is not None and hh is not None:
                seats.append(dh-hh)
            axis=at(ang,BOLT_CIRCLE*r)
            if disc and hub and axial(disc,axis,outward) is None and axial(hub,axis,outward) is None:
                lug_bores+=1
            nut=obj("lug."+str(i+1)); stud=obj("stud."+str(i+1))
            xy=axis+Vector((-math.sin(ang)*.034*r,0,math.cos(ang)*.034*r))
            df,nf=axial(disc,xy,-outward),axial(nut,xy,outward)
            if df is not None and nf is not None:
                nut_seats.append(nf-df)
            if stud:
                inside,outside=axial(stud,axis,outward),axial(stud,axis,-outward)
                fasteners+=inside is not None and outside is not None and inside<back-.1*h and outside>face+.06*r
        fixed=self.geo.get(key.rsplit(".",1)[0]+".axle"); inner=obj("inner_race"); outer=obj("outer_race")
        bearing=False; radial=None; contact=None
        if all([fixed,inner,outer,hub,obj("rolling_elements")]):
            rad=Vector((1,0,0)); start=back-.79*h; end=back-.20*h
            point=mid+outward*(start+.5*(end-start))
            sh,ri,ro,hh=(crossings(s,point,rad,r) for s in (fixed,inner,outer,hub))
            if len(sh) and len(ri)>=2 and len(ro)>=2 and len(hh)>=2:
                radial=ro[0]-ri[-1]
                p=mid+outward*(start+.25*(end-start))
                balls=crossings(obj("rolling_elements"),p,rad,r)
                if len(balls)>=2:
                    contact=max(abs(balls[0]-ri[-1]),abs(balls[-1]-ro[0]))
                bearing=(abs(sh[-1]-ri[0])<EPS and abs(ro[-1]-hh[0])<EPS and radial>EPS and
                         contact is not None and contact<EPS)
        pivot=bpy.data.objects.get(key)
        rotating=set(pivot.children_recursive) if pivot else set()
        is_rotating=lambda s: bpy.data.objects.get(s) in rotating
        hierarchy=bool(pivot and pivot.get("joint_type")=="revolute" and inner and outer and
                       is_rotating(key+".outer_race") and is_rotating(key+".hub") and not is_rotating(key+".inner_race"))
        worst=max((abs(v) for v in seats),default=None)
        worst_nut=max((abs(v) for v in nut_seats),default=None)
        brake=q.get("brake","unspecified")
        fitted_drum=obj("brake_drum") is not None and obj("backing_plate") is not None
        brake_ok=fitted_drum if brake=="drum" else obj("brake_drum") is None and obj("backing_plate") is None
        return dict(brake=brake,brake_matches_recipe=brake_ok,unresolved=["brake"] if brake=="unspecified" else [],
                    passed=(bearing and hierarchy and brake_ok and lug_bores==fasteners==nb and len(seats)==len(nut_seats)==nb
                            and worst<EPS and worst_nut<EPS),bearings_seated=bearing,correct_rotating_group=hierarchy,
                    mount_sectors=len(seats),max_flange_error_d=worst,max_nut_seat_error_d=worst_nut,
                    open_bolt_holes=lug_bores,through_studs=fasteners,expected_studs=nb,
                    rolling_space_d=radial,rolling_contact_error_d=contact)

    def names(self,r):
        if r["kind"]=="relief_fit":
            from seat_fitting import select_geometry
            return tuple([o.name for o in select_geometry(r,field) if o.name in self.geo] for field in ("part","host"))
        if r["kind"] in ("fitted_seat","surface_mark","surface_mount","recess_insert","tube_port","edging"):
            from seat_fitting import primary
            return ([o.name for o in primary(bpy.data.objects[r["part"]],"wheel" if bpy.data.objects[r["part"]].get("constructor")=="wheel" else "shell") if o.name in self.geo],
                    [o.name for o in primary(bpy.data.objects[r["host"]],"shell") if o.name in self.geo])
        if r["kind"]=="wheel_clearance":
            return ([n for n in self.by_part[r["part"]] if n.endswith(".tyre")],
                    [n for n in self.by_part[r["host"]] if n in (r["host"]+".body",r["host"]+".opposite")])
        return self.by_part[r["part"]],self.by_part[r["host"]]

    def declared(self,r):
        a,b=self.names(r)
        if not a or not b:
            return dict(passed=False,detail="No mesh on one side of the interface")
        if r["kind"]=="relief_fit":
            if set(a)&set(b):
                return dict(passed=False,detail="Protected and relieved surfaces must be distinct")
            maximum=max((self.measure(x,y)["penetration_sample_d"] for x in a for y in b
                         if self.geo[x].bounds_dist(self.geo[y])==0),default=0)
            return dict(passed=maximum<.003,maximum_penetration_d=maximum,surfaces=[a,b])
        if r["kind"]=="wheel_clearance":
            conflicts=[]
            gap=r.get("min_d",.006)
            # Use the mesh of the finished wheel; this also works on untagged legacy files.
            for side in ("near","far"):
                key=r["part"]+"."+side
                pivot=bpy.data.objects.get(key)
                if pivot is None: continue
                mid=pivot.matrix_world.translation
                for name in wheel_envelopes(key):
                    if (name,gap) not in self.sweep_cache:
                        self.sweep_cache[name,gap]=swept_tool(self.geo[name],mid,max(.0001,gap-.0003))
                    for y in b:
                        if enters_sweep(self.sweep_cache[name,gap],self.geo[y],mid):
                            conflicts.append([name,y])
            m=min((self.measure(x,y) for x in a for y in b),
                  key=lambda v:v["gap_d"]-v["penetration_sample_d"])
            value=m["gap_d"]-m["penetration_sample_d"]
            return dict(passed=not conflicts and value<=r.get("max_d",math.inf),min_d=gap,
                        signed_tyre_sample_d=value,conflicting_sweeps=conflicts,**m)
        if r["kind"]=="edging":
            offsets=[]
            for name in a:
                obj=bpy.data.objects[name]
                pts=obj.data.splines[0].bezier_points
                for p,q in zip(pts, list(pts)[1:]):
                    curve=geometry.interpolate_bezier(p.co,p.handle_right,q.handle_left,q.co,9)
                    offsets.extend(min(self.geo[h].distance(obj.matrix_world@v) for h in b)-obj.data.bevel_depth for v in curve)
            return dict(passed=bool(offsets) and max(offsets)<.003,span_samples=len(offsets),max_unsupported_d=max(offsets,default=None))
        if r["kind"]=="tube_port":
            from seat_fitting import tube_ends
            distances=[min(self.geo[y].distance(bpy.data.objects[x].matrix_world@end.co) for y in b) for x in a
                       for end in tube_ends(bpy.data.objects[x],r.get("end","both"))]
            return dict(passed=bool(distances) and max(distances)<.003,end=r.get("end","both"),max_end_gap_d=max(distances,default=None))
        default={"seat":(-.003,.003),"clearance":(.003,math.inf),"engagement":(.001,math.inf)}
        low,high=default.get(r["kind"],(-.002,.005))
        low,high=r.get("min_d",low),r.get("max_d",high)
        pairs={(x,y):self.measure(x,y) for x in a for y in b}
        def signed(m): return m["gap_d"]-m["penetration_sample_d"]
        def fit(m): return m["penetration_sample_d"] if r["kind"]=="engagement" else signed(m)
        def side(name):
            s=self.geo[name]
            return -1 if s.hi.y<0 else 1 if s.lo.y>0 else 0
        buckets=defaultdict(list)
        for (x,y),m in pairs.items():
            sx,sy=side(x),side(y)
            if sx*sy==-1 and (len(a)>1 or len(b)>1): continue
            buckets[sx or sy].append(m)
        if not buckets: buckets[0]=list(pairs.values())
        worsts=[min(v,key=signed) for v in buckets.values()]
        m=max(worsts,key=lambda v:max(0,low-fit(v),fit(v)-high))
        return dict(passed=all(low-.0004<=fit(v)<=high+.0004 for v in worsts),
                    signed_or_engagement_d=fit(m),sides_checked=len(worsts),
                    min_d=low,max_d=high if math.isfinite(high) else None,**m)

    def report(self,probes,rules,parts,moves):
        from mesh_review import full_review
        from marking import assess_mark
        results=[]
        for q in probes:
            kind=q["kind"]
            if kind=="wheel_mount": m=self.wheel(q)
            elif kind=="wheel_envelope": m=self.wheel_envelope(q)
            elif kind=="glazing": m=self.glass(q)
            elif kind=="louver": m=self.louver(q)
            else: m=dict(passed=False)
            ids=set()
            keys=[q["id"],q.get("pane"),*(q.get("hosts") or [])]
            for name in keys:
                node=bpy.data.objects.get(name) if name else None
                while node and node.name not in parts: node=node.parent
                if node: ids.add(node.name)
            for ref in rules:
                if kind==ref["kind"] and (q["id"].startswith(ref["part"]+".") or q["id"]==ref["part"]):
                    ids.update([ref["part"],ref["host"]])
                    if ref.get("carrier"): ids.add(ref["carrier"])
            results.append(dict(id=q["id"],kind=kind,parts=sorted(ids),basis=q.get("basis","function"),reason=q["reason"],**m))
        for r in rules:
            if r["kind"] in ("glazing","louver"): continue
            m=self.declared(r)
            key=r["part"]+" / "+r["host"]+" ["+r["kind"]+(" "+r["end"] if "end" in r else "")+"]"
            if r["kind"]=="relief_fit":
                key+=" "+",".join(r.get("part_meshes",["primary"]))+" → "+",".join(r.get("host_meshes",["primary"]))
            results.append(dict(id=key,parts=sorted(set((r["part"],r["host"]))),kind=r["kind"],basis=r["basis"],reason=r["reason"],**m))
        for key,p in parts.items():
            if p["kind"]=="decal":
                results.append(dict(**assess_mark(p,self.geo),parts=[key,p["parent"]]))
        return {"units":"reference tyre diameter D","checks":results,"corrections":moves,
                "review":full_review(self,parts,rules,results)}
