"""Construct recesses from the actual host surface. The same sightlines test the legacy meshes."""
import math
from functools import lru_cache

import bpy
from mathutils import Vector
from joint_geometry import Surface, paired_polygons, ring_mesh, solid_loops, subtract


def octagon(x=.08,y=.12):
    return [(x,0),(1-x,0),(1,y),(1,1-y),(1-x,1),(x,1),(0,1-y),(0,y)]


def section_height(loop,v):
    hits=[a[0]+(b[0]-a[0])*(v-a[1])/(b[1]-a[1]) for a,b in zip(loop,loop[1:]+loop[:1])
          if min(a[1],b[1])<=v<max(a[1],b[1])]
    return min(hits),max(hits)


def louver(name, at, normal, outline, depth, count, mesh, group, repair, records, hosts,
           reason, cutters=(), legacy=(), metal="graphite"):
    """An annular return seats in the host. Blade endpoints terminate at the inside walls."""
    normal=Vector(normal).normalized()
    cx=sum(u for u,v in outline)/len(outline)
    cy=sum(v for u,v in outline)/len(outline)
    inset=lambda factor:[(cx+(u-cx)*factor,cy+(v-cy)*factor) for u,v in outline]
    inner,cut=inset(.86),inset(.94)
    rim=min(.004,depth*.08)
    def loop(poly,z):
        return [at(u,v)+normal*z for u,v in poly]
    blades=[]
    if repair:
        for obj in cutters:
            subtract(obj,[solid_loops(loop(cut,.18),loop(cut,-depth*1.22))])
        frame=ring_mesh(mesh,name+".return",
                        [loop(outline,0),loop(outline,rim),loop(inner,rim),loop(inner,-depth*.87),
                         loop(cut,-depth*.87),loop(cut,0)],metal,group)
        top,bottom=min(y for x,y in inner),max(y for x,y in inner)
        pitch=(bottom-top)/(count+1)
        for i in range(count):
            v=top+pitch*(i+1)
            corners=[(v-pitch*.09,-depth*.17),(v+pitch*.09,-depth*.17),
                     (v+pitch*.31,-depth*.53),(v+pitch*.12,-depth*.53)]
            rings=[]
            for k in range(7):
                f=k/6
                rings.append([at(l+(r-l)*f,vv)+normal*z
                              for vv,z in corners for l,r in [section_height(inner,vv)]])
            from joint_geometry import band_faces
            obj=mesh(name+".blade.%02d"%(i+1),sum(rings,[]),
                     [tuple(reversed(range(4))),tuple(range(24,28)),*band_faces(4,7)],"steel",group)
            blades.append(obj.name)
            # Tag material vertices so the verifier also measures edits to the blade itself.
            for label, indices in (("Support A", list(range(4))), ("Support B", list(range(24,28)))):
                obj.vertex_groups.new(name=label).add(indices, 1., "REPLACE")
        frame_name=frame.name
    else:
        frame_name=None
    starts=[at(i/8,j/32)+normal*(rim+.006) for i in range(2,7) for j in range(4,29)]
    records.append(dict(id=name,kind="louver",reason=reason,ray= -normal,starts=starts,
                        length=depth*.84+rim+.006,hosts=list(hosts),
                        members=blades+([frame_name] if frame_name else []) if repair else list(legacy),
                        frame=frame_name,blades=blades,nominal_count=count))


def side_vent(rule,part,host,sign,suffix,xy,pos,mesh,group,repair,records,diam):
    surf=Surface(host,bpy.context.evaluated_depsgraph_get())
    outward=Vector((0,sign,0))
    (x0,y0),(x1,y1)=xy
    w,h=abs(x1-x0),abs(y1-y0)
    mx,my=(x0+x1)/2,(y0+y1)/2
    for scale in (1,.96,.90,.84,.76,.65):
        @lru_cache(None)
        def at(u,v):
            p=pos(mx+(u-.5)*w*scale,my+(v-.5)*h*scale,0)
            p.y=surf.lo.y-1 if sign<0 else surf.hi.y+1
            return surf.hit(p,-outward)
        if all(at(u,v) is not None for u,v in octagon()+[(.5,0),(.5,1),(0,.5),(1,.5),(.5,.5)]):
            break
    else:
        records.append(dict(id=part["id"]+suffix,kind="unresolved",reason="No continuous host under the proposed vent"))
        return
    depth=max(.009,min(.092,w/diam*.26,h/diam*.27))
    root=part["id"]+suffix
    old=[root]+[o.name for o in group.children if o.name.startswith(root+".slat.")]
    louver(root,at,outward,octagon(),depth,max(3,min(12,round(h/diam*41))),mesh,group,repair,records,
           [host.name],rule["reason"],cutters=[host],legacy=old)
    records[-1]["fitted_footprint"]=scale


def glazing_record(name,front,normal,probes,frames,pane,hosts,records,reason):
    records.append(dict(id=name,kind="glazing",reason=reason,starts=[front(p)+normal*.045 for p in probes],
                        ray=-normal,pane=pane,frames=frames,hosts=hosts))


def fixed_side_window(rule, parts, groups, points, pos, anchor, mesh, repair, records, diameter):
    pane,seal=parts[rule["part"]],parts[rule["host"]]
    anchor(seal)
    outer,inner=paired_polygons(points(seal),points(pane))
    center=sum(inner,Vector((0,0)))/len(inner)
    targets=[center]+[center.lerp(p,.54) for p in inner[::max(1,len(inner)//7)]]
    carrier=groups.get(rule.get("carrier"))
    carrier_meshes=[o for o in carrier.children if o.type=="MESH" and o.name.startswith(carrier.name+".")] if carrier else []
    sides=[(-1,".body",seal["depth"][0])]
    if pane["mirror"]:
        sides.append((1,".opposite",-seal["depth"][0]))
    cuts=[]
    for sign,suffix,d in sides:
        normal=Vector((0,sign,0))
        def flat(p):
            return pos(p.x,p.y,d)
        def loop(t,z):
            return [flat(a.lerp(b,t))-normal*z for a,b in zip(inner,outer)]
        pane_name=pane["id"]+suffix
        seal_name=seal["id"]+suffix
        if repair:
            # Two lips hold the edge of the pane; the outer groove receives the metal surround.
            sections=[(1,0),(.27,0),(0,.004),(0,.0115),(.22,.0115),(.22,.0225),(0,.0225),
                      (0,.029),(.52,.036),(1,.033),(1,.026),(.84,.026),(.84,.016),(1,.016)]
            ring_mesh(mesh,seal_name,[loop(t,z) for t,z in sections],seal["material"],groups[seal["id"]])
            ring_mesh(mesh,seal_name+".carrier",[loop(1.14,.002),loop(1.14,.108),loop(.99,.108),
                      loop(.99,.026),loop(.85,.026),loop(.85,.016),loop(1.02,.016),loop(1.02,.002)],
                      rule.get("surround_material","alloy"),groups[seal["id"]])
            vs,fs=solid_loops(loop(.21,.0115),loop(.21,.0225))
            mesh(pane_name,vs,fs,pane["material"],groups[pane["id"]])
            cuts.append(loop(.985,0))
            # The narrow line visible on this pane is represented as a bonded strip on its inner face.
            for child in parts.values():
                if child["parent"]==pane["id"] and child.get("feature")=="bonded_glass_strip" and (sign<0 or child["mirror"]):
                    curve=[Vector(p) for p in points(child)]
                    a,b=curve[0],curve[-1]
                    right=Vector((b.y-a.y,a.x-b.x)).normalized()*max(.5,child["size"]*diameter)
                    band=[v+right for v in curve]+[v-right for v in reversed(curve)]
                    vs,fs=solid_loops([flat(p)-normal*.0225 for p in band],[flat(p)-normal*.023 for p in band])
                    mesh(child["id"]+suffix,vs,fs,child["material"],groups[child["id"]])
        glazing_record(pane_name,flat,normal,targets,[seal_name],pane_name,
                       [o.name for o in carrier_meshes],records,rule["reason"])
        records[-1]["capture"]=[p+normal*.045 for p in loop(.12,0)[::max(1,len(inner)//8)]]
    if repair and cuts and carrier_meshes:
        other=cuts[-1] if len(cuts)>1 else [p+Vector((0,.40,0)) for p in cuts[0]]
        front=[p-Vector((0,.035,0)) for p in cuts[0]]
        back=[p+Vector((0,.035,0)) for p in other]
        for ob in carrier_meshes:
            subtract(ob,[solid_loops(front,back)])


def windscreen(at, direction, mesh, group, repair, records, hosts, pane_name):
    normal=Vector((direction,0,0))
    us=[i/12 for i in range(13)]
    ts=[i/6 for i in range(7)]
    outline=[(u,0) for u in us]+[(1,t) for t in ts[1:]]+[(u,1) for u in reversed(us[:-1])]+[(0,t) for t in reversed(ts[1:-1])]
    def pointed(u,t,offset):
        return at(2*u-1,t,0)+normal*offset
    def ring(s,z):
        return [pointed(.5+(u-.5)*s,.5+(t-.5)*s,z) for u,t in outline]
    frame="Windscreen seal channel"
    if repair:
        for obj in hosts:
            subtract(obj,[solid_loops(ring(.985,.13),ring(.985,-.52))])
        ring_mesh(mesh,frame,[ring(1.01,.004),ring(.927,.004),ring(.918,-.001),ring(.918,-.008),
                              ring(.952,-.008),ring(.952,-.019),ring(.918,-.019),ring(.918,-.026),
                              ring(1.012,-.034)],"rubber",group)
        vs=[]
        for z in (-.008,-.019):
            vs += [pointed(.5+(u-.5)*.95,.5+(t-.5)*.95,z) for t in ts for u in us]
        nu=len(us); nv=len(ts); layer=nu*nv
        fs=[tuple(offset+k for k in (i,i+1,i+1+nu,i+nu)) for offset in (0,layer)
            for j in range(nv-1) for col in range(nu-1) for i in (j*nu+col,)]
        boundary=list(range(nu))+list(range(2*nu-1,layer,nu))+list(range(layer-2,layer-nu-1,-1))+list(range(layer-2*nu,0,-nu))
        fs += [(a,b,b+layer,a+layer) for a,b in zip(boundary,boundary[1:]+boundary[:1])]
        mesh(pane_name,vs,fs,"glass",group)
    samples=[(u,t) for u in (.22,.45,.7) for t in (.25,.5,.75)]
    glazing_record("windscreen",lambda p:pointed(*p,0),normal,samples,
                   [frame] if repair else ["Upper glazing seal","Lower glazing seal"],pane_name,
                   [o.name for o in hosts],records,"Wrapped windscreen sits inside the perimeter seal; cabin volume behind")
    sections=[(u,t) for u in (.20,.50,.80) for t in (.031,.969)]
    sections += [(u,t) for t in (.20,.50,.80) for u in (.031,.969)]
    records[-1]["capture"]=[pointed(u,t,.045) for u,t in sections]
