"""Build the inferred transverse skin around an actual opening, with replaceable subparts."""
import math
from mathutils import Vector
from apertures import louver, windscreen, octagon as vent_outline


def build_front(rec, layout, parts, groups, points, pos, set_anchor, mesh, empty, diam, repair, records):
    roles=layout["style"]["source_roles"]
    orientation=1 if rec["design"]["direction"]=="right" else -1
    angle=math.radians(layout["style"]["crease_deg"])
    accent=math.radians(layout["style"]["accent_deg"])
    nose=parts[roles["nose"]]
    host=groups[nose["id"]]
    xy=points(nose)
    # Surface samples use measured fore-aft extents at each height of the side shell.
    top=min(y for x,y in xy)+diam*.029
    bottom=max(y for x,y in xy)-diam*.011
    height=bottom-top
    half=max(abs(x) for x in nose["depth"])
    half_world=half*layout["body_scale"]
    corner=min(.15,max(.045,height*.20/(diam*half_world*math.tan(angle))))
    set_anchor(nose)

    def envelope(profile,y):
        y=min(max(y,min(a[1] for a in profile)+.02),max(a[1] for a in profile)-.02)
        xx=[a[0]+(b[0]-a[0])*(y-a[1])/(b[1]-a[1]) for a,b in zip(profile,profile[1:]+profile[:1])
            if (a[1]<=y<b[1]) or (b[1]<=y<a[1])]
        return (max if orientation>0 else min)(xx)

    def panel_point(u,v,inset=0):
        y=top+v*height
        shoulder=max(0,(abs(u)-.57)/.43)
        # Both a plan-view return and a transverse change of height are present.
        turned=shoulder**1.35
        x=envelope(xy,y)-orientation*diam*(.003-.064*(1-turned)+inset)
        y-=diam*.022*(1-abs(u))*(.4+.6*v)
        return pos(x,y,u*half)

    def group(name,parent,donors):
        obj=empty(name,(0,0,0),parent)
        obj["surface_evidence"]="inferred continuation of side motifs"
        obj["motif_sources"]=", ".join(roles[k] for k in donors)
        return obj

    fascia=group("Front formed skin",host,["nose","crease","accent","vent"])
    def ring(name,outer,inner,mat,at_outer,at_inner,parent):
        n=len(outer)
        gauge=.005
        face=[panel_point(u,v,at_outer) for u,v in outer]+[panel_point(u,v,at_inner) for u,v in inner]
        if outer==inner:
            # The return runs in the fore-aft direction. Its sheet thickness is radial.
            cu=sum(u for u,v in outer)/n
            cv=sum(v for u,v in outer)/n
            back=[panel_point(cu+(u-cu)*.989,cv+(v-cv)*.986,depth)
                  for depth in (at_outer,at_inner) for u,v in outer]
        else:
            back=[panel_point(u,v,depth+gauge) for loop,depth in ((outer,at_outer),(inner,at_inner)) for u,v in loop]
        faces=[]
        for i in range(n):
            j=(i+1)%n
            faces.extend([(i,j,j+n,i+n),(i+2*n,i+3*n,j+3*n,j+2*n),
                          (i,i+2*n,j+2*n,j),(i+n,j+n,j+3*n,i+3*n)])
        return mesh(name,face+back,faces,mat,parent,bevel=.0007)

    # Intermediate points let the top and bottom bands turn in plan around the centre.
    exterior=[(-.76,0),(-.36,-.008),(0,-.010),(.36,-.008),(.76,0),(.96,.14),(1,.31),
              (1,.83),(.82,.995),(.36,1),(0,.995),(-.36,1),(-.82,.995),(-1,.83),(-1,.31),(-.96,.14)]
    hole=[(-.64,.27),(-.34,.25),(0,.244),(.34,.25),(.64,.27),(.70,.33),(.75,.40),
          (.71,.53),(.71-corner,.67),(.31,.70),(0,.705),(-.31,.70),(-.71+corner,.67),(-.71,.53),(-.75,.40),(-.70,.33)]
    recess=[(u*.967,.47+(v-.47)*.91) for u,v in hole]
    ring("Folded nose panel",exterior,hole,nose["material"],0,-.004,fascia)
    ring("Intake welt",hole,recess,"steel",-.004,.009,fascia)
    if not repair:
        ring("Intake return walls",recess,recess,"graphite",.009,.069,fascia)
        mesh("Recessed intake back",[panel_point(u,v,.069) for u,v in recess],
             [tuple(range(len(recess)))],"graphite",fascia,fix_normals=False)

    def strip(name,stations,mat,parent):
        # Each station is the leading and trailing pair of a folded sheet.
        verts=[v for st in stations for v in st]
        faces=[(0,1,2,3),tuple(reversed(range(len(verts)-4,len(verts))))]
        for i in range(len(stations)-1):
            for j in range(4):
                faces.append((4*i+j,4*i+(j+1)%4,4*i+4+(j+1)%4,4*i+4+j))
        return mesh(name,verts,faces,mat,parent,bevel=.0018)

    def aperture_half(v):
        hits=[]
        for a,b in zip(recess,recess[1:]+recess[:1]):
            if min(a[1],b[1])<=v<max(a[1],b[1]):
                hits.append(a[0]+(b[0]-a[0])*(v-a[1])/(b[1]-a[1]))
        return max(hits) if hits else .45

    louvers=group("Front louver cassette",fascia,["vent","crease"])
    pitch=layout["style"]["slat_pitch_d"]*diam/height
    count=max(3,min(9,round(.40/pitch)))
    pitch=.39/count
    if not repair:
        for i in range(count):
            v=.28+(i+.5)*pitch
            end=aperture_half(v+.014)-.015
            stations=[]
            for u in (-end,-.35,0,.35,end):
                vv=v+.021*abs(u)/end
                stations.append([panel_point(u,vv,.025),panel_point(u,vv+pitch*.27,.025),
                                 panel_point(u,vv+pitch*.38,.050),panel_point(u,vv+.007,.053)])
            strip("Intake slat %02d"%(i+1),stations,"steel",louvers)

    u0,u1=min(u for u,v in recess),max(u for u,v in recess)
    v0,v1=min(v for u,v in recess),max(v for u,v in recess)
    normalized=[((u-u0)/(u1-u0),(v-v0)/(v1-v0)) for u,v in recess]
    at=lambda u,v:panel_point(u0+(u1-u0)*u,v0+(v1-v0)*v,.009)
    louver("Front intake",at,Vector((orientation,0,0)),normalized,.080,count,mesh,louvers,repair,records,
           [o.name for o in host.children if o.type=="MESH"],"Air throat behind the leading fascia",
           legacy=["Recessed intake back","Intake return walls"]+[o.name for o in louvers.children])

    for sign in (-1,1):
        suffix="L" if sign<0 else "R"
        shoulder=group("Front corner "+suffix,fascia,["crease","vent","accent"])
        # Dark vertical corner inserts echo the narrow vent at the side of the cab.
        uv=[(.79,.33),(.87,.27),(.955,.32),(.969,.57),(.925,.68),(.81,.64)]
        uv=[(sign*u,v) for u,v in uv]
        inner=[(sign*.873+(u-sign*.873)*.76,.47+(v-.47)*.88) for u,v in uv]
        ring("Corner lens bezel "+suffix,uv,inner,"bluegray",-.008,-.015,shoulder)
        if repair:
            from joint_geometry import solid_loops
            vs,fs=solid_loops([panel_point(u,v,-.014) for u,v in inner],[panel_point(u,v,-.011) for u,v in inner])
            mesh("Smoked corner lens "+suffix,vs,fs,"glass",shoulder)
        else:
            mesh("Smoked corner lens "+suffix,[panel_point(u,v,-.014) for u,v in inner],
                 [tuple(range(len(inner)))],"glass",shoulder,fix_normals=False)
        stripe_y=sum(v for x,v in points(parts[roles["accent"]]))/len(points(parts[roles["accent"]]))
        v_end=min(.89,max(.73,(stripe_y-top)/height))
        stations=[]
        for t in (.71,.80,.91,.99):
            v=v_end+(1-t)*half_world*diam/height*math.tan(accent)
            stations.append([panel_point(sign*t,v,-.008),panel_point(sign*t,v+.017,-.008),
                             panel_point(sign*t,v+.017,-.001),panel_point(sign*t,v,-.001)])
        strip("Belt-line return "+suffix,stations,parts[roles["accent"]]["material"],shoulder)

    bumper=parts[roles["bumper"]]
    set_anchor(bumper)
    bp=points(bumper)
    upper=min(y for x,y in bp);lower=max(y for x,y in bp)
    bh=lower-upper
    bhw=max(abs(v) for v in bumper["depth"])
    bumper_group=group("Front bumper crossmember",groups[bumper["id"]],["bumper","crease","blade"])
    # A wide, stepped beam connects the two cheeks. Its cross-section changes across the track.
    stations=[]
    for u,relief,zoff in [(-.99,.060,.04),(-.81,.018,.03),(-.63,0,0),(-.51,.036,.17),
                          (0,.066,.21),(.51,.036,.17),(.63,0,0),(.81,.018,.03),(.99,.060,.04)]:
        y=upper+(zoff+.12)*bh; yb=lower-(zoff+.07)*bh
        p1=envelope(bp,y)-orientation*diam*relief
        p2=envelope(bp,yb)-orientation*diam*(relief+.016)
        stations.append([pos(p1,y,u*bhw),pos(p2,yb,u*bhw),pos(p2-orientation*diam*.10,yb,u*bhw),
                         pos(p1-orientation*diam*.10,y,u*bhw)])
    strip("Stepped bumper beam",stations,bumper["material"],bumper_group)

    blade=parts[roles["blade"]]
    set_anchor(blade)
    sp=points(blade)
    leading=(max if orientation>0 else min)(x for x,y in sp)
    trailing=(min if orientation>0 else max)(x for x,y in sp)
    ztop=min(y for x,y in sp)
    zbottom=max(y for x,y in sp)
    bladehalf=max(abs(v) for v in blade["depth"])
    blade_group=group("Formed lower blade",groups[blade["id"]],["blade","crease","bumper"])
    stations=[]
    for u,back,throat in [(-.99,.012,0),(-.82,0,.26),(-.65,.018,.74),(-.43,.081,.95),
                          (0,.096,1),(.43,.081,.95),(.65,.018,.74),(.82,0,.26),(.99,.012,0)]:
        lead=leading-orientation*diam*back
        trail=trailing+(leading-trailing)*.52*throat
        depth=u*bladehalf
        stations.append([pos(lead-orientation*.014*diam,zbottom-4-diam*.027*throat,depth),
                         pos(lead,zbottom-diam*.012*throat,depth),
                         pos(trail,zbottom-1-diam*.012*throat,depth),pos(trail,ztop+(zbottom-ztop)*.62*throat,depth)])
    strip("Swept lower blade",stations,"graphite",blade_group)

    glass=parts[roles["glass"]]
    set_anchor(glass)
    gp=points(glass)
    ytop=min(q[1] for q in gp)
    ybot=max(q[1] for q in gp)
    ghw=max(abs(v) for v in glass["depth"])
    seals=group("Glazing and perimeter seals",groups[glass["id"]],["glass","crease"])
    def glazing_point(u,t,offset=0):
        # Follow the actual windscreen loft and anchor all seals and wiper arms to its face.
        y=ytop+t*(ybot-ytop)
        corner_weight=max(0,(abs(u)-.44)/.56)
        # The side outline also contains the cut edge of the pane. Continue the face's rake
        # into the lower seal rather than wrapping the glass surface around that cut edge.
        if repair:
            ya,yb=ytop+.07*(ybot-ytop),ytop+.88*(ybot-ytop)
            face=envelope(gp,ya)+(envelope(gp,yb)-envelope(gp,ya))*(y-ya)/(yb-ya)
        else:
            face=envelope(gp,y)
        x=face-orientation*diam*(.050*corner_weight**1.4-offset)
        return pos(x,y,u*ghw)
    carrier=groups.get(glass["parent"])
    hosts=[o for o in carrier.children if o.type=="MESH"] if carrier else []
    windscreen(glazing_point,orientation,mesh,groups[glass["id"]],repair,records,hosts,glass["id"]+".body")
    if repair:
        # Two supported wipers on the glazing. Each arm reaches a pivot in the lower seal.
        for sg in (-1,1):
            tag="L" if sg<0 else "R"
            path=[(sg*.10,.88),(sg*.30,.84),(sg*.48,.79),(sg*.68,.74)]
            stations=[]
            for u,t in path:
                stations.append([glazing_point(u,t,-.008),glazing_point(u,t+.012,-.008),
                                 glazing_point(u,t+.012,.001),glazing_point(u,t,.001)])
            strip("Wiper rubber "+tag,stations,"rubber",seals)
            stations=[]
            for u,t,z in [(sg*.68,.983,.003),(sg*.62,.95,.012),(sg*.43,.86,.013),(sg*.37,.83,.001)]:
                stations.append([glazing_point(u,t,z),glazing_point(u+.011,t,z),
                                 glazing_point(u+.011,t,z+.006),glazing_point(u,t,z+.006)])
            strip("Wiper pivot arm "+tag,stations,"graphite",seals)
    else:
        for t,name in [(.042,"Upper glazing seal"),(.944,"Lower glazing seal")]:
            rails=[]
            for u in (-.985,-.77,-.44,0,.44,.77,.985):
                rails.append([glazing_point(u,t,.011),glazing_point(u,t+.026,.011),
                              glazing_point(u,t+.026,-.002),glazing_point(u,t,-.002)])
            strip(name,rails,"rubber",seals)
        for sign in (-1,1):
            rails=[]
            for u,t in [(sign*.07,.897),(sign*.30,.858),(sign*.52,.788),(sign*.72,.736)]:
                rails.append([glazing_point(u,t,.014),glazing_point(u,t+.014,.014),glazing_point(u,t+.014,.005),glazing_point(u,t,.005)])
            strip("Wiper blade "+("L" if sign<0 else "R"),rails,"graphite",seals)



def build_service_surfaces(rec, layout, groups, vehicle, mesh, empty, repair, records):
    """Seat inferred roof and rear details on evaluated host skins by ray intersection."""
    import bpy
    from mathutils.bvhtree import BVHTree
    donors=rec.get("design",{}).get("service_surfaces")
    if not donors:
        return
    bpy.context.view_layer.update()
    deps=bpy.context.evaluated_depsgraph_get()
    forward=1 if rec["design"]["direction"]=="right" else -1
    pitch=layout["style"].get("slat_pitch_d",.025)
    for view in ("roof","rear"):
        key=donors[view]
        base=vehicle.objects.get(key+".body")
        if base is None:
            continue
        eval_obj=base.evaluated_get(deps)
        geo=eval_obj.to_mesh()
        verts=[eval_obj.matrix_world@v.co for v in geo.vertices]
        polygons=[tuple(f.vertices) for f in geo.polygons]
        bvh=BVHTree.FromPolygons(verts,polygons)
        eval_obj.to_mesh_clear()
        lo=Vector([min(v[i] for v in verts) for i in range(3)])
        hi=Vector([max(v[i] for v in verts) for i in range(3)])
        span=hi-lo
        normal=Vector((0,0,1)) if view=="roof" else Vector((-forward,0,0))
        group=empty(view.capitalize()+" service detail",(lo+hi)*.5,groups[key])
        group["surface_evidence"]="inferred from the housing seam, side grille and service loop"
        group["motif_sources"]=", ".join(donors.values())
        def surface(u,v,offset):
            if view=="roof":
                x=lo.x+span.x*(u if forward>0 else 1-u)
                query=Vector((x,lo.y+span.y*v,hi.z+2))
            else:
                query=Vector(((lo.x-2) if forward>0 else (hi.x+2),lo.y+span.y*u,lo.z+span.z*v))
            hit=bvh.ray_cast(query,-normal)
            return hit[0]+normal*offset if hit[0] is not None else None
        def solid(name,uv,thickness,material,base_offset=.002,support=None):
            back=[surface(u,v,base_offset) for u,v in uv]
            if repair and support is not None and view=="roof" and all(p is not None for p in back):
                from joint_geometry import Surface
                bpy.context.view_layer.update()
                mounted=Surface(support,deps)
                back=[mounted.hit(p+normal,-normal,2) for p in back]
            face=[p+normal*thickness if p is not None else None for p in back]
            if any(q is None for q in back+face):
                return
            n=len(uv)
            fs=[tuple(reversed(range(n))),tuple(range(n,2*n))]
            fs.extend((i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n))
            return mesh(name,back+face,fs,material,group,bevel=.0006 if repair else .0015)
        def octagon(x,y,r,b,c,d):
            return [(x+c,y),(r-c,y),(r,y+d),(r,b-d),(r-c,b),(x+c,b),(x,b-d),(x,y+d)]
        if view=="roof":
            for ix,(l,r) in enumerate(((.28,.56),(.58,.85))):
                panel=octagon(l,.20,r,.80,.026,.064)
                gasket=solid("Top lid gasket "+str(ix),panel,.016,"rubber",0 if repair else .002)
                lid=solid("Top formed cover "+str(ix),octagon(l+.008,.215,r-.008,.785,.025,.058),.013,base.data.materials[0].name,.016,gasket)
                for v in (.28,.72):
                    solid("Cover raised crease",octagon(l+.031,v,r-.029,v+.015,.006,.004),.006,"alloy",.029,lid)
            for v in (.36,.44,.52,.60):
                solid("Roof vent lip",octagon(.19,v,.249,v+.023,.008,.007),.010,"graphite",0 if repair else .008)
        else:
            panel=octagon(.13,.23,.87,.80,.10,.13)
            n=max(4,min(10,round(.4*span.z/pitch)))
            if not repair:
                solid("Rear cassette flange",panel,.022,"steel")
                solid("Rear cassette recess",octagon(.17,.27,.83,.76,.09,.12),.010,"graphite",.022)
                n=max(4,min(10,round(.4*span.z/pitch)))
                for i in range(n):
                    v=.32+.36*(i+.5)/n
                    side=.22+(.45-abs(v-.52))*.06
                    solid("Rear return slat %02d"%(i+1),octagon(side,v,1-side,v+.021,.017,.004),.013,"bluegray",.032)
            at=lambda u,v:surface(.13+.74*u,.23+.57*v,0)
            louver("Rear cassette",at,normal,vent_outline(.12,.18),min(.085,span.x*.3),n,mesh,group,repair,
                   records,[base.name],"Recessed rear service grille inferred from the side vent",cutters=[base],
                   legacy=[o.name for o in group.children],metal="bluegray")
