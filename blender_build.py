"""Compile a validated recipe into an editable Blender assembly and a self-contained GLB."""
import json
import math
import sys
from pathlib import Path

import bpy
import bmesh
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from recipe import points_px, wheel_frame
from wheel_spec import resolve as wheel_spec, rim_topology
from vehicle_design import layout
from interface_rules import relations
from apertures import side_vent, fixed_side_window
from joint_geometry import paired_polygons
from wheel_end import fixed_beam, install_end
from interface_audit import Inspector, relief
from seat_fitting import fit_attachments, refine_pockets, route_outside
from marking import fit_marks

job = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text(encoding="utf-8"))
out = Path(job["output"])
rec = json.loads((out / "recipe.json").read_text(encoding="utf-8"))
W, H = job["image_size"]
x_origin, ground, D = wheel_frame(rec, W, H)
design=layout(rec,W,H)
manual_width=job["width_scale"]
engineering = job.get("interface_mode", "off") == "repair"
rules = relations(rec)
yscale=manual_width*design["body_scale"]
camera_spec=design["camera"]
skin_template=rec.get("design",{}).get("skin_template")
roles=design["style"].get("source_roles",{}) if skin_template=="faceted_cab" else {}
active_anchor=None
cab_taper_active=False
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene["reference_size"]=[W,H]
vehicle = bpy.data.collections.new("Assembly")
scene.collection.children.link(vehicle)
studio = bpy.data.collections.new("Studio")
scene.collection.children.link(studio)
worldp = {}
groups = {}
tau = 2 * math.pi


def wheel_depth(part):
    return tuple(a*manual_width for a in design["wheel_depths"].get(part["id"],part["depth"]))


def set_anchor(part):
    global active_anchor,cab_taper_active
    cab_taper_active=False
    if part is not None and roles:
        top=parts[roles["glass"]]["parent"]
        node=part
        while top and node:
            if node["id"]==top:
                cab_taper_active=True
                break
            node=parts.get(node["parent"])
    if part is None or not camera_spec:
        active_anchor=None
        return
    if part["kind"]=="wheel":
        a,b=wheel_depth(part)
        active_anchor=a+(b-a)*part.get("hub_recess",.16)
    else:
        refpart=parts[part["parent"]] if part["kind"]=="decal" else part
        active_anchor=refpart["depth"][0]*yscale


def xz(px,py,anchor=None):
    if not camera_spec or anchor is None:
        return (px-x_origin)/D,(ground-py)/D
    u,v=camera_spec["principal_px"]
    scale=1+(anchor-camera_spec["plane_y"]*manual_width)/camera_spec["distance_d"]
    return ((u-x_origin+(px-u)*scale)/D, (ground-v+(v-py)*scale)/D)


def xyz(px,py,depth):
    taper=1.0
    if cab_taper_active:
        frac=min(1,max(0,(cab_belt_y-py)/max(1,cab_belt_y-cab_top_y)))
        taper-=.105*frac**1.2
    anchored=active_anchor*taper if active_anchor is not None else None
    x,z=xz(px,py,anchored)
    return Vector((x,depth*yscale*taper,z))


def attach(obj, origin, parent=None):
    vehicle.objects.link(obj)
    origin = Vector(origin)
    obj.parent = parent
    obj.location = origin - worldp[parent.name] if parent else origin
    worldp[obj.name] = origin
    return obj


def empty(name, origin, parent=None):
    obj = bpy.data.objects.new(name, None)
    obj.empty_display_type = 'PLAIN_AXES'
    obj.empty_display_size = .06
    return attach(obj, origin, parent)


def linear(s):
    s = s / 255
    return s / 12.92 if s <= .04045 else ((s + .055) / 1.055)**2.4


from surface_palette import palette_for
palette,base_class=palette_for(rec)
mats = {}
for name, (color, metal, rough) in palette.items():
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*[linear(v) for v in bytes.fromhex(color)], 1)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = mat.diffuse_color
    bsdf.inputs["Metallic"].default_value = metal
    bsdf.inputs["Roughness"].default_value = rough
    if engineering and base_class[name]=="glass":
        bsdf.inputs["Metallic"].default_value=.025
        bsdf.inputs["Transmission Weight"].default_value=.36
        bsdf.inputs["IOR"].default_value=1.48
        bsdf.inputs["Coat Weight"].default_value=.18
    mats[name] = mat


def mesh(name, vertices, faces, material, parent, origin=None, smooth=False, bevel=0, fix_normals=True):
    verts = [Vector(v) for v in vertices]
    mid = Vector(origin) if origin is not None else sum(verts, Vector((0,0,0))) / len(verts)
    data = bpy.data.meshes.new(name)
    data.from_pydata([v - mid for v in verts], [], faces)
    data.update()
    if fix_normals:
        bm = bmesh.new()
        bm.from_mesh(data)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        bm.to_mesh(data)
        bm.free()
    data.materials.append(mats[material] if isinstance(material, str) else material)
    obj = attach(bpy.data.objects.new(name, data), mid, parent)
    if smooth:
        for f in data.polygons:
            f.use_smooth = True
    if bevel > 0:
        mod = obj.modifiers.new("Edge radius", 'BEVEL')
        mod.width, mod.segments, mod.limit_method = bevel, 3, 'ANGLE'
        mod.harden_normals = True
        norm = obj.modifiers.new("Face normals", 'WEIGHTED_NORMAL')
        norm.keep_sharp = True
    return obj


def profile(name, xy, d0, d1, material, parent, radius=0, sections=None, construction=None):
    n=len(xy)
    cx=sum(q[0] for q in xy)/n
    cy=sum(q[1] for q in xy)/n
    rings=sections or [(0,1,1,0,0),(1,1,1,0,0)]
    vertices=[]
    for t,sx,sz,ox,oz in rings:
        depth=d0+t*(d1-d0)
        vertices.extend(xyz(cx+(x-cx)*sx+D*ox,cy+(y-cy)*sz-D*oz,depth) for x,y in xy)
    last=(len(rings)-1)*n
    faces=[tuple(reversed(range(n))),tuple(range(last,last+n))]
    for j in range(len(rings)-1):
        base=j*n
        faces.extend((base+i,base+(i+1)%n,base+n+(i+1)%n,base+n+i) for i in range(n))
    if construction:
        shell_faces=faces[2:] if construction["form"]=="perimeter_band" else faces
        obj=mesh(name,vertices,shell_faces,material,parent)
        wall=obj.modifiers.new("Formed wall","SOLIDIFY")
        wall.thickness=construction["wall_d"]
        wall.offset=-1
        wall.use_even_offset=False
        edge=obj.modifiers.new("Fold radius","BEVEL")
        edge.width=min(radius,wall.thickness*.32)
        edge.segments=3
        obj["construction"]=construction["form"]
        return obj
    return mesh(name,vertices,faces,material,parent,bevel=radius)


def cross_section(name, center, radius, half_width, section, material, parent,
                  outward=-1, segments=96, holes=None, bolts=0):
    # Rotate one radial/axial profile around the Y axis. Optional gaps form real rim openings.
    cx, cy, cz = center
    verts=[]
    faces=[]
    rings=len(section)
    for r, s in section:
        for j in range(segments):
            a = tau*j/segments
            verts.append((cx+radius*r*math.cos(a),cy+outward*half_width*s,cz+radius*r*math.sin(a)))
    for i in range(rings):
        next_i=(i+1)%rings
        if bolts and i in (0,rings-2):
            continue
        for j in range(segments):
            if holes and i in holes["bands"] and j % holes["period"] in holes["gap"]:
                continue
            k=(j+1)%segments
            faces.append((i*segments+j,i*segments+k,next_i*segments+k,next_i*segments+j))
    # Close the cut ends through the thickness of the punched dish.
    if holes:
        f,b=holes["bands"]
        for j in range(segments):
            active=j % holes["period"] in holes["gap"]
            before=(j-1)%holes["period"] in holes["gap"]
            if active != before:
                faces.append((f*segments+j,(f+1)*segments+j,b*segments+j,(b+1)*segments+j))
            if active:
                k=(j+1)%segments
                faces.extend([(f*segments+j,(b+1)*segments+j,(b+1)*segments+k,f*segments+k),
                              ((f+1)*segments+j,b*segments+j,b*segments+k,(f+1)*segments+k)])
    if bolts:
        from wheel_end import perforated_disc
        perforated_disc(verts,faces,center,radius,segments,rings,bolts)
    obj=mesh(name,verts,faces,material,parent,origin=center,smooth=True)
    if bolts:
        obj["bolt_bores"]=bolts
    return obj


def cylinder_y(name, center, r, half_width, material, parent, seg=36):
    verts=[]
    for y in (-half_width,half_width):
        for i in range(seg):
            ang=tau*i/seg
            verts.append((center[0]+r*math.cos(ang),center[1]+y,center[2]+r*math.sin(ang)))
    faces=[tuple(reversed(range(seg))),tuple(range(seg,2*seg))]
    faces.extend((i,(i+1)%seg,(i+1)%seg+seg,i+seg) for i in range(seg))
    return mesh(name,verts,faces,material,parent,origin=center,bevel=min(r*.08,half_width*.16))


def wheel_radius(part,xy):
    radius=(xy[2][1]-xy[1][1])/(2*D)
    if camera_spec and part["id"]!=rec["reference_wheel"]:
        # The upper tyre edge blends into the arch; the hub and ground are stronger anchors.
        hub_z=xz(*xy[0],active_anchor)[1]
        radius=(radius+2*max(.65*radius,min(1.35*radius,hub_z)))/3
    return radius


def wheelset(part, xy, parent):
    key = part["id"]
    r=wheel_radius(part,xy)
    d0,d1=wheel_depth(part)
    depth=(d0+d1)/2
    half=(d1-d0)/2
    axle_x=xz(xy[0][0],xy[0][1],active_anchor)[0]
    center=Vector((axle_x,0,r))
    sides=[(depth,-1,"near")]
    if part["mirror"]:
        sides.append((-depth,1,"far"))
    recess=part.get("hub_recess")
    shift=(.84-(1-2*recess)) if recess is not None else 0
    spec=wheel_spec(part,mats)
    bolted=spec["mount"]=="bolted_cartridge"
    lug_count=spec.get("bolt_count",0)
    if engineering and bolted:
        fixed_beam(mesh,key,center,sides,r,half,shift,parent)
    elif bolted:
        cylinder_y(key+".axle", center if part["mirror"] else (axle_x,depth,r),
                   .14*r, abs(depth) if part["mirror"] else half, "steel", parent)
    for y, sign, side in sides:
        mid=Vector((axle_x,y,r))
        prefix=key+"."+side
        pivot=empty(prefix, mid, parent)
        pivot["mount"]=spec["mount"]
        pivot["brake"]=spec["brake"]
        pivot["construction_basis"]=spec["reason"]
        probes.append(dict(id=prefix,kind="wheel_mount" if bolted else "wheel_envelope",reason=spec["reason"],
                           basis="reference" if spec["basis"]=="seen" else "function",brake=spec["brake"],
                           mid=mid,r=r,half=half,sign=sign,shift=shift,lugs=lug_count))
        pivot["joint_type"]="revolute"
        pivot["axis_blender_local"]=[0.0,1.0,0.0]
        pivot["axis_gltf_local"]=[0.0,0.0,-1.0]
        pivot["evidence"]="assumed opposite side" if side=="far" else "observed hub; depth assumed"
        pivot.lock_location=(True,True,True)
        pivot.lock_rotation=(True,False,True)
        tire=[(.68,-.87),(.73,-.99),(.89,-.99),(.96,-.88),(.995,-.70),
              (1,-.56),(1,-.36),(.982,-.335),(.982,-.309),(1,-.288),
              (1,.06),(.982,.08),(.982,.105),(1,.122),(1,.47),(.984,.495),
              (.984,.52),(1,.541),(.997,.68),(.966,.87),(.905,.965),
              (.830,1.02),(.756,1.015),(.688,.93)]
        if spec["tyre"]=="smooth":
            tire=[pair for i,pair in enumerate(tire) if i not in (6,7,8,9,10,11,12,13,14,15,16,17)]
        if engineering:
            bead = [(.708,-.96),(.703,-.90),(.685,-.78),(.682,-.60),(.682,.66),
                    (.688,.78),(.705,.86),(.724,.90),(.754,.93),(.758,.955)]
            tire = tire[1:-3] + [(.830,1.02),(.792,1.015),(.770,.984)] + list(reversed(bead))
        tyre=cross_section(prefix+".tyre",mid,r,half,tire,"rubber",pivot,sign)
        if engineering:
            tyre["sweep_section"]=[v for pair in tire for v in pair]
            tyre["sweep_radius"]=r
            tyre["sweep_half_width"]=half
            tyre["outward"]=sign
        rim=[(.68,.96),(.729,.985),(.762,.98),(.760,.912),(.726,.868),
             (.682,.82),(.658,.60),(.656,-.70),(.67,-.76),(.691,-.75)]
        if engineering:
            rim = bead + [(.756,.975),(.740,.985),(.712,.968),(.687,.925),(.666,.84),
                          (.649,.73),(.649,-.76),(.665,-.875),(.689,-.962)]
        cross_section(prefix+".lip",mid,r,half,rim,"alloy",pivot,sign)
        plate_pos=min(.32,1-2*part.get("hub_recess",.16)-.5) if "hub_recess" in part else .32
        if not engineering and bolted:
            cylinder_y(prefix+".inner_plate",(axle_x,y+sign*half*plate_pos,r),r*.649,half*.044,
                       "graphite",pivot,seg=72)
        dish=[(.21,.68),(.305,.72),(.40,.61),(.565,.61),(.642,.71),(.687,.89),
              (.696,.83),(.65,.62),(.565,.49),(.40,.49),(.30,.60),(.21,.56)]
        bolts=lug_count if engineering and bolted else 0
        divisions,openings=rim_topology(spec,bolts)
        if shift:
            dish=[(rad,off-shift*max(0,min(1,(.69-rad)/.42))) for rad,off in dish]
        if engineering:
            dish[4:8]=[(.644,.74),(.67835,.89),(.658,.795),(.642,.62)]
            dish[0:2]=[(.21,.68-shift),(.397,.68-shift)]
            dish[-2:]=[(.397,.56-shift),(.21,.56-shift)]
        disc=cross_section(prefix+".vented_rim",mid,r,half,dish,part["material"],pivot,sign,
                      segments=divisions,holes=openings,bolts=bolts)
        ring=[(.651,.92),(.686,.985),(.701,.984),(.702,.954),(.682,.917),(.650,.901)]
        if engineering:
            ring = [(.687,.925),(.712,.968),(.740,.985),(.740,.997),(.709,.983),(.685,.944)]
        if "trim_material" in spec:
            cross_section(prefix+".trim",mid,r,half,ring,spec["trim_material"],pivot,sign)
        cap_material=spec.get("cap_material","graphite")
        if engineering and bolted:
            install_end(mesh,empty,mid,sign,prefix,r,half,shift,pivot,parent,spec)
            continue
        if not bolted:
            face=(.68-shift)*half
            back=(.56-shift)*half
            cap_depth=(.84-shift)*half
            from wheel_end import turned
            cap=turned(mesh,prefix+".cap",mid,sign,[(.213*r,back),(.210*r,face),(.19*r,cap_depth)],
                       cap_material,pivot,origin=mid+Vector((0,sign*cap_depth,0)),solid=True)
            cap["function"]="Visible hub envelope; attachment and bearing geometry unresolved"
            continue
        cylinder_y(prefix+".hub", (axle_x,y+sign*(.70-shift)*half,r),r*.24,.115*half,"graphite",pivot)
        cylinder_y(prefix+".cap", (axle_x,y+sign*(.84-shift)*half,r),r*.115,.08*half,cap_material,pivot)
        for i in range(lug_count):
            ang=tau*i/lug_count
            pos=(axle_x+.27*r*math.cos(ang),y+sign*(.78-shift)*half,r+.27*r*math.sin(ang))
            cylinder_y(prefix+".lug."+str(i+1),pos,r*.024,half*.045,"steel",pivot,seg=6)


def tube(name, xy, depth, diameter_radius, material, parent):
    points=[xyz(x,y,depth) for x,y in xy]
    mid=points[0]
    data=bpy.data.curves.new(name, 'CURVE')
    data.dimensions='3D'
    data.resolution_u=5
    data.bevel_depth=diameter_radius
    data.bevel_resolution=3
    data.use_fill_caps=True
    spline=data.splines.new('BEZIER')
    spline.bezier_points.add(len(xy)-1)
    for p, v in zip(spline.bezier_points,points):
        p.co=v-mid
        p.handle_left_type=p.handle_right_type='AUTO'
    data.materials.append(mats[material])
    return attach(bpy.data.objects.new(name,data),mid,parent)


def rectangle(a,b):
    x0,x1=sorted((a[0],b[0]))
    y0,y1=sorted((a[1],b[1]))
    return [(x0,y0),(x1,y0),(x1,y1),(x0,y1)]


def grille(key, xy, d0, d1, part, group, sign):
    quad=rectangle(*xy)
    profile(key,quad,d0,d1,part["material"],group,.004)
    (x0,y0),_,(x1,y1),_=quad
    n=max(3,min(12,round((y1-y0)/D*41)))
    front=d0 if sign<0 else d1
    for i in range(1,n+1):
        v=y0+(y1-y0)*i/(n+1)
        h=(y1-y0)/(n+1)*.28
        profile(key+".slat."+str(i),rectangle((x0+1,v),(x1-1,v+h)),front-.002,front+.002,"steel",group,.001)


def decal(part, xy, group):
    texfile = out / "textures" / (part["id"]+".png")
    mat=bpy.data.materials.new(part["id"]+".transfer")
    mat.use_nodes=True
    nodes=mat.node_tree.nodes
    bsdf=nodes.get("Principled BSDF")
    tex=nodes.new("ShaderNodeTexImage")
    tex.image=bpy.data.images.load(str(texfile))
    tex.image.pack()
    tex.extension='CLIP'
    mat.node_tree.links.new(tex.outputs["Color"],bsdf.inputs["Base Color"])
    mat.node_tree.links.new(tex.outputs["Alpha"],bsdf.inputs["Alpha"])
    bsdf.inputs["Roughness"].default_value=.74
    if hasattr(mat,"surface_render_method"):
        mat.surface_render_method='DITHERED'
    else:
        mat.blend_method='BLEND'
    # Quad order is TL,TR,BR,BL in source image; normals point toward near camera.
    verts=[xyz(x,y,part["depth"][0]) for x,y in rectangle(*xy)]
    obj=mesh(part["id"]+".mark",verts,[(3,2,1,0)],mat,group,fix_normals=False)
    uv=obj.data.uv_layers.new(name="Source patch")
    texcoords=[(0,1),(1,1),(1,0),(0,0)]
    for loop in obj.data.loops:
        uv.data[loop.index].uv=texcoords[loop.vertex_index]


root=empty("Vehicle",(0,0,0))
root["source_projection"]="off-axis pinhole; viewpoint inferred" if camera_spec else "orthographic near-profile"
root["width_basis"]=design["family"]
root["depth_scale"]=yscale
root["unit"]="reference wheel diameter; no physical scale"
parts={p["id"]:p for p in rec["parts"]}
cab_belt_y=cab_top_y=0
if roles:
    cab_top_y=min(y for x,y in points_px(parts[roles["glass"]],rec,W,H))
    cab_belt_y=sum(y for x,y in points_px(parts[roles["accent"]],rec,W,H))/len(parts[roles["accent"]]["points"])


def part_group(key):
    if key in groups:
        return groups[key]
    p=parts[key]
    parent=part_group(p["parent"]) if p["parent"] else root
    set_anchor(p)
    xy=points_px(p,rec,W,H)
    if p["kind"]=="wheel":
        mid=Vector((xz(*xy[0],active_anchor)[0],0,wheel_radius(p,xy)))
    else:
        x=sum(v[0] for v in xy)/len(xy)
        y=sum(v[1] for v in xy)/len(xy)
        mid=xyz(x,y,sum(p["depth"])/2)
    group=empty(key,mid,parent)
    group["description"]=p["label"]
    group["outline_evidence"]=p["evidence"]
    group["depth_evidence"]="assumed"
    group["constructor"]=p["kind"]
    groups[key]=group
    return group


probes=[]
apertures={r["part"]:r for r in rules if r["kind"]=="louver"}
windows=[]
skip=set(apertures)
for r in rules:
    if r["kind"]!="glazing":
        continue
    try:
        paired_polygons(points_px(parts[r["host"]],rec,W,H),points_px(parts[r["part"]],rec,W,H))
    except ValueError as error:
        probes.append(dict(id=r["part"],kind="unresolved",reason=str(error)))
        continue
    windows.append(r)
    skip.update((r["host"],r["part"]))
    skip.update(p["id"] for p in parts.values() if p["parent"]==r["part"] and p.get("feature")=="bonded_glass_strip")
if roles:
    skip.add(roles["glass"])

for key, part in parts.items():
    group=part_group(key)
    if engineering and key in skip:
        continue
    set_anchor(part)
    xy=points_px(part,rec,W,H)
    d0,d1=part["depth"]
    if part["kind"]=="wheel":
        wheelset(part,xy,group)
        continue
    if part["kind"]=="decal":
        decal(part,xy,group)
        continue
    # Keep the aperture clear when an inferred host is supplied as a full-width shell.
    make_pair=part["mirror"]
    if key in (roles.get("nose"),roles.get("bumper"),roles.get("blade")) and d0<0<d1:
        side=max(abs(d0),abs(d1))
        d0,d1=-side,-side*0.82
        make_pair=True
    sides=[(d0,d1,-1,".body")]
    if make_pair:
        sides.append((-d1,-d0,1,".opposite"))
    for a,b,sign,suffix in sides:
        name=key+suffix
        if part["kind"]=="shell":
            sections=part.get("sections")
            if sections and sign>0:
                sections=[(1-v[0],*v[1:]) for v in reversed(sections)]
            profile(name,xy,a,b,part["material"],group,part["size"],sections,part.get("construction") if engineering else None)
        elif part["kind"]=="tube":
            tube(name,xy,(a+b)/2,part["size"],part["material"],group)
        elif part["kind"]=="grille":
            grille(name,xy,a,b,part,group,sign)


bpy.context.view_layer.update()
for rule in windows:
    fixed_side_window(rule,parts,groups,lambda p:points_px(p,rec,W,H),xyz,set_anchor,mesh,engineering,probes,D)
for key, rule in apertures.items():
    part=parts[key]
    set_anchor(part)
    xy=points_px(part,rec,W,H)
    for sign,suffix in [(-1,".body")]+([(1,".opposite")] if part["mirror"] else []):
        host=vehicle.objects.get(rule["host"]+suffix) or vehicle.objects.get(rule["host"]+".body")
        if host is not None:
            side_vent(rule,part,host,sign,suffix,xy,xyz,mesh,groups[key],engineering,probes,D)
        if host is None or probes[-1]["kind"]=="unresolved":
            if host is None:
                probes.append(dict(id=key+suffix,kind="unresolved",reason="No matching host surface"))
            if engineering:
                a,b=part["depth"]
                if sign>0: a,b=-b,-a
                grille(key+suffix,xy,a,b,part,groups[key],sign)
if skin_template=="faceted_cab":
    from templates.faceted_cab import build_front, build_service_surfaces
    build_front(rec,design,parts,groups,lambda p:points_px(p,rec,W,H),xyz,set_anchor,mesh,empty,D,engineering,probes)
    build_service_surfaces(rec,design,groups,vehicle,mesh,empty,engineering,probes)

set_anchor(None)

def camera(name, pos, target, scale):
    data=bpy.data.cameras.new(name)
    obj=bpy.data.objects.new(name,data)
    studio.objects.link(obj)
    obj.location=pos
    obj.rotation_euler=(Vector(target)-Vector(pos)).to_track_quat('-Z','Y').to_euler()
    data.type='ORTHO'
    data.ortho_scale=scale
    return obj


def area(name, pos, target, energy, size):
    data=bpy.data.lights.new(name,'AREA')
    data.energy=energy
    data.shape='DISK'
    data.size=size
    obj=bpy.data.objects.new(name,data)
    studio.objects.link(obj)
    obj.location=pos
    obj.rotation_euler=(Vector(target)-obj.location).to_track_quat('-Z','Y').to_euler()


points=[pt for p in parts.values() for pt in points_px(p,rec,W,H)]
x_min,x_max=min(x for x,y in points),max(x for x,y in points)
for p in parts.values():
    if p["kind"]=="wheel":
        xy=points_px(p,rec,W,H)
        r=(xy[2][1]-xy[1][1])/2
        x_min=min(x_min,xy[0][0]-r)
        x_max=max(x_max,xy[0][0]+r)
bottom=max(ground,max(y for x,y in points))
top=min(y for x,y in points)
target=xyz((x_min+x_max)/2,(top+bottom)/2,0)
span=max((x_max-x_min)/D,1.1)
height=(bottom-top)/D
ref_center=xyz(W/2,H/2,0)
ref_cam=camera("Reference projection",ref_center+Vector((0,-14,0)),ref_center,max(W,H)/D)
direction=1 if rec.get("design",{}).get("direction","right")=="right" else -1
if camera_spec:
    u,v=camera_spec["principal_px"]
    loc_x,loc_z=xz(u,v)
    ref_cam.location=(loc_x,camera_spec["plane_y"]*manual_width-camera_spec["distance_d"],loc_z)
    ref_cam.data.type="PERSP"
    ref_cam.data.sensor_fit="HORIZONTAL"
    ref_cam.data.lens=ref_cam.data.sensor_width*D*camera_spec["distance_d"]/W
    ref_cam.data.shift_x=(W/2-u)/W
    ref_cam.data.shift_y=(v-H/2)/W
view_vec=Vector((.85*direction,-1,.35)).normalized()
front_cam=camera("Front elevation",target+Vector((14*direction,0,0)),target,max(height*1.35,2.7,1.9*manual_width))
rear_cam=camera("Rear elevation",target-Vector((14*direction,0,0)),target,max(height*1.35,2.7,1.9*manual_width))
top_cam=camera("Plan",target+Vector((0,0,14)),target,max(span*1.15,2.4*yscale))
top_cam.rotation_euler=(0,0,0)
beauty_cam=camera("Assembly perspective",target+view_vec*span*3,target,max(span*1.15,2.2*height,1.8*yscale))
area("Softbox",target+Vector((1,-4,6)),target,440,5)
area("Panel fill",target+Vector((-4,-2,2.5)),target,210,4)
area("Rim",target+Vector((-2,4,5)),target,580,4)
world=bpy.data.worlds.new("Neutral studio")
world.use_nodes=True
world.node_tree.nodes["Background"].inputs[0].default_value=(.47,.49,.48,1)
world.node_tree.nodes["Background"].inputs[1].default_value=.55
scene.world=world
scene.view_settings.view_transform='AgX'
scene.render.engine='CYCLES'
scene.cycles.samples=24
scene.cycles.use_denoising=False
scene.render.film_transparent=True
scene.render.image_settings.file_format='PNG'
scene.render.image_settings.color_mode='RGBA'
scene.render.resolution_percentage=100
scene.camera=beauty_cam
scene.render.resolution_x=1100
scene.render.resolution_y=620
for screen in bpy.data.screens:
    for ar in screen.areas:
        if ar.type=='VIEW_3D':
            ar.spaces.active.region_3d.view_rotation=beauty_cam.rotation_euler.to_quaternion()
            ar.spaces.active.region_3d.view_distance=span*1.48
            ar.spaces.active.region_3d.view_location=target
            ar.spaces.active.overlay.show_overlays=False
            ar.spaces.active.shading.color_type='MATERIAL'

def part_pass(path):
    # Flat emission gives a repeatable silhouette, visible-part ID and material class.
    numbered={k:i+1 for i,k in enumerate(parts)}
    cache={}
    for obj in vehicle.objects:
        if obj.type not in ("MESH","CURVE"):
            continue
        node=obj
        while node and node.name not in numbered:
            node=node.parent
        if node is None:
            continue
        part=parts[node.name]
        if part["kind"]=="decal":
            obj.hide_render=True
            continue
        if not obj.data.materials:
            continue
        old=obj.data.materials[0]
        white=old.name in ("ivory","light")
        key=(numbered[node.name],white)
        if key not in cache:
            m=bpy.data.materials.new("Pass %03d %s"%key)
            m.use_nodes=True
            nt=m.node_tree
            emission=nt.nodes.new("ShaderNodeEmission")
            emission.inputs[0].default_value=(float(white),(key[0]&255)/255,(key[0]>>8)/255,1)
            nt.links.new(emission.outputs[0],nt.nodes.get("Material Output").inputs["Surface"])
            cache[key]=m
        obj.data.materials[0]=cache[key]
    scene.camera=ref_cam
    scene.render.resolution_x=W
    scene.render.resolution_y=H
    scene.view_settings.view_transform='Raw'
    scene.render.image_settings.color_depth='8'
    scene.cycles.samples=1
    scene.render.filter_size=.01
    scene.render.dither_intensity=0
    scene.render.filepath=str(path)
    bpy.ops.render.render(write_still=True)


moves=relief(rules,groups) if engineering else []
if engineering:
    moves+=fit_attachments(rules,parts,groups)
    moves+=route_outside(rules)
    moves+=refine_pockets(rules,parts,groups)
    fit_marks(parts)
    for obj in vehicle.objects:
        if obj.type=="MESH":
            obj.data.validate(clean_customdata=False)
bpy.context.view_layer.update()
if job.get("collect_interfaces"):
    inspector=Inspector(vehicle,parts)
    diagnosis=inspector.report(probes,rules,parts,moves)
    if not job.get("pass_only"):
        inputs = bpy.data.texts.new("assembly-inspection.json")
        inputs.write(json.dumps({"recipe": rec, "probes": probes}, ensure_ascii=False, default=list))
        inputs.use_fake_user = True
    (out/"interface-state.json").write_text(json.dumps(diagnosis,indent=2,ensure_ascii=False),encoding="utf-8")
if job.get("pass_only"):
    part_pass(out/"part-pass.png")
    sys.exit(0)

dg=bpy.context.evaluated_depsgraph_get()
import numpy as np
from camera_fit import scene_vertices,frame
scene_points=scene_vertices(vehicle,dg)
dims=np.ptp(scene_points,axis=0)
frame(beauty_cam,scene_points,1100,620)
frame(front_cam,scene_points,720,720)
frame(rear_cam,scene_points,720,720)
frame(top_cam,scene_points,1100,620)
axles=[(key,worldp[groups[key].name][0]) for key,p in parts.items() if p["kind"]=="wheel"]
physical_base=float(max(x for k,x in axles)-min(x for k,x in axles))
tracks={k:abs(worldp[k+".near"][1]-worldp[k+".far"][1]) for k,x in axles if k+".far" in worldp}
from bpy_extras.object_utils import world_to_camera_view
old_resolution=(scene.render.resolution_x,scene.render.resolution_y)
scene.render.resolution_x=W
scene.render.resolution_y=H
hub_errors={}
for k,_ in axles:
    pixel=points_px(parts[k],rec,W,H)[0]
    pivot=worldp[k+".near.cap"]
    ndc=world_to_camera_view(scene,ref_cam,pivot)
    projected=[float(ndc.x*W),float((1-ndc.y)*H)]
    hub_errors[k]={"observed_px":pixel,"projected_cap_center_px":projected,
                   "reprojection_error_px":math.hypot(projected[0]-pixel[0],projected[1]-pixel[1])}
scene.render.resolution_x,scene.render.resolution_y=old_resolution
report={"geometry_d":{"length":dims[0],"width":dims[1],"height":dims[2],"wheelbase":physical_base,"tracks":tracks},
        "width_over_base":float(dims[1])/physical_base if physical_base else None,"layout":design,
        "manual_width_multiplier":manual_width,"hub_reprojection":hub_errors}
(out/"geometry.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
# Save the canonical editable meshes before export. An exporter may create or triangulate temporary data.
bpy.ops.object.select_all(action='DESELECT')
scene.render.filepath="//assembly-view.png"
bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(out/"assembly.blend"),compress=True)
for obj in vehicle.objects:
    obj.select_set(True)
bpy.context.view_layer.objects.active=root
bpy.ops.export_scene.gltf(filepath=str(out/"assembly.glb"),export_format='GLB',use_selection=True,
                          export_extras=True,export_apply=True,export_yup=True)
bpy.ops.object.select_all(action='DESELECT')
if job["render"]:
    bpy.ops.render.render(write_still=True)
    scene.camera=ref_cam
    scene.render.resolution_x=W
    scene.render.resolution_y=H
    scene.cycles.samples=4
    scene.render.filepath=str(out/"reference-view.png")
    bpy.ops.render.render(write_still=True)

    scene.camera=front_cam
    scene.render.resolution_x=720
    scene.render.resolution_y=720
    scene.cycles.samples=24
    scene.render.filepath=str(out/"front-view.png")
    bpy.ops.render.render(write_still=True)
    scene.camera=rear_cam
    scene.render.filepath=str(out/"rear-view.png")
    bpy.ops.render.render(write_still=True)
    scene.camera=top_cam
    scene.render.resolution_x=1100
    scene.render.resolution_y=620
    scene.render.filepath=str(out/"top-view.png")
    bpy.ops.render.render(write_still=True)
    part_pass(out/"part-pass.png")

if job.get("collect_interfaces") and not job["render"]:
    part_pass(out/"part-pass.png")
