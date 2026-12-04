"""Render the assembled example and an exploded inspection view from its actual Blender meshes."""
import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import bpy
import bmesh
from mathutils import Vector
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parent))
from camera_fit import scene_vertices,frame

parser=argparse.ArgumentParser()
parser.add_argument("out",type=Path)
parser.add_argument("--samples",type=int,default=32)
parser.add_argument("--only",nargs="+")
args=parser.parse_args(sys.argv[sys.argv.index("--")+1:])

scene=bpy.context.scene
scene.render.film_transparent=True
scene.render.image_settings.file_format="PNG"
scene.render.image_settings.color_mode="RGBA"
scene.render.resolution_percentage=100
scene.cycles.samples=args.samples
scene.cycles.use_denoising=False
args.out.mkdir(parents=True,exist_ok=True)
all_points=scene_vertices(bpy.data.collections["Assembly"],bpy.context.evaluated_depsgraph_get())
hero=bpy.data.objects["Assembly perspective"]
front=bpy.data.objects["Front elevation"]
rear=bpy.data.objects["Rear elevation"]
centre=(front.location+rear.location)*.5
direction=1 if front.location.x>rear.location.x else -1
scale=hero.data.ortho_scale*.97
camera=hero.copy()
camera.data=hero.data.copy()
scene.collection.objects.link(camera)


def aim(point,offset,span):
    camera.location=point+Vector(offset).normalized()*9
    camera.rotation_euler=(point-camera.location).to_track_quat("-Z","Y").to_euler()
    camera.data.ortho_scale=span
    return camera


def expose(label,cam,width,height):
    if args.only and label not in args.only:
        return
    if label in ("three-quarter","rear-three-quarter","opposite-three-quarter","front"):
        frame(cam,all_points,width,height)
    with TemporaryDirectory() as folder:
        source=Path(folder)/"render.png"
        scene.camera=cam
        scene.render.resolution_x,scene.render.resolution_y=width,height
        scene.render.filepath=str(source)
        bpy.ops.render.render(write_still=True)
        with Image.open(source) as rgba:
            result=Image.new("RGB",rgba.size,(217,221,219))
            result.paste(rgba,mask=rgba.getchannel("A"))
            result.save(args.out/(label+".jpg"),quality=93,subsampling=0,optimize=True)


hero.data.ortho_scale=scale
expose("three-quarter",hero,1450,860)
expose("rear-three-quarter",aim(centre,(-.88*direction,-1,.42),scale),1450,860)
expose("opposite-three-quarter",aim(centre,(direction,.96,.30),scale),1450,860)
expose("front",front,960,960)
expose("profile",bpy.data.objects["Reference projection"],*scene.get("reference_size",(1536,768)))

wheels=[o for o in bpy.data.collections["Assembly"].objects if o.get("constructor")=="wheel"]
front_axle=max(wheels,key=lambda o:o.matrix_world.translation.x*direction)
wheel=bpy.data.objects[front_axle.name+".near"].matrix_world.translation
diameter=bpy.data.objects[front_axle.name+".near.tyre"].dimensions.x
expose("front-wheel-detail",aim(wheel+Vector((.20*direction,0,.10))*diameter,
       (.36*direction,-1,.19),2.35*diameter),1250,780)

with_hub=[o for o in wheels if bpy.data.objects.get(o.name+".near.hub") and
          bpy.data.objects.get(o.name+".near.inner_race")]
if with_hub and (not args.only or "wheel-end-exploded" in args.only):
    axle=min(with_hub,key=lambda o:o.matrix_world.translation.x*direction)
    unit=bpy.data.objects[axle.name+".near.tyre"].dimensions.x
    prefix=axle.name+".near."
    mid=bpy.data.objects[prefix[:-1]].matrix_world.translation
    # Distances are display offsets only. The scene on disk always stays assembled.
    spread={"cap":-1.58,"lug":-1.41,"vented_rim":-1.16,"hub":-.80,"stud":-.80,
            "brake_drum":-.39,"outer_race":-.20,"rolling_elements":-.10,"inner_race":0,
            "backing_plate":.12}
    visible=[]
    for obj in bpy.data.collections["Assembly"].objects:
        if obj.type not in ("MESH","CURVE"): continue
        label=obj.name.removeprefix(prefix).split(".")[0]
        if obj.name.startswith(prefix) and label in spread:
            obj.location.y+=spread[label]*unit
        elif obj.name==axle.name+".axle":
            # Section the far continuation only, so a metre of the other side cannot hide the wheel end.
            data=obj.data=obj.data.copy()
            bm=bmesh.new()
            bm.from_mesh(data)
            inv=obj.matrix_world.inverted()
            pt=inv@Vector((mid.x,mid.y+.39*unit,mid.z))
            ans=bmesh.ops.bisect_plane(bm,geom=bm.verts[:]+bm.edges[:]+bm.faces[:],plane_co=pt,
                                       plane_no=Vector((0,1,0)),clear_outer=True,dist=.000001)
            edges=[edge for edge in ans["geom_cut"] if isinstance(edge,bmesh.types.BMEdge) and edge.is_boundary]
            bmesh.ops.holes_fill(bm,edges=edges)
            bm.to_mesh(data); bm.free()
            obj.location.y+=.17*unit
        else:
            obj.hide_render=True
            continue
        visible.append(obj)
    bpy.context.view_layer.update()
    points=[o.matrix_world@Vector(c) for o in visible for c in o.bound_box]
    look=Vector((1,-.56,.33)).normalized()
    rotation=(-look).to_track_quat("-Z","Y")
    view=[rotation.inverted()@p for p in points]
    lo=Vector([min(v[i] for v in view) for i in range(3)])
    hi=Vector([max(v[i] for v in view) for i in range(3)])
    span=max(hi.x-lo.x,(hi.y-lo.y)*2.32)*1.035
    expose("wheel-end-exploded",aim(rotation@((lo+hi)*.5),look,span),1560,672)
