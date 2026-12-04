"""Project an observed marking onto its host; measure visible ink samples independently in UV."""
import bpy
import numpy as np
from mathutils import Vector
from joint_geometry import Surface

FILM_D = .00045
TOL_D = .0015


def ink_uv(obj, limit=96):
    node=next((n for n in obj.data.materials[0].node_tree.nodes if n.type=="TEX_IMAGE"),None)
    if node is None or node.image is None:
        return []
    im=node.image
    w,h=im.size
    data=np.empty(w*h*4,dtype=np.float32)
    im.pixels.foreach_get(data)
    dots=np.flatnonzero(data[3::4]>.12)
    if not len(dots):
        return []
    picked=dots[np.linspace(0,len(dots)-1,min(limit,len(dots)),dtype=int)]
    return [((int(k)%w+.5)/w,(int(k)//w+.5)/h) for k in picked]


def scene_points(obj,uvs):
    # Ray-cast in UV space, independently of surface construction and vertex order.
    from mathutils.bvhtree import BVHTree
    data=obj.data
    layer=data.uv_layers.active
    if not layer or not len(data.polygons):
        return [None]*len(uvs)
    data.calc_loop_triangles()
    uv=[Vector((*loop.uv,0)) for loop in layer.data]
    triangles=[tuple(tri.loops) for tri in data.loop_triangles]
    tree=BVHTree.FromPolygons(uv,triangles,all_triangles=True)
    verts=[obj.matrix_world@data.vertices[loop.vertex_index].co for loop in data.loops]
    result=[]
    for u,v in uvs:
        hit,_,idx,_=tree.ray_cast((u,v,1),(0,0,-1),2)
        if hit is None:
            result.append(None); continue
        i,j,k=triangles[idx]
        a,b,c=uv[i].xy,uv[j].xy,uv[k].xy
        den=(b-a).cross(c-a)
        if abs(den)<1e-12:
            result.append(None); continue
        x=(hit.xy-a).cross(c-a)/den
        y=(b-a).cross(hit.xy-a)/den
        result.append(verts[i]*(1-x-y)+verts[j]*x+verts[k]*y)
    return result


def host_ray(surface,p):
    return surface.hit(Vector((p.x,surface.lo.y-.5,p.z)), Vector((0,1,0)))


def fit_marks(parts):
    bpy.context.view_layer.update()
    deps=bpy.context.evaluated_depsgraph_get()
    for p in parts.values():
        if p["kind"]!="decal": continue
        obj=bpy.data.objects.get(p["id"]+".mark")
        host=bpy.data.objects.get(p["parent"]+".body")
        if not obj or not host: continue
        surface=Surface(host,deps)
        corners=[obj.matrix_world@v.co for v in obj.data.vertices]
        if len(corners)!=4: continue
        n=16
        verts=[]; inds={}; uvs=[]
        for y in range(n+1):
            for x in range(n+1):
                u,v=x/n,y/n
                q=corners[3].lerp(corners[2],u).lerp(corners[0].lerp(corners[1],u),v)
                h=host_ray(surface,q)
                if h is not None and abs(h.y-q.y)<.12:
                    inds[x,y]=len(verts); h.y-=FILM_D
                    verts.append(obj.matrix_world.inverted()@h)
                    uvs.append((u,v))
        faces=[]
        for y in range(n):
            for x in range(n):
                for tri in (((x,y),(x+1,y),(x+1,y+1)),((x,y),(x+1,y+1),(x,y+1))):
                    if all(k in inds for k in tri):
                        faces.append(tuple(inds[k] for k in tri))
        if not faces: continue
        old=obj.data
        data=bpy.data.meshes.new(obj.name+".conformed")
        data.from_pydata(verts,[],faces)
        data.materials.append(old.materials[0])
        uv=data.uv_layers.new(name="Source patch")
        for loop in data.loops: uv.data[loop.index].uv=uvs[loop.vertex_index]
        data.update(); obj.data=data
        if not old.users: bpy.data.meshes.remove(old)


def assess_mark(part,geo):
    obj=bpy.data.objects.get(part["id"]+".mark")
    host=geo.get(part["parent"]+".body")
    uv=ink_uv(obj) if obj is not None else []
    errors=[]
    if obj is not None and host is not None:
        for p in scene_points(obj,uv):
            h=host_ray(host,p) if p is not None else None
            if h is not None: errors.append(float(h.y-p.y))
    valid=sum(-.0001<=d<=TOL_D for d in errors)
    return dict(id=part["id"],kind="decal",basis="reference",reason="Visible source ink follows its named host",
                passed=bool(uv) and valid==len(uv),ink_samples=len(uv),supported_samples=valid,
                missed_samples=len(uv)-len(errors),gap_range_d=[min(errors),max(errors)] if errors else [])
