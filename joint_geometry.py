"""Mesh-space primitives for mating surfaces, perforations and independent measurements."""
import math
from collections import Counter
import bpy
import bmesh
from mathutils import Vector
from mathutils.bvhtree import BVHTree


RAYS = [Vector(d).normalized() for d in ((.7821,.3927,.4833), (-.311,.8113,.4731), (.2913,-.5147,.8026))]


def band_faces(count, layers, closed=False):
    return [(j*count+i, j*count+(i+1)%count, ((j+1)%layers)*count+(i+1)%count,
             ((j+1)%layers)*count+i)
            for j in range(layers if closed else layers-1) for i in range(count)]


def solid_loops(front, rear):
    n = len(front)
    return front+rear, [tuple(reversed(range(n))), tuple(range(n, 2*n)), *band_faces(n, 2)]


def ring_mesh(mesh, name, loops, material, parent):
    return mesh(name, [p for loop in loops for p in loop], band_faces(len(loops[0]), len(loops), True),
                material, parent)


def subtract(obj, solids, *, orient_tools=True, inflate=0.0):
    """Bake an exact union-of-tools difference into the host. No construction solids reach export."""
    verts, faces = [], []
    for vs, fs in solids:
        start = len(verts)
        verts.extend(vs)
        faces.extend(tuple(start+i for i in f) for f in fs)
    data = bpy.data.meshes.new("Interface tool")
    data.from_pydata(verts, [], faces)
    bm = bmesh.new()
    bm.from_mesh(data)
    # Evaluated curve caps have separate coincident edges. Connect them before a solid difference.
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=.0000006)
    if orient_tools:
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    if inflate:
        bm.normal_update()
        for vertex in bm.verts:
            vertex.co += vertex.normal * inflate
    bm.to_mesh(data)
    bm.free()
    tool = bpy.data.objects.new("Interface tool", data)
    bpy.context.scene.collection.objects.link(tool)
    try:
        mod = obj.modifiers.new("Machined opening", "BOOLEAN")
        mod.operation, mod.solver, mod.object = 'DIFFERENCE', 'EXACT', tool
        mod.use_hole_tolerant = True
        bpy.context.view_layer.update()
        deps=bpy.context.evaluated_depsgraph_get()
        result=bpy.data.meshes.new_from_object(obj.evaluated_get(deps),depsgraph=deps)
        original=obj.data
        obj.modifiers.clear()
        obj.data=result
        if original.users==0:
            bpy.data.meshes.remove(original)
    finally:
        bpy.data.objects.remove(tool, do_unlink=True)
        if data.users == 0:
            bpy.data.meshes.remove(data)


class Surface:
    """World-space evaluated triangles. The original has no dependency on render materials."""
    def __init__(self, obj, deps):
        ev = obj.evaluated_get(deps)
        m = ev.to_mesh()
        try:
            self.vertices = [ev.matrix_world @ v.co for v in m.vertices]
            m.calc_loop_triangles()
            self.tris = [tuple(t.vertices) for t in m.loop_triangles]
            if not self.tris:
                raise ValueError("Empty interface mesh: " + obj.name)
            # Closure is a topological property of the mesh, independent of the world
            # transform and of the diagonal Blender chooses when triangulating an n-gon.
            coords=[tuple(round(c,7) for c in v.co) for v in m.vertices]
            ids={point:i for i,point in enumerate(dict.fromkeys(coords))}
            welded=[ids[point] for point in coords]
            edges=Counter()
            for polygon in m.polygons:
                ring=[welded[i] for i in polygon.vertices]
                for u,v in zip(ring,ring[1:]+ring[:1]):
                    if u!=v:
                        edges[min(u,v),max(u,v)]+=1
            self.closed=bool(edges) and all(n%2==0 for n in edges.values())
            self.samples=self.vertices[::max(1,len(self.vertices)//56)]+[
                sum((self.vertices[i] for i in f),Vector((0,0,0)))/3
                for f in self.tris[::max(1,len(self.tris)//32)]]
            self.tree = BVHTree.FromPolygons(self.vertices, self.tris, all_triangles=True)
            self.lo = Vector([min(p[k] for p in self.vertices) for k in range(3)])
            self.hi = Vector([max(p[k] for p in self.vertices) for k in range(3)])
        finally:
            ev.to_mesh_clear()

    def hit(self, pos, direction, limit=100):
        return self.tree.ray_cast(Vector(pos), Vector(direction), limit)[0]

    def bounds_dist(self, other):
        return math.sqrt(sum(max(0, self.lo[i]-other.hi[i], other.lo[i]-self.hi[i])**2 for i in range(3)))

    def distance(self, p):
        return self.tree.find_nearest(p)[3]

    def inside(self, p):
        # An odd number of triangle crossings denotes an interior sample, including containment
        # without surface intersections. Use an oblique ray to avoid symmetry planes.
        if not self.closed or any(p[i] < self.lo[i] or p[i] > self.hi[i] for i in range(3)):
            return False
        def parity(direction):
            start = p + direction * 1e-6
            for count in range(48):
                hit = self.hit(start, direction)
                if hit is None:
                    return bool(count % 2)
                start = hit + direction * .000009
            return False
        first = parity(RAYS[0])
        second = parity(RAYS[1])
        return first if first == second else parity(RAYS[2])


def paired_polygons(outer, inner):
    """Keep traced corners on both concentric, star-shaped loops, even with unequal counts."""
    c = Vector((sum(x for x,y in inner)/len(inner), sum(y for x,y in inner)/len(inner)))
    loops = [[Vector(p)-c for p in poly] for poly in (outer,inner)]
    angles = sorted({round(math.atan2(v.y,v.x),7) for loop in loops for v in loop})
    result = [[],[]]
    for angle in angles:
        d = Vector((math.cos(angle),math.sin(angle)))
        radii = []
        for loop in loops:
            hits = []
            for a,b in zip(loop,loop[1:]+loop[:1]):
                edge = b-a
                det = d.cross(edge)
                if abs(det) < 1e-8:
                    continue
                r, t = a.cross(edge)/det, a.cross(d)/det
                if r>0 and -1e-5<=t<=1.00001:
                    hits.append(r)
            if not hits or max(hits)-min(hits)>.02:
                raise ValueError("Window outlines do not form nested star-shaped rings")
            radii.append(max(hits))
        if radii[0] <= radii[1]+.005:
            raise ValueError("Glass boundary extends beyond the gasket")
        for dst,r in zip(result,radii):
            dst.append(c+d*r)
    return result
