"""Optional independent closed-solid difference for a rejected Blender mating pocket."""
import shutil
import struct
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import bpy
from mathutils import Vector

FACET = struct.Struct("<12fH")


def write_surface(path,surface,origin):
    # Keep STL coordinates near the origin. Use a larger numeric scale for thin panel edges.
    with path.open("wb") as target:
        target.write(bytes(80)+struct.pack("<I",len(surface.tris)))
        for face in surface.tris:
            a,b,c=[(surface.vertices[i]-origin)*1024 for i in face]
            normal=(b-a).cross(c-a).normalized()
            target.write(FACET.pack(*normal,*a,*b,*c,0))


def difference(host,host_surface,tool_surface):
    exe=shutil.which("openscad")
    if exe is None: return False
    origin=(host_surface.lo+host_surface.hi)*.5
    with TemporaryDirectory() as folder:
        base=Path(folder)
        write_surface(base/"host.stl",host_surface,origin)
        write_surface(base/"mate.stl",tool_surface,origin)
        (base/"fit.scad").write_text('difference(){import("host.stl",convexity=20);import("mate.stl",convexity=20);}')
        try:
            proc=subprocess.run([exe,"--export-format","binstl","-o","result.stl","fit.scad"],cwd=base,
                                capture_output=True,timeout=28)
        except (OSError,subprocess.TimeoutExpired):
            return False
        path=base/"result.stl"
        if proc.returncode or not path.is_file() or b"ERROR:" in proc.stderr or path.stat().st_size<134:
            return False
        data=path.read_bytes()
    count=struct.unpack_from("<I",data,80)[0]
    if len(data)!=84+FACET.size*count: return False
    lookup={}; vertices=[]; faces=[]
    local=host.matrix_world.inverted()
    for record in FACET.iter_unpack(memoryview(data)[84:]):
        face=[]
        for start in (3,6,9):
            xyz=record[start:start+3]
            if xyz not in lookup:
                lookup[xyz]=len(vertices)
                vertices.append(local @ (Vector(xyz)/1024+origin))
            face.append(lookup[xyz])
        if len(set(face))==3: faces.append(face)
    if not faces: return False
    mesh=bpy.data.meshes.new(host.name+".fitted")
    mesh.from_pydata(vertices,[],faces)
    for mat in host.data.materials:
        if mat is not None: mesh.materials.append(mat)
    mesh.update()
    previous=host.data
    host.modifiers.clear()
    host.data=mesh
    if not previous.users: bpy.data.meshes.remove(previous)
    return True
