"""Fit an orthographic review camera to all evaluated vehicle vertices."""
import numpy as np
from mathutils import Vector


def scene_vertices(collection,deps):
    chunks=[]
    for obj in collection.objects:
        if obj.type not in ("CURVE","MESH"): continue
        ev=obj.evaluated_get(deps)
        mesh=ev.to_mesh()
        try:
            if mesh is None or not mesh.vertices: continue
            arr=np.empty(len(mesh.vertices)*3,dtype=np.float32)
            mesh.vertices.foreach_get("co",arr)
            mat=np.asarray(ev.matrix_world)
            chunks.append(arr.reshape(-1,3)@mat[:3,:3].T+mat[:3,3])
        finally:
            ev.to_mesh_clear()
    if not chunks: raise ValueError("No evaluated geometry for the review camera")
    return np.vstack(chunks)


def frame(camera,points,width,height,padding=1.09):
    axes=np.asarray(camera.rotation_euler.to_matrix())[:,:2]
    projected=points@axes
    lower,upper=projected.min(axis=0),projected.max(axis=0)
    delta=(upper+lower)*.5-np.asarray(camera.location)@axes
    camera.location+=Vector(axes@delta)
    sx,sy=upper-lower
    aspect=width/height
    camera.data.ortho_scale=padding*(max(sx,sy*aspect) if aspect>=1 else max(sy,sx/aspect))
