"""Compare two real GLB exports after renaming the cart parts and repainting the wheels."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from recipe import check
from profile_fit import data_pass


def geometry(path):
    data=path.read_bytes()
    size=struct.unpack_from("<I",data,12)[0]
    gltf=json.loads(data[20:20+size])
    blob=memoryview(data)[28+size:]
    def accessor(idx):
        a=gltf["accessors"][idx]
        view=gltf["bufferViews"][a["bufferView"]]
        dtype={5121:"<u1",5123:"<u2",5125:"<u4",5126:"<f4"}[a["componentType"]]
        dims={"SCALAR":1,"VEC3":3}[a["type"]]
        point=dims*np.dtype(dtype).itemsize
        return np.ndarray((a["count"],dims),dtype=dtype,buffer=blob,
                          offset=view.get("byteOffset",0)+a.get("byteOffset",0),
                          strides=(view.get("byteStride",point),np.dtype(dtype).itemsize))
    result={}
    for node in gltf["nodes"]:
        tr=tuple(tuple(node.get(k,[])) for k in ("matrix","translation","rotation","scale"))
        hashes=[]
        if "mesh" in node:
            for prim in gltf["meshes"][node["mesh"]]["primitives"]:
                # Ignore materials and buffer packing. Compare actual indexed triangles of each primitive.
                pos=accessor(prim["attributes"]["POSITION"])
                grid=np.rint(pos*1e6).astype("<i8") # precision in local D
                faces=grid[accessor(prim["indices"]).ravel()].reshape(-1,3,3)
                vertices=np.ascontiguousarray(faces).view("V24").reshape(-1,3)
                ordered=np.sort(vertices,axis=1).copy().view("V72").ravel()
                hashes.append(hashlib.sha256(np.sort(ordered).tobytes()).hexdigest())
        result[node["name"]]=(tr,sorted(hashes),[gltf["nodes"][i]["name"] for i in node.get("children",[])])
    return result


def same_geometry(first,second,rename):
    def standard(name):
        head,dot,tail=name.partition(".")
        return rename.get(head,head)+dot+tail
    def mapped(nodes,mapping):
        return {mapping(name):(tr,hs,sorted(mapping(c) for c in children)) for name,(tr,hs,children) in nodes.items()}
    a=mapped(geometry(first),standard)
    b=mapped(geometry(second),lambda s:s)
    changed=[name for name in a.keys()|b.keys() if a.get(name)!=b.get(name)]
    if changed: raise AssertionError("Different geometry, hierarchy or transform: "+str(changed[:12]))
    return len(a),sum(bool(v[1]) for v in a.values())


def build(image,recipe,out):
    subprocess.run([sys.executable,str(ROOT/"assemble.py"),str(image),"--recipe",str(recipe),
                    "--iterations","0","--out",str(out)],check=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline",type=Path,help="Use the fitted cart build for the first export")
    parser.add_argument("--repaint",type=Path,help="Compare all mesh triangles after repainting the wheels of an existing build")
    parser.add_argument("--image",type=Path,help="Reference corresponding to --repaint")
    args=parser.parse_args()
    if args.repaint:
        if not args.image: parser.error("--repaint needs its original --image")
        recipe=json.loads((args.repaint/"recipe.json").read_text())
        for part in recipe["parts"]:
            if part["kind"]=="wheel": part["material"]="bluegray" if part["material"]=="red" else "red"
        with tempfile.TemporaryDirectory() as folder:
            tmp=Path(folder)
            source=tmp/"paint.json"
            source.write_text(json.dumps(recipe))
            build(args.image,source,tmp/"changed")
            count,meshes=same_geometry(args.repaint/"assembly.glb",tmp/"changed/assembly.glb",{})
        print(f"Repainted wheels: verified {count} nodes, {meshes} meshes, transforms and hierarchy.")
        return
    fixture=ROOT/"examples/platform-cart"
    with tempfile.TemporaryDirectory() as folder:
        tmp=Path(folder)
        base=args.baseline or tmp/"base"
        if args.baseline is None: build(fixture/"reference.png",fixture/"recipe.json",base)
        recipe=json.loads((base/"recipe.json").read_text())
        alt=copy.deepcopy(recipe)
        rename={p["id"]:f"member_{i:02}" for i,p in enumerate(recipe["parts"])}
        for part in alt["parts"]:
            part["id"]=rename[part["id"]]
            if part["parent"]: part["parent"]=rename[part["parent"]]
            if part["kind"]=="wheel": part["material"]="red"
        alt["reference_wheel"]=rename[alt["reference_wheel"]]
        alt["design"]["family"]="arbitrary_unseen_family"
        for rule in alt["interfaces"]:
            for field in ("part","host","carrier"):
                if field in rule: rule[field]=rename[rule[field]]
        (tmp/"changed.json").write_text(json.dumps(alt))
        build(fixture/"reference.png",tmp/"changed.json",tmp/"changed")
        count,meshes=same_geometry(base/"assembly.glb",tmp/"changed/assembly.glb",rename)
        nodes=geometry(tmp/"changed/assembly.glb")
        assert not any(".brake_drum" in n or "Windscreen" in n or "bumper beam" in n for n in nodes)
        report=json.loads((tmp/"changed/reinspection.json").read_text())
        hubs=[c for c in report["checks"] if c["kind"]=="wheel_mount"]
        assert len(hubs)==2 and all(c["passed"] and c["through_studs"]==5 for c in hubs)
        simple=[c for c in report["checks"] if c["kind"]=="wheel_envelope"]
        assert len(simple)==1 and simple[0]["passed"] and "wheel attachment" in simple[0]["unresolved"]
        # The visible-part pass round trips old 8-bit and new multi-byte IDs.
        from PIL import Image
        ids=np.array([1,128,255,256,513,65535],dtype=np.uint16)
        rgba=np.zeros((1,len(ids),4),dtype=np.uint8)
        rgba[0,:,1]=ids&255; rgba[0,:,2]=ids>>8; rgba[0,:,3]=255
        Image.fromarray(rgba).save(tmp/"ids.png")
        assert np.array_equal(data_pass(tmp/"ids.png")[1][0],ids)
        expanded=copy.deepcopy(recipe)
        base_part=expanded["parts"][0]
        for i in range(260): expanded["parts"].append(dict(base_part,id=f"tab_{i}",parent=base_part["id"]))
        check(expanded,*recipe["image_size"])
        print(f"Verified {count} nodes, {meshes} meshes; colors, all part names and family changed.")
        print("Five fasteners per specified hub; unidentified mechanism stayed unresolved.")

if __name__=="__main__": main()
