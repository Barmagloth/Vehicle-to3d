"""Run: python assemble.py <side-view image> [--recipe recipe.json] [--render]."""
import argparse
import io
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from recipe import check, infer, points_px, wheel_frame
from surface_palette import palette_for
from profile_fit import optimise, evaluate, reference_traces, source_mask, zones

ROOT = Path(__file__).resolve().parent


def transfer_marks(image, recipe, folder):
    folder.mkdir()
    palette,_=palette_for(recipe)
    for p in recipe["parts"]:
        if p["kind"] != "decal":
            continue
        (x0,y0),(x1,y1) = points_px(p,recipe,*image.size)
        rect = (math.floor(min(x0,x1)),math.floor(min(y0,y1)),
                math.ceil(max(x0,x1)),math.ceil(max(y0,y1)))
        data = np.asarray(image.crop(rect).convert("RGB"), dtype=float)
        red,green,blue = data.transpose(2,0,1)
        if p["material"] == "red":
            alpha = np.clip((red - (green*.8 + blue*.2) - 16)/93,0,1)
            ink = [145,49,29]
        elif p["material"]=="ink":
            lum = .299*red+.587*green+.114*blue
            base = np.percentile(lum,87)
            alpha = np.clip((base-lum-9)/max(base-63,25),0,1)
            ink = [56,55,45]
        else:
            # Estimate the substrate from the patch perimeter. Separate arbitrary coloured
            # or light ink by its RGB contrast direction, including light marks on dark panels.
            ink=np.array(list(bytes.fromhex(palette[p["material"]][0])),dtype=float)
            edge=np.concatenate((data[0],data[-1],data[:,0],data[:,-1]))
            base=np.median(edge,axis=0)
            direction=ink-base
            alpha=np.clip(((data-base)@direction)/max(float(direction@direction),1),0,1)
        h,w = alpha.shape
        yy,xx = np.ogrid[:h,:w]
        feather = np.minimum(np.minimum(xx,w-1-xx),np.minimum(yy,h-1-yy))
        alpha *= np.clip(feather/max(min(h,w)*.045,1),0,1)
        rgba = np.zeros((h,w,4),dtype=np.uint8)
        rgba[:,:,:3] = ink
        rgba[:,:,3] = np.rint(255*alpha)
        Image.fromarray(rgba).save(folder/(p["id"]+".png"))


def outer_mask(binary, radius):
    mask=Image.fromarray(np.uint8(binary)*255)
    if radius:
        mask=mask.filter(ImageFilter.MaxFilter(radius)).filter(ImageFilter.MinFilter(radius))
    pad=ImageOps.expand(mask,1,fill=0)
    ImageDraw.floodfill(pad,(0,0),128)
    return np.asarray(pad)[1:-1,1:-1] != 128


def compare(image, model_render, recipe, original_alpha=None):
    width,height=image.size
    x0,ground,diam=wheel_frame(recipe,width,height)
    points=[xy for p in recipe["parts"] for xy in points_px(p,recipe,width,height)]
    left=max(0,math.floor(min(x for x,y in points) - diam*.72))
    right=min(width,math.ceil(max(x for x,y in points) + diam*.72))
    top=max(0,math.floor(min(y for x,y in points) - diam*.15))
    bottom=min(height,round(ground-.10*diam))
    if bottom<=top:
        return {"silhouette_iou":None,"reason":"too small a comparison region"}
    cut=(left,top,right,bottom)
    rgb=np.asarray(image.convert("RGB"),dtype=float)
    if original_alpha is not None:
        fg=np.asarray(original_alpha.crop(cut))>127
        method="source alpha, external contour"
    else:
        k=max(1,min(24,height//16,width//16))
        patches=[rgb[:k,:k],rgb[-k:,:k],rgb[:k,-k:],rgb[-k:,-k:]]
        samples=np.concatenate([p.reshape(-1,3) for p in patches])
        bg=np.median(samples,axis=0)
        variation=float(np.median(np.max(np.abs(samples-bg),axis=1)))
        threshold=max(8.0,min(32.0,5+3*variation))
        fg=np.max(np.abs(rgb[top:bottom,left:right]-bg),axis=2)>threshold
        method=f"flat background estimated from corners, RGB threshold {threshold:g}; ignores enclosed holes"
    # External contours only. The cutoff excludes the painted ground shadow and the signature.
    filt=3 if diam<220 else 5
    ref=outer_mask(fg,filt)
    with Image.open(model_render) as rendered:
        model=outer_mask(np.asarray(rendered.convert("RGBA").getchannel("A").crop(cut))>127,filt)
    union=(ref|model).sum()
    return {"silhouette_iou":round(float((ref & model).sum()/union),4) if union else None,
            "comparison_region_xyxy":cut,"mask_method":method,
            "diameter_unit_px":diam,"ground_y_px":ground,
            "note":"Source-view fit only. Hubs and diameter are input anchors. Flat-background scoring may fail on scenery."}


def glb_nodes(path):
    with path.open("rb") as f:
        if f.read(4)!=b"glTF":
            raise ValueError("Invalid GLB header")
        version,total=struct.unpack("<II",f.read(8))
        k,kind=struct.unpack("<I4s",f.read(8))
        if version!=2 or total!=path.stat().st_size or kind!=b"JSON":
            raise ValueError("Invalid GLB structure")
        return json.loads(f.read(k))["nodes"]


def run():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image",type=Path)
    parser.add_argument("--recipe",type=Path,help="Rebuild an existing recipe, without a model server")
    parser.add_argument("--model",default="qwen3-vl:4b",help="Ollama vision model for a new image")
    parser.add_argument("--endpoint",default="http://127.0.0.1:11434")
    parser.add_argument("--blender",default="blender",help="Path to the Blender executable")
    parser.add_argument("--out",type=Path,default=Path("build"))
    parser.add_argument("--width-scale",type=float,default=1,help="Multiplier of all assumed Y dimensions")
    parser.add_argument("--mask",type=Path,help="Optional foreground matte registered to the upright input image")
    parser.add_argument("--render",action="store_true",help="Render source, front, three-quarter, top and rear views")
    parser.add_argument("--iterations",type=int,default=5,help="Maximum accepted-profile search rounds (0 for exact recipe replay)")
    parser.add_argument("--interfaces",choices=("repair","audit","off"),default="repair",
                        help="After silhouette fitting, check the legacy geometry or rebuild and verify functional joints")
    args=parser.parse_args()
    if not 0<=args.iterations<=25:
        parser.error("--iterations must be between 0 and 25")
    if not 0.2 <= args.width_scale <= 4:
        parser.error("--width-scale must be between 0.2 and 4")
    exe=shutil.which(args.blender)
    if exe is None:
        parser.error("Blender is missing. Set --blender to its executable path.")
    original_alpha=None
    with Image.open(args.image) as src:
        oriented=ImageOps.exif_transpose(src).convert("RGBA")
        alpha=oriented.getchannel("A")
        if alpha.getextrema()[0]<128:
            original_alpha=alpha.copy()
        image=Image.new("RGB",oriented.size,(236,236,229))
        image.paste(oriented,mask=alpha)
    if args.mask:
        with Image.open(args.mask) as mask_input:
            if mask_input.size!=image.size:
                parser.error("Foreground matte and oriented reference must have identical dimensions")
            original_alpha=mask_input.convert("L").copy()
    if args.recipe:
        rec=json.loads(args.recipe.read_text(encoding="utf-8"))
    else:
        compressed=io.BytesIO()
        image.save(compressed,format="JPEG",quality=94)
        rec=infer(compressed.getvalue(),*image.size,args.endpoint,args.model)
    check(rec,*image.size)
    args.out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out) as tmpdir:
        tmp=Path(tmpdir).resolve()
        transfer_marks(image,rec,tmp/"textures")
        command=[exe,"-b","-t","8","--factory-startup","--python-exit-code","1","-P",
                 str(ROOT/"blender_build.py"),"--",str(tmp/"job.json")]
        def build(recipe, *, draft=False, mode="off", audit=False):
            check(recipe,*image.size)
            (tmp/"recipe.json").write_text(json.dumps(recipe,ensure_ascii=False,indent=2),encoding="utf-8")
            job={"output":str(tmp),"image_size":image.size,"width_scale":args.width_scale,
                 "render":args.render,"pass_only":draft,"interface_mode":mode,"collect_interfaces":audit}
            (tmp/"job.json").write_text(json.dumps(job),encoding="utf-8")
            result=subprocess.run(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,
                                  encoding="utf-8",errors="replace")
            if result.returncode:
                raise RuntimeError("Blender failed:\n"+result.stdout[-4500:])
            return tmp/"part-pass.png"
        if args.iterations:
            rec,fit=optimise(image,original_alpha,rec,args.iterations,lambda p:build(p,draft=True))
            (tmp/"fit-report.json").write_text(json.dumps(fit,ensure_ascii=False,indent=2),encoding="utf-8")
        audit=args.interfaces!="off"
        if audit:
            mask=source_mask(image,original_alpha)
            boxes=zones(rec,*image.size)
            traces=reference_traces(image,rec)
            _,_,diam=wheel_frame(rec,*image.size)
            def snapshot():
                state=json.loads((tmp/"interface-state.json").read_text(encoding="utf-8"))
                score,_=evaluate(mask,boxes,traces,rec,tmp/"part-pass.png",diam)
                return {**state,"projection":{"regions":score["regions"],"edges":score["edges"]}}
        if args.interfaces=="repair":
            build(rec,draft=True,mode="audit",audit=True)
            before=snapshot()
        build(rec,mode=args.interfaces,audit=audit)
        if audit:
            after=snapshot()
            saved=tmp/"reinspection.json"
            verify=[exe,"-b",str(tmp/"assembly.blend"),"-t","8","--python-exit-code","1","-P",
                    str(ROOT/"inspect_scene.py"),"--",str(saved)]
            result=subprocess.run(verify,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,
                                  encoding="utf-8",errors="replace")
            if result.returncode:
                raise RuntimeError("Saved scene inspection failed:\n"+result.stdout[-3000:])
            persisted=json.loads(saved.read_text(encoding="utf-8"))
            source=after["review"]
            target=persisted["review"]
            old_checks={c["id"]:c["passed"] for c in after["checks"]}
            new_checks={c["id"]:c["passed"] for c in persisted["checks"]}
            mismatch=[name for name in set(new_checks)|set(old_checks) if old_checks.get(name)!=new_checks.get(name)]
            different_parts=sorted(p for p in set(source["parts"])|set(target["parts"]) if source["parts"].get(p)!=target["parts"].get(p))
            depth=lambda r:{tuple(z["meshes"]):z["sample_d"] for z in r["penetrations"]}
            da,db=depth(source),depth(target)
            drift={"changed_checks":sorted(mismatch),"changed_parts":different_parts,"coverage_matches":source["coverage"]==target["coverage"],
                   "same_collision_pairs":da.keys()==db.keys(),"max_depth_change_d":max((abs(da[k]-db[k]) for k in da.keys()&db.keys()),default=0)}
            drift["passed"]=not mismatch and not different_parts and drift["coverage_matches"] and drift["same_collision_pairs"] and drift["max_depth_change_d"]<.000005
            after.update(checks=persisted["checks"],review=target)
            report={"mode":args.interfaces,"saved_scene_verification":drift,"after":after,
                    "failed":[c["id"] for c in after["checks"] if not c["passed"]]}
            if args.interfaces=="repair":
                changes={k:round(v["iou"]-before["projection"]["regions"][k]["iou"],6)
                         for k,v in after["projection"]["regions"].items()}
                report.update(before=before,source_iou_delta=changes,
                              projection_review=[k for k,delta in changes.items() if delta<-.005])
            report["status"]="review" if (not drift["passed"] or report["failed"] or report.get("projection_review") or
                after["review"]["coverage"]["empty_meshes"] or after["review"]["coverage"]["unowned"] or
                any(p["status"] != "pass" for p in after["review"]["parts"].values())) else "pass"
            (tmp/"interface-report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
        nodes=glb_nodes(tmp/"assembly.glb")
        missing={p["id"] for p in rec["parts"]}-{n.get("name") for n in nodes}
        if missing:
            raise ValueError("Missing assembly nodes: "+", ".join(sorted(missing)))
        names=["recipe.json","assembly.glb","assembly.blend","geometry.json"]
        if audit:
            names+=["interface-report.json","reinspection.json"]
        if args.iterations:
            names.append("fit-report.json")
        if args.render:
            score=compare(image,tmp/"reference-view.png",rec,original_alpha)
            score["width_scale"]=args.width_scale
            score["hub_reprojection"]=json.loads((tmp/"geometry.json").read_text(encoding="utf-8"))["hub_reprojection"]
            (tmp/"comparison.json").write_text(json.dumps(score,indent=2),encoding="utf-8")
            names+=["comparison.json","assembly-view.png","reference-view.png","part-pass.png","front-view.png","top-view.png","rear-view.png"]
        for name in names:
            if not (tmp/name).stat().st_size:
                raise ValueError("Empty file: "+name)
        for name in names:
            (tmp/name).replace(args.out/name)
        # Drop stale optional diagnostics when reusing an output folder with different flags.
        generated={"interface-report.json","reinspection.json","fit-report.json","comparison.json","reference-view.png","assembly-view.png",
                   "part-pass.png","front-view.png","top-view.png","rear-view.png"}
        for name in generated.difference(names):
            (args.out/name).unlink(missing_ok=True)
    print(f"{len(rec['parts'])} recipe parts, {len(nodes)} GLB nodes. Output: {args.out.resolve()}")


if __name__=="__main__":
    try:
        run()
    except (OSError,ValueError,RuntimeError,subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
