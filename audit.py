"""Compare registered Blender outputs against one locked set of reference pixels and edge guides."""
import argparse
import json
from pathlib import Path
from PIL import Image, ImageOps

from assemble import compare
from recipe import wheel_frame
from profile_fit import source_mask, zones, reference_traces, evaluate


def assess(image, alpha, guides, builds):
    w,h=image.size
    _,_,diam=wheel_frame(guides,w,h)
    observed=source_mask(image,alpha)
    boxes=zones(guides,w,h)
    targets=reference_traces(image,guides)
    report={"image_size":[w,h],"regions_xyxy":boxes,"versions":{}}
    external_guides=json.loads((next(iter(builds.values()))/"recipe.json").read_text(encoding="utf-8"))
    for label,folder in builds.items():
        recipe=json.loads((folder/"recipe.json").read_text(encoding="utf-8"))
        keys={p["id"] for p in recipe["parts"]}
        available=[t for t in targets if t["part"] in keys]
        metrics,_=evaluate(observed,boxes,available,recipe,folder/"part-pass.png",diam)
        # Lock the ROI of the legacy external-silhouette metric to the baseline crop for both versions.
        outer=compare(image,folder/"reference-view.png",external_guides,alpha)
        report["versions"][label]={"external_iou":outer["silhouette_iou"],"external_roi":outer["comparison_region_xyxy"],
                                   "regions":metrics["regions"],"edges":metrics["edges"]}
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image",type=Path)
    parser.add_argument("guides",type=Path)
    parser.add_argument("old",type=Path)
    parser.add_argument("new",type=Path)
    parser.add_argument("--mask",type=Path)
    args=parser.parse_args()
    with Image.open(args.image) as im:
        rgb=ImageOps.exif_transpose(im).convert("RGBA")
        alpha=rgb.getchannel("A") if rgb.getchannel("A").getextrema()[0]<128 else None
        source=Image.new("RGB",rgb.size,(236,236,229))
        source.paste(rgb,mask=rgb.getchannel("A"))
    if args.mask:
        with Image.open(args.mask) as m:
            if m.size!=source.size:
                parser.error("Matte size mismatch")
            alpha=m.convert("L").copy()
    guides=json.loads(args.guides.read_text(encoding="utf-8"))
    print(json.dumps(assess(source,alpha,guides,{"before":args.old,"after":args.new}),
                     indent=2,ensure_ascii=False))
