"""Iterate on visible profiles using true rendered part IDs, fixed image targets and regional losses."""
import copy
import json
import math
from pathlib import Path
from statistics import median

import numpy as np
from scipy import ndimage as nd
from PIL import Image
from vehicle_design import coord_pair
from recipe import points_px, wheel_frame


def source_mask(image, alpha):
    if alpha is not None:
        return np.asarray(alpha)>127
    rgb=np.asarray(image,dtype=np.float32)
    n=max(1,min(24,image.width//16,image.height//16))
    patches=np.concatenate([v.reshape(-1,3) for v in (rgb[:n,:n],rgb[:n,-n:],rgb[-n:,:n],rgb[-n:,-n:])])
    bg=np.median(patches,axis=0)
    noise=np.median(np.max(np.abs(patches-bg),axis=1))
    fg=np.max(np.abs(rgb-bg),axis=2)>max(8,min(32,5+3*noise))
    fg=nd.binary_closing(fg,iterations=2)
    # A pale panel can have the same RGB value as the backdrop. Examine the surrounding
    # rim: real openings usually have a contrasting frame; paint highlights do not.
    holes=nd.binary_fill_holes(fg)&~fg
    labels,n=nd.label(holes)
    objects=nd.find_objects(labels)
    delta=np.max(np.abs(rgb-bg),axis=2)
    for i,sl in enumerate(objects,1):
        if sl is None:
            continue
        y,x=sl
        area=np.s_[max(0,y.start-5):min(fg.shape[0],y.stop+5),
                   max(0,x.start-5):min(fg.shape[1],x.stop+5)]
        island=(labels[area]==i)
        rim=nd.binary_dilation(island,iterations=4)&fg[area]
        if island.sum()<20 or (rim.any() and np.percentile(delta[area][rim],65)<45):
            fg[area]|=island
    return fg


def zones(rec,w,h):
    _,floor,d=wheel_frame(rec,w,h)
    design=rec.get("design",{})
    rois=design.get("fit_regions",[])
    if rois:
        boxes={v["id"]:(*coord_pair(v["box"][:2],rec,w,h),*coord_pair(v["box"][2:],rec,w,h)) for v in rois}
    else:
        hubs=[points_px(p,rec,w,h)[0] for p in rec["parts"] if p["kind"]=="wheel"]
        xf=(max if design.get("direction","right")=="right" else min)(x for x,y in hubs)
        boxes={"leading_wheel":(xf-.55*d,floor-.89*d,xf+.95*d,floor-.08*d)}
    boxes={"whole":(0,0,w,floor-.10*d),**boxes}
    return {k:(max(0,round(l)),max(0,round(t)),min(w,round(r)),min(h,round(b)))
            for k,(l,t,r,b) in boxes.items() if min(w,r)-max(0,l)>4 and min(h,b)-max(0,t)>4}


def auto_runs(rec,w,h,d,grey):
    runs=[]
    for p in rec["parts"]:
        if p["kind"]!="shell":
            continue
        xy=points_px(p,rec,w,h)
        cy=np.mean([q[1] for q in xy])
        for i,(a,b) in enumerate(zip(xy,xy[1:]+xy[:1])):
            if abs(b[0]-a[0])<.20*d or abs(b[1]-a[1])>1.5*abs(b[0]-a[0]):
                continue
            xx=np.linspace(a[0],b[0],9).round().astype(int).clip(0,w-1)
            yy=np.linspace(a[1],b[1],9).round().astype(int).clip(0,h-1)
            diff=np.median(grey[(yy-3).clip(0,h-1),xx]-grey[(yy+3).clip(0,h-1),xx])
            if abs(diff)<12: continue
            inside_above=(a[1]+b[1])/2>cy
            bright_inside=(diff>0)==inside_above
            polarity=("light" if bright_inside else "dark")+("_above" if inside_above else "_below")
            runs.append({"id":p["id"]+"_edge_"+str(i),"part":p["id"],"indices":[i,(i+1)%len(xy)],
                         "polarity":polarity,"radius_d":.035})
    return runs[:32]


def reference_traces(image,rec):
    w,h=image.size
    _,_,diam=wheel_frame(rec,w,h)
    by_id={p["id"]:p for p in rec["parts"]}
    entries=rec.get("design",{}).get("edge_runs")
    grey=nd.gaussian_filter(np.asarray(image.convert("L"),dtype=float),1.25)
    if entries is None:
        entries=auto_runs(rec,w,h,diam,grey)
    rgb=np.asarray(image.convert("RGB"),dtype=float)
    bg=np.median(np.vstack([c.reshape(-1,3) for c in (rgb[:10,:10],rgb[:10,-10:],rgb[-10:,-10:],rgb[-10:,:10])]),axis=0)
    foreground_signal=nd.gaussian_filter(np.max(np.abs(rgb-bg),axis=2),1.25)
    traces=[]
    for run in entries:
        p=by_id[run["part"]]
        axis=run.get("axis","y")
        pp=points_px(p,rec,w,h)
        signal_image=foreground_signal if run["polarity"].startswith("solid") else grey
        trace_w,trace_h=w,h
        if axis=="x":
            pp=[(y,x) for x,y in pp]
            signal_image=signal_image.T
            trace_w,trace_h=h,w
        index=sorted(run["indices"],key=lambda i:pp[i][0])
        knots=np.array([pp[i] for i in index])
        if np.any(np.diff(knots[:,0])<1):
            continue
        step=max(2,round(diam*.012))
        xx=np.arange(max(2,math.ceil(knots[0,0]+1)),min(trace_w-2,math.floor(knots[-1,0])),step)
        if len(xx)<4:
            continue
        y0=np.interp(xx,knots[:,0],knots[:,1])
        rad=max(4,round(diam*run["radius_d"]))
        offsets=np.arange(-rad,rad+1)
        yy=np.clip(np.rint(y0[:,None]+offsets).astype(int),3,trace_h-4)
        contrast=signal_image[yy-3,xx[:,None]]-signal_image[yy+3,xx[:,None]]
        if run["polarity"] in ("light_below","dark_above","solid_after"):
            contrast*=-1
        # Dynamic programming follows one continuous ridge instead of jumping between letters and the wheel.
        signal=contrast-.60*np.abs(offsets)
        smooth=2.5*np.abs(offsets[:,None]-offsets)
        cost=signal[0]
        back=[]
        for row in signal[1:]:
            cand=cost[:,None]-smooth
            pred=np.argmax(cand,axis=0)
            back.append(pred)
            cost=row+cand[pred,np.arange(len(offsets))]
        inds=[int(np.argmax(cost))]
        for pred in reversed(back):
            inds.append(int(pred[inds[-1]]))
        inds=np.array(inds[::-1])
        rows=np.arange(len(xx))
        valid=(contrast[rows,inds]>14)&(np.abs(offsets[inds])<rad)
        if valid.sum()<4:
            continue
        traces.append(dict(id=run["id"],part=p["id"],index=index,knots=knots,xx=xx[valid],
                           yy=yy[rows,inds][valid],bottom=(run["polarity"].endswith("above") or run["polarity"]=="solid_before"),axis=axis,radius=rad))
    return traces


def data_pass(path):
    with Image.open(path) as im:
        rgba=np.asarray(im.convert("RGBA"))
    identifiers=rgba[:,:,1].astype(np.uint16) | (rgba[:,:,2].astype(np.uint16)<<8)
    return rgba[:,:,3]>127,identifiers


def trace_fit(ids,partnum,t):
    hit=(ids.T if t["axis"]=="x" else ids)==partnum
    if t["bottom"]:
        edges=hit.copy()
        edges[:-1]&=~hit[1:]
    else:
        edges=hit.copy()
        edges[1:]&=~hit[:-1]
    rad=max(11,2*t["radius"])
    delta=np.arange(-rad,rad+1)
    rows=np.clip(t["yy"][:,None]+delta,0,hit.shape[0]-1)
    candidates=edges[rows,t["xx"][:,None]]
    nearest=np.argmin(np.where(candidates,np.abs(delta),9999),axis=1)
    exists=candidates.any(axis=1)
    pred=rows[np.arange(len(rows)),nearest]
    return exists,t["yy"]-pred


def small_holes(m,limit=20):
    holes=nd.binary_fill_holes(m)&~m
    labels,n=nd.label(holes)
    if not n:
        return m
    counts=np.bincount(labels.ravel())
    counts[0]=limit+1
    return m|(counts[labels]<=limit)


def boundaries(mask):
    return mask&~nd.binary_erosion(mask)


def mask_scores(ref,pred,boxes):
    # Keep visible openings in wheel wells. No artificial boundary along the ROI is counted.
    out={}
    ref=small_holes(ref)
    pred=small_holes(pred)
    e1,e2=boundaries(ref),boundaries(pred)
    d1=nd.distance_transform_edt(~e1)
    d2=nd.distance_transform_edt(~e2)
    for key,(l,t,r,b) in boxes.items():
        roi=np.s_[t:b,l:r]
        a,z=ref[roi],pred[roi]
        ud=np.concatenate([d2[roi][e1[roi]],d1[roi][e2[roi]]])
        out[key]={"iou":float((a&z).sum()/max(1,(a|z).sum())),
                  "boundary_mean_px":float(np.mean(ud)) if len(ud) else 0,
                  "boundary_p95_px":float(np.percentile(ud,95)) if len(ud) else 0}
    return out


def evaluate(ref,boxes,traces,rec,path,diam):
    mask,ids=data_pass(path)
    ids_for={p["id"]:i+1 for i,p in enumerate(rec["parts"])}
    metrics=mask_scores(ref,mask,boxes)
    es={}
    trace_loss=[]
    for t in traces:
        hit,delta=trace_fit(ids,ids_for[t["part"]],t)
        test=np.arange(len(hit))%5==2
        train=~test
        penalty=np.where(hit,abs(delta),t["radius"]*2)
        es[t["id"]]={"n":len(hit),"coverage":float(hit.mean()),"mean_px":float(penalty.mean()),
                     "holdout_px":float(penalty[test].mean()) if np.any(test) else None}
        trace_loss.append(float(penalty[train].mean())/diam)
    def err(m):
        return .85*(1-m["iou"])+.65*m["boundary_mean_px"]/diam
    local=[err(v) for k,v in metrics.items() if k!="whole"]
    loss=.35*err(metrics["whole"])+.65*(np.mean(local) if local else err(metrics["whole"]))
    if trace_loss:
        loss+=.95*np.mean(trace_loss)
    return {"loss":float(loss),"regions":metrics,"edges":es},ids


def move_profiles(rec,ids,traces,w,h,diam,gain):
    candidate=copy.deepcopy(rec)
    lookup={p["id"]:(i+1,p) for i,p in enumerate(candidate["parts"])}
    changes={}
    for t in traces:
        partnum,p=lookup[t["part"]]
        good,diff=trace_fit(ids,partnum,t)
        good&=np.arange(len(good))%5!=2
        if good.sum()<4:
            continue
        x=t["xx"][good]; delta=diff[good]
        knots=t["knots"][:,0]
        eye=np.eye(len(knots))
        a=np.stack([np.interp(x,knots,col) for col in eye],axis=1)
        residual_weight=np.minimum(1,.020*diam/np.maximum(1,np.abs(delta)))
        curvature=np.diff(eye,n=2,axis=0)
        lhs=a.T@(a*residual_weight[:,None])+.45*eye+.42*curvature.T@curvature
        dq=np.linalg.solve(lhs,a.T@(residual_weight*delta))
        for ix,shift in zip(t["index"],dq):
            changes.setdefault((p["id"],ix,t["axis"]),[]).append(float(np.clip(shift*gain,-diam*.018,diam*.018)))
    for (key,ix,axis),shifts in changes.items():
        size,dim=(h,1) if axis=="y" else (w,0)
        unit=1000/size if rec["coord_space"]=="permille" else 1
        pt=lookup[key][1]["points"][ix]
        pt[dim]=round(float(np.clip(pt[dim]+median(shifts)*unit,0,size*unit)),4)
    return candidate


def optimise(image,alpha,seed,n,render_pass):
    w,h=image.size
    _,_,d=wheel_frame(seed,w,h)
    rois=zones(seed,w,h)
    keep=source_mask(image,alpha)
    traces=reference_traces(image,seed)
    current=copy.deepcopy(seed)
    def score(p):
        return evaluate(keep,rois,traces,p,render_pass(p),d)
    best,ids=score(current)
    initial=copy.deepcopy(best)
    log=[]
    for step in range(n):
        proposal=move_profiles(current,ids,traces,w,h,d,.82)
        sets=[("profiles",proposal)]
        cam=proposal.get("design",{}).get("camera")
        if cam and step<4:
            stride=[1.6,.85,.5,.28][step]
            for k in (-1,1):
                alt=copy.deepcopy(proposal)
                alt["design"]["camera"]["distance_d"]=round(float(np.clip(cam["distance_d"]+k*stride,3,40)),3)
                sets.append(("profiles & camera "+str(k),alt))
        trials=[]
        winner=None
        for label,cand in sets:
            if cand==current:
                continue
            try:
                result,pids=score(cand)
            except (RuntimeError,ValueError) as err:
                trials.append({"change":label,"rejected":str(err)[:380]})
                continue
            guard=all(result["regions"][k]["iou"]>=m["iou"]-.002 for k,m in best["regions"].items())
            trials.append({"change":label,"loss":result["loss"],"regional_guard":guard})
            if guard and result["loss"]<best["loss"]-0.000025 and (winner is None or result["loss"]<winner[0]["loss"]):
                winner=(result,pids,cand,label)
        if winner is None:
            log.append({"pass":step+1,"accepted":None,"trials":trials})
            break
        best,ids,current,label=winner
        log.append({"pass":step+1,"accepted":label,"result":best,"trials":trials})
    return current,{"regions_xyxy":rois,"initial":initial,"final":best,"iterations":log,
                    "edge_reference":"fixed high-contrast ridge inside initial search strips; every fifth sample is held out",
                    "mask_reference":"source alpha or corner-background estimate; interior openings preserved"}
