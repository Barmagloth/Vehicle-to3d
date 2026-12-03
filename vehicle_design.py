"""Dimensionless layout constraints and reusable measurements of side-view motifs."""
import math
from statistics import median
from recipe import points_px, wheel_frame

SOURCES = {
    "circuit": "https://www.man.eu/ntg_media/media/content_medien/doc/bw_master/truck_forum_1/br_MAN_Oldtimer_Booklet_de_Mai2018_screen.pdf",
    "rally_width": "https://www.hino-global.com/corp/dakar/history_racereport/pdf/racereports2016_e.pdf",
    "rally_track": "https://tarantas.news/posts/id24529-qxcgvravdv6wsmzgaqrr",
}


def coord_pair(p, rec, w, h):
    return tuple(p) if rec["coord_space"]=="pixels" else (p[0]*w/1000,p[1]*h/1000)


def component_span(p):
    near,far=p["depth"]
    return 2*max(abs(near),abs(far)) if p["mirror"] else far-near


def layout(rec, w, h):
    design=rec.get("design",{})
    parts={p["id"]:p for p in rec["parts"]}
    wheels=[p for p in parts.values() if p["kind"]=="wheel"]
    _,_,diam=wheel_frame(rec,w,h)
    x=[points_px(p,rec,w,h)[0][0] for p in wheels]
    base=(max(x)-min(x))/diam
    result={"family":design.get("family","unclassified"),"base_d":base,"body_scale":1.0,
            "wheel_depths":{},"camera":None,"style":{}}
    if sum(p["mirror"] for p in wheels)>=2 and base>.5 and design.get("family")=="cabover_competition" and design.get("cab") in parts:
        # W/B = T/B + w/B at the outermost axle. Each observation is a soft prior.
        # MAN reports W/overall length. Convert with the length/base of this drawing.
        lengths=[pnt[0] for p in parts.values() for pnt in points_px(p,rec,w,h)]
        for p in wheels:
            q=points_px(p,rec,w,h)
            lengths.extend([q[0][0]-(q[2][1]-q[1][1])/2,q[0][0]+(q[2][1]-q[1][1])/2])
        length_over_base=(max(lengths)-min(lengths))/(diam*base)
        tyre_widths=[p["depth"][1]-p["depth"][0] for p in wheels]
        widest=max(tyre_widths)*1.02
        targets=[("rally track / base",2155/4250,.050),
                 ("rally width / base minus tyre",median([2500/3890,2500/3970])-widest/base,.085),
                 ("circuit width / length adapted to this side view",2550/5700*length_over_base-widest/base,.060)]
        track_ratio=sum(value/spread**2 for _,value,spread in targets)/sum(1/spread**2 for _,_,spread in targets)
        track=track_ratio*base
        for p,tread in zip(wheels,tyre_widths):
            result["wheel_depths"][p["id"]]=[-(track+tread)/2,-(track-tread)/2]
        front_i=(x.index(max(x)) if design.get("direction","right")=="right" else x.index(min(x)))
        cab_target=.98*(track+tyre_widths[front_i]*1.02)
        result.update(body_scale=cab_target/max(component_span(parts[design["cab"]]),.05),
                      track_d=track, track_base_ratio=track_ratio,
                      wheel_envelope_d=track+widest, wheel_envelope_base_ratio=(track+widest)/base,
                      targets=[dict(label=k,ratio=v,design_tolerance=s) for k,v,s in targets],sources=SOURCES)
    cam=design.get("camera")
    if cam:
        ref=parts[rec["reference_wheel"]]
        d0,d1=result["wheel_depths"].get(ref["id"],ref["depth"])
        recess=ref.get("hub_recess",.16)
        result["camera"]={"principal_px":coord_pair(cam["principal"],rec,w,h),"distance_d":cam["distance_d"],
                          "plane_y":d0+(d1-d0)*recess}
    if design.get("front"):
        roles=design["front"]
        q=lambda r: points_px(parts[roles[r]],rec,w,h)
        crease=q("crease")
        # Select long oblique segments. Near-horizontal returns and vertical seams are excluded.
        slopes=[]
        for a,b in zip(crease,crease[1:]+crease[:1]):
            dx,dy=abs(b[0]-a[0]),abs(b[1]-a[1])
            deg=math.degrees(math.atan2(dy,dx))
            if 19<=deg<=72 and math.hypot(dx,dy)>=.035*diam:
                slopes.append((math.hypot(dx,dy),deg))
        angle=max(slopes)[1] if slopes else 40
        stripe=q("accent")
        left=min(stripe,key=lambda a:a[0])
        right=max(stripe,key=lambda a:a[0])
        stripe_angle=math.degrees(math.atan2(right[1]-left[1],abs(right[0]-left[0]) or 1))
        vent=q("vent")
        opening=abs(vent[1][1]-vent[0][1])
        slats=max(3,min(12,round(opening/diam*41)))
        result["style"]={"crease_deg":angle,"accent_deg":stripe_angle,
                         "slat_pitch_d":opening/(slats+1)/diam,"source_roles":roles}
    return result
