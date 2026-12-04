"""Sectioned wheel end. Axial stations increase outwards on either side of the vehicle."""
import math
from mathutils import Vector
from joint_geometry import band_faces, subtract, solid_loops

TAU = 2 * math.pi
BOLT_CIRCLE = .35


def turned(mesh, name, mid, sign, section, material, parent, origin=None, n=72, solid=False):
    verts = [(mid.x+r*math.cos(TAU*i/n), mid.y+sign*z, mid.z+r*math.sin(TAU*i/n))
             for r,z in section for i in range(n)]
    fs = band_faces(n,len(section),not solid)
    if solid:
        fs += [tuple(reversed(range(n))),tuple(range((len(section)-1)*n,len(section)*n))]
    return mesh(name,verts,fs,material,parent,origin=mid if origin is None else origin,smooth=True)


def stations(r,h,shift):
    face = (.68-shift)*h
    back = face-.12*h
    start = back-.79*h
    ball = min(.036*r,.080*h)
    return face,back,start,ball


def fixed_beam(mesh, key, center, sides, r,h,shift,parent):
    """One fixed casting with stepped machined journals; each bearing butts against a shoulder."""
    _,back,start,_ = stations(r,h,shift)
    profile = []
    for y,sign,side in sides:
        seq = [(.24*r,start-.24*h),(.235*r,start-.15*h),(.18*r,start-.085*h),
               (.18*r,start),(.12*r,start),(.12*r,back-.20*h),
               (.091*r,back-.20*h),(.091*r,back+.092*h)]
        profile += [(rad,y+sign*z) for rad,z in seq]
    if len(sides)==1:
        y,sign,_ = sides[0]
        profile += [(.24*r,y+sign*(start-.24*h-.27*r))]
    # Keep ordering of concentric shoulder vertices even when two have identical Y.
    if len(sides)==2:
        seq_len = len(seq)
        profile = list(reversed(profile[:seq_len])) + profile[seq_len:]
    else:
        profile = [profile[-1]]+profile[:-1]
    obj = turned(mesh,key+".axle",Vector((center.x,0,center.z)),1,profile,"bluegray",parent,solid=True)
    obj["function"] = "Stationary axle housing, shoulders and spindle journals"
    return obj


def ball_rows(mesh,name,mid,sign,offsets,orbit,ball,parent):
    verts,faces=[],[]
    for offset in offsets:
        for i in range(12):
            a=TAU*i/12
            center=mid+Vector((orbit*math.cos(a),sign*offset,orbit*math.sin(a)))
            base=len(verts)
            verts.append(center+Vector((0,-ball,0)))
            for j in range(1,8):
                theta=math.pi*j/8
                for k in range(16):
                    v=TAU*k/16
                    verts.append(center+Vector((ball*math.sin(theta)*math.cos(v),-ball*math.cos(theta),
                                                ball*math.sin(theta)*math.sin(v))))
            end=len(verts)
            verts.append(center+Vector((0,ball,0)))
            for k in range(16):
                k1=(k+1)%16
                faces.extend([(base,base+1+k,base+1+k1),(end,end-16+k1,end-16+k)])
            faces.extend(tuple(v+base+1 for v in f) for f in band_faces(16,7))
    return mesh(name,verts,faces,"steel",parent,origin=mid,smooth=True)


def hex_nut(mesh,name,center,sign,bore,across_radius,height,parent):
    n=24
    def loop(outer,z,scale=1):
        pts=[]
        for i in range(n):
            a=TAU*i/n
            radius=(across_radius*math.cos(math.pi/6)/math.cos((a+math.pi/6)%(math.pi/3)-math.pi/6)
                    if outer else bore)
            pts.append(tuple(center+Vector((radius*scale*math.cos(a),sign*z,radius*scale*math.sin(a)))))
        return pts
    rings=[loop(True,0),loop(True,height*.14),loop(True,height*.87),loop(True,height,.9),
           loop(False,height),loop(False,0)]
    return mesh(name,sum(rings,[]),band_faces(n,len(rings),True),"alloy",parent,origin=center)


def perforated_disc(verts, faces, mid, radius, segments, rings, count):
    """Tile each bolt sector from the annular boundary to a real through bore."""
    if segments % (2*count):
        raise ValueError("Bolt sectors must divide the wheel tessellation")
    pitch = segments // count
    for i in range(count):
        angle = TAU*i/count
        cx,cz = mid.x+BOLT_CIRCLE*radius*math.cos(angle), mid.z+BOLT_CIRCLE*radius*math.sin(angle)
        arc = [(i*pitch+j)%segments for j in range(-pitch//2,pitch//2+1)]
        ifaces = []
        for inner,outer in ((0,1),(rings-1,rings-2)):
            border = [inner*segments+j for j in arc] + [outer*segments+j for j in reversed(arc)]
            bore = []
            for corner in border:
                x,y,z = verts[corner]
                length = math.hypot(x-cx,z-cz)
                bore.append(len(verts))
                verts.append((cx+.028*radius*(x-cx)/length,y,cz+.028*radius*(z-cz)/length))
            for j in range(len(bore)):
                k=(j+1)%len(bore)
                faces.append((border[j],border[k],bore[k],bore[j]))
            ifaces.append(bore)
        top,bottom = ifaces
        for j in range(len(top)):
            k = (j+1)%len(top)
            faces.append((top[j],top[k],bottom[k],bottom[j]))


def install_end(mesh,empty,mid,sign,prefix,r,h,shift,pivot,axle,spec):
    n_lugs=spec["bolt_count"]
    face,back,start,ball=stations(r,h,shift)
    inner=.169*r
    outer=inner+2*ball
    shell=outer+.032*r
    def lat(label,profile,mat,parent,**kw):
        return turned(mesh,prefix+"."+label,mid,sign,profile,mat,parent,**kw)
    fixed=empty(prefix+".fixed_end",mid,axle)
    fixed["function"]="Fixed races and retention; wheel rotates around the spindle"
    fixed["evidence"]="inferred wheel-end layout"
    end=back-.20*h
    lat("inner_race",[(.12*r,start),(inner,start),(inner,end),(.12*r,end)],"alloy",fixed)
    lat("outer_race",[(outer,start),(shell,start),(shell,end),(outer,end)],"steel",pivot)
    # The cage is a separate carrier. Its orbital speed is not tied to wheel speed.
    cage=empty(prefix+".bearing_cage",mid,axle)
    cage["joint_type"]="bearing_cage"; cage["evidence"]="unseen rolling elements; illustrative cartridge"
    ball_rows(mesh,prefix+".rolling_elements",mid,sign,
              (start+.25*(end-start),start+.75*(end-start)),inner+ball,ball,cage)
    lat("retainer",[(.091*r,end),(.165*r,end),(.165*r,end+.08*h),
                    (.14*r,end+.115*h),(.091*r,end+.115*h)],"steel",fixed,n=12)
    # Rotor, wheel pilot and mounting flange are a single hollow stepped casting.
    hub=lat("hub",[(shell,start),(shell+.027*r,start),(shell+.032*r,start+.09*h),(shell+.027*r,back-.24*h),
                   (.305*r,back-.14*h),(.394*r,back-.14*h),(.405*r,back-.115*h),(.405*r,back),
                   (.209*r,back),(.209*r,face+.035*h),(.19*r,face+.035*h),
                   (.187*r,back-.07*h),(shell,end)],"bluegray",pivot)
    cap_tick=(.84-shift)*h
    cap=lat("cap",[(.19*r,face+.035*h),(.203*r,face+.035*h),(.196*r,cap_tick),
                   (.125*r,cap_tick+.033*h),(.018*r,cap_tick+.043*h)],spec.get("cap_material","graphite"),pivot,
            origin=mid+Vector((0,sign*cap_tick,0)),solid=True)
    cap["function"]="Dust cover over the shaft retainer"
    # An inboard drum shares the piloted bolt circle. Its hollow skirt clears the fixed backing plate.
    drum=None
    if spec["brake"]=="drum":
        drum=lat("brake_drum",[(.307*r,back-.24*h),(.307*r,back-.14*h),(.425*r,back-.14*h),
                 (.56*r,back-.24*h),(.606*r,back-.30*h),(.606*r,start-.055*h),
                 (.57*r,start-.055*h),(.57*r,back-.37*h),(.42*r,back-.24*h)],"graphite",pivot)
        lat("backing_plate",[(.18*r,start-.085*h),(.29*r,start-.085*h),(.553*r,start-.075*h),
                             (.558*r,start-.043*h),(.29*r,start-.052*h),(.18*r,start-.052*h)],
            "bluegray",fixed)
        drum["evidence"]="Assumed enclosed brake drum; internal actuation not specified by the sketch"
    tools=[]
    pitch=BOLT_CIRCLE*r
    shank,clear=.024*r,.028*r
    head_seat=back-(.24 if drum else .14)*h
    for i in range(n_lugs):
        a=TAU*i/n_lugs
        dx,dz=pitch*math.cos(a),pitch*math.sin(a)
        centre=mid+Vector((dx,0,dz))
        def circle(z):
            return [centre+Vector((clear*math.cos(TAU*j/20),sign*z,clear*math.sin(TAU*j/20))) for j in range(20)]
        tools.append(solid_loops(circle(back-.33*h),circle(face+.15*h)))
        turned(mesh,prefix+".stud."+str(i+1),centre,sign,
               [(.045*r,head_seat-.07*h),(.045*r,head_seat),(shank,head_seat),
                (shank,face+.084*r)],"steel",pivot,n=24,solid=True)
        hex_nut(mesh,prefix+".lug."+str(i+1),centre+Vector((0,sign*face,0)),sign,
                shank,.045*r,.068*r,pivot)
    subtract(hub,tools)
    if drum is not None: subtract(drum,tools)
    hub["function"]="Rotating piloted flange, drilled on the same circle as the wheel disc"
