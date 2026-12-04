"""Resolve only the wheel features actually requested by a recipe."""
import math

MODES = ("unspecified", "bolted_cartridge")
BRAKES = ("unspecified", "none", "drum")
TYRES = ("smooth", "circumferential")


def schema():
    return {"type":"object", "additionalProperties":False, "properties":{
        "mount":{"enum":list(MODES)}, "brake":{"enum":list(BRAKES)}, "tyre":{"enum":list(TYRES)},
        "bolt_count":{"type":"integer","minimum":3,"maximum":16},
        "openings":{"type":"integer","minimum":0,"maximum":32},
        "opening_fraction":{"type":"number","exclusiveMinimum":0,"exclusiveMaximum":1},
        "opening_phase":{"type":"number","minimum":0,"exclusiveMaximum":1},
        "trim_material":{"type":"string"}, "cap_material":{"type":"string"},
        "basis":{"enum":["seen","assumed"]}, "reason":{"type":"string"}
    }, "required":["basis","reason"]}


def resolve(part, materials):
    supplied = part.get("wheel_spec", {})
    if not isinstance(supplied,dict) or (supplied and part["kind"]!="wheel"):
        raise ValueError("wheel_spec requires a wheel")
    spec = dict(mount="unspecified",brake="unspecified",tyre="smooth",openings=0,
                opening_fraction=.45,opening_phase=0.,basis="assumed",
                reason="Only the external wheel envelope is specified.")
    if "wheel_spec" in part:
        if part["kind"]!="wheel" or set(supplied)-schema()["properties"].keys():
            raise ValueError("Unrecognized wheel specification")
        if supplied.get("basis") not in ("seen","assumed") or not str(supplied.get("reason","")).strip():
            raise ValueError("Requested wheel features need a source or a stated assumption")
        spec.update(supplied)
    if spec["mount"] not in MODES or spec["brake"] not in BRAKES or spec["tyre"] not in TYRES:
        raise ValueError("Unsupported wheel mount, brake or tyre")
    count=spec.get("bolt_count")
    if spec["mount"]=="bolted_cartridge":
        if type(count) is not int or not 3<=count<=16:
            raise ValueError("A bolted cartridge needs an explicit count of 3 to 16 studs")
    elif count is not None or spec["brake"]=="drum":
        raise ValueError("To build fasteners or a supported brake drum, specify the bolted cartridge")
    if type(spec["openings"]) is not int or not 0<=spec["openings"]<=32:
        raise ValueError("Invalid wheel opening count")
    for field in ("opening_fraction","opening_phase"):
        value=spec[field]
        if type(value) not in (int,float) or not math.isfinite(value) or not 0<=value<1:
            raise ValueError("Invalid wheel opening geometry")
    if spec["opening_fraction"]==0:
        raise ValueError("Opening fraction must be positive")
    for field in ("trim_material","cap_material"):
        if field in spec and spec[field] not in materials: raise ValueError("Unknown wheel finish")
    return spec


def rim_topology(spec,bolts):
    count=spec["openings"]
    unit=math.lcm(2*bolts if bolts else 1,count or 1)
    segments=math.ceil(max(96,6*count)/unit)*unit
    if not count: return segments,None
    period=segments//count
    start=round(period*spec["opening_phase"])
    width=max(1,min(period-2,round(period*spec["opening_fraction"])))
    return segments,{"bands":(2,8),"period":period,"gap":{(start+i)%period for i in range(width)}}
