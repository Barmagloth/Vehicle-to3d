"""Appearance presets and recipe-defined finishes, shared by rendering and ink transfer."""
DEFAULTS = {
    "ivory": ("ddd8bb", .22, .45), "light": ("f2efd7", .17, .45),
    "graphite": ("303630", .47, .46), "rubber": ("282c29", .02, .79),
    "steel": ("697677", .73, .37), "alloy": ("b9b8a4", .68, .32),
    "bluegray": ("556669", .55, .49), "glass": ("34474b", .30, .18),
    "red": ("a9251b", .34, .42), "oxide": ("665044", .38, .67),
    "amber": ("c58b42", .32, .31), "ink": ("484a3d", .08, .74),
}


def palette_for(recipe):
    palette=DEFAULTS.copy()
    base_class={name:name for name in palette}
    for item in recipe.get("materials",[]):
        base=item["base"]
        _,metal,rough=palette[base]
        palette[item["id"]]=(item["color"][1:], item.get("metallic",metal), item.get("roughness",rough))
        base_class[item["id"]]=base
    return palette,base_class
