"""Blender scenes for the two six-zone replays in Figure 1.

blender -b --factory-startup -P figures/src/warehouse.py
Optional environment variables RMFS_FIG_OUT, RMFS_PX, RMFS_SAMPLES.
Floor cells and robot locations are observed. The appearance, shelf height,
lighting and external service desks are illustrative.
"""
import json
import math
import os
from pathlib import Path
import bpy
from mathutils import Vector

here=Path(__file__).resolve().parent
out=Path(os.getenv("RMFS_FIG_OUT",here.parents[1]/"outputs/figures")).resolve()
out.mkdir(parents=True,exist_ok=True)
g=json.loads((here/"map_6z_geom.json").read_text())
runs=json.loads((here/"scene.json").read_text())
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.preferences.filepaths.save_version=0
# Keep the saved file browser relative to the project on other machines.
for screen in bpy.data.screens:
    for area in screen.areas:
        for space in area.spaces:
            if space.type == "FILE_BROWSER" and space.params is not None:
                space.params.directory = b"//"
base=bpy.data.collections.new("Six-zone floor")
stacks={}
mats={}
ink="213951"
rail="567184"
sea="208D90"
red="EF4720"
cream="E2EBED"
white="FBFDFE"

def solid(part,c,x,y,z,w,d,h,b=.02):
    """Batch disconnected solids by object class, finish and bevel radius."""
    vs,fs=stacks.setdefault((part,c,b),([],[]))
    idx=len(vs)
    for s in (-1,1):
        for j,k in ((-1,-1),(1,-1),(1,1),(-1,1)):
            vs.append((x+j*w/2-12.5,y+k*d/2-16.5,z+s*h/2))
    for f in ((3,2,1,0),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)):
        fs.append(tuple(idx+n for n in f))

def material(c):
    if c not in mats:
        rgb=[int(c[i:i+2],16)/255 for i in (0,2,4)]
        col=[v/12.92 if v<=.04045 else ((v+.055)/1.055)**2.4 for v in rgb]+[1]
        m=bpy.data.materials.new(c)
        if bpy.app.version < (5,0,0):
            m.use_nodes=True
        shader=m.node_tree.nodes.get("Principled BSDF")
        shader.inputs["Base Color"].default_value=col
        shader.inputs["Roughness"].default_value=.55
        if c in [red,"F6550A"]:
            shader.inputs["Emission Color"].default_value=col
            shader.inputs["Emission Strength"].default_value=.25
        m.diffuse_color=col
        mats[c]=m
    return mats[c]

def flush(collection):
    for (name,color,rad),(verts,faces) in stacks.items():
        mesh=bpy.data.meshes.new(name)
        mesh.from_pydata(verts,[],faces)
        mesh.materials.append(material(color))
        item=bpy.data.objects.new(name,mesh)
        collection.objects.link(item)
        if rad:
            edge=item.modifiers.new("Edge radii","BEVEL")
            edge.width=rad
            edge.segments=2
            edge.harden_normals=True
    stacks.clear()

solid("Plinth",ink,12.5,16.5,-.44,26.65,36.6,.58,.17)
solid("Rim",rail,12.5,16.5,-.16,26.67,36.61,.13,.05)
solid("Aisles",white,12.5,16.5,-.055,26.62,36.54,.11,.04)
for cell in g["cells"]:
    x,y,k=cell["x"],cell["y"],cell["kind"]
    if k=="rack":
        # Open-sided shelving with two tiers and a recessed tray.
        solid("Pods",rail,x,y,.79,.89,.94,1.44,0)
        for j,z in enumerate([.18,.89]):
            solid("Ledges","A1B6C2",x,y,z,.978,.98,.09,0)
            for side in [-1,1]:
                col=("B6C9D3","D9E4EA","95AEBC")[(j+2*x+y+side)%3]
                solid("Totes",col,x+side*.21,y,z+.34,.378,.959,.46,.025)
        solid("Shelf cap","D7E4EA",x,y,1.54,.97,.985,.09,.014)
        solid("Inset","A9BFCC",x,y,1.595,.815,.82,.032,.009)
        for sign in [-1,1]:
            solid("Top bins","AEC6D5" if (x+y+sign)%3 else "D2E4EF",x,y+.194*sign,
                  1.637,.744,.334,.07,.025)
    elif k=="park":
        solid("Staging",cream,x,y,.007,.92,.92,.013,0)
        solid("Staging slots","AFC4CC",x,y,.018,.28,.085,.01,0)
    elif k=="pick":
        solid("Picking lanes","E6EFF7",x,y,.007,.90,.997,.014,0)
    elif k=="station":
        accent=red if cell["node"]==7 else sea
        s=-1 if y==0 else 1
        solid("Dock marking",accent,x,y,.012,.98,.98,.024,0)
        solid("Bench base",ink,x,y+s*1.07,.29,1.75,.92,.56,.06)
        solid("Dock",accent,x,y+s*1.07,.65,1.98,1.02,.33,.06)
        solid("Worktop",white,x,y+s*1.07,.90,1.86,.98,.17,.05)
        for i in range(6):
            solid("Rollers",rail,x+(i-2.5)*.174,y+s*1.07,1.02,.113,.72,.08,.029)
        for i in [-1,1]:
            solid("Guard",accent,x+i*.793,y+s*1.07,1.055,.20,.97,.13,.04)
        solid("Scanner",ink,x+.58,y+s*1.28,1.17,.34,.19,.42,.04)
        solid("Signal",accent,x+.58,y+s*1.28,1.407,.38,.225,.12,.04)
for y in [0,33]:
    s=-1 if not y else 1
    for x in [5.5,12.5,19.5]:
        c=red if (x==5.5 and not y) else sea
        solid("Bank fascia",c,x,y+1.668*s,-.12,5.81,.145,.425,.046)
        solid("Bay",c,x,y+1.06*s,.108,5.85,1.14,.2,.02)
for y in [3,15.56,17.44,30]:
    for i in range(36):
        solid("Aisle marking","93ABBB",2+i*.61,y,.016,.29,.065,.022,0)
flush(base)

def robot(r):
    x,y=r["x"],r["y"]
    highlighted=r["loaded"] and r["bank0"]
    c=red if highlighted else "386B8D"
    solid("Drives",ink,x,y,.155,.82,.86,.27,.08)
    solid("Housings",c if r["loaded"] else "65879D",x,y,.37,.9,.9,.28,.103)
    solid("Lift",ink,x,y,.54,.73,.73,.12,.052)
    for side in [-1,1]:
        solid("Lights",cream,x+.266*side,y-.441,.384,.142,.026,.073,.012)
    if r["loaded"]:
        solid("Loads",c,x,y,.99,.794,.8,.83,.042)
        solid("Load trim","A53619" if highlighted else ink,x,y,1.40,.912,.912,.13,.039)
        solid("Top",red if highlighted else "315F7F",x,y,1.53,.879,.879,.18,.066)
        solid("Cover","F6550A" if highlighted else "4E7D98",x,y,1.628,.71,.71,.053,.022)
        if highlighted:
            solid("Target stripe",white,x,y,1.669,.715,.16,.022,.01)
    else:
        solid("Empty deck","B5D0DD",x,y,.608,.584,.584,.06,.025)
        solid("Platform",rail,x,y,.65,.33,.33,.05,.015)

def aim(o,target=(0,0,.56)):
    o.rotation_euler=(Vector(target)-o.location).to_track_quat("-Z","Y").to_euler()

camdata=bpy.data.cameras.new("Site plan")
camdata.type="ORTHO"
cam=bpy.data.objects.new("Axonometric view",camdata)
cam.location=(13,-46,58)
aim(cam)
camdata.ortho_scale=36.9
base.objects.link(cam)
for p,energy,size in [((-17,-18,38),13500,17),((25,7,31),4900,24)]:
    lamp=bpy.data.lights.new("Softbox","AREA")
    lamp.energy=energy
    lamp.shape="DISK"
    lamp.size=size
    obj=bpy.data.objects.new("Softbox",lamp)
    obj.location=p
    aim(obj)
    base.objects.link(obj)
sky=bpy.data.worlds.new("Studio")
if bpy.app.version < (5,0,0):
    sky.use_nodes=True
sky.node_tree.nodes["Background"].inputs["Color"].default_value=(.9,.95,1,1)
sky.node_tree.nodes["Background"].inputs["Strength"].default_value=.72
scenes=[]
for i,run in enumerate(runs):
    assert len({(r["x"],r["y"]) for r in run["robots"]})==len(run["robots"])==160
    assert run["tick"]==700 and run["seed"]==80000
    scene=bpy.context.scene if not i else bpy.data.scenes.new("Adaptive")
    scene.name=run["method"]
    scene["tick"]=700
    scene["events_sha256"]=run["sha256"]
    scene.collection.children.link(base)
    cars=bpy.data.collections.new(run["method"])
    for r in run["robots"]:
        robot(r)
    flush(cars)
    scene.collection.children.link(cars)
    scene.camera=cam
    scene.world=sky
    scene.render.engine="CYCLES"
    scene.cycles.samples=int(os.environ.get("RMFS_SAMPLES","40"))
    scene.cycles.max_bounces=4
    scene.cycles.use_denoising=True
    scene.cycles.seed=80000
    scene.render.resolution_x=int(os.environ.get("RMFS_PX","1560"))
    scene.render.resolution_y=scene.render.resolution_x
    scene.render.resolution_percentage=100
    scene.render.film_transparent=True
    scene.render.use_stamp_filename=False
    scene.render.image_settings.file_format="PNG"
    scene.render.image_settings.color_mode="RGBA"
    scene.view_settings.view_transform="AgX"
    scene.view_settings.look="AgX - Medium High Contrast"
    scene.render.filepath="//"+("zone.png","adaptive.png")[i]
    scenes.append(scene)
bpy.ops.wm.save_as_mainfile(filepath=str(out/"warehouse.blend"),compress=True,relative_remap=False)
for scene in scenes:
    bpy.ops.render.render(scene=scene.name,write_still=True)
