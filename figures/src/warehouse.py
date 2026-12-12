"""Run with blender --background --python figures/src/warehouse.py."""
import bpy, json, math, os
from mathutils import Vector
from pathlib import Path
here=Path(__file__).resolve().parent
out=Path(os.getenv('RMFS_FIG_OUT',here.parents[1]/'outputs/figures')).resolve()
out.mkdir(parents=True,exist_ok=True)
g=json.loads((here/'map_6z_geom.json').read_text())
bpy.ops.wm.read_factory_settings(use_empty=True)
scene=bpy.context.scene
scene.render.engine='CYCLES'
scene.cycles.samples=14
scene.cycles.use_denoising=True
scene.render.resolution_x=1760
scene.render.resolution_y=1870
scene.render.resolution_percentage=100
scene.render.film_transparent=True
scene.view_settings.view_transform='AgX'
scene.view_settings.look='AgX - Medium High Contrast'
world=bpy.data.worlds.new('Sky')
scene.world=world
world.use_nodes=True
world.node_tree.nodes['Background'].inputs[0].default_value=(.82,.9,1,1)
world.node_tree.nodes['Background'].inputs[1].default_value=.82
blue='236183'
navy='1A3349'
pale='C7D5DB'
teal='008775'
red='EB521B'
gold='FFAC3D'
ivory='FAFCFD'
batches={}
def block(name,color,x,y,z,w,d,h):
    verts,faces=batches.setdefault((name,color),([],[]))
    i=len(verts)
    for k in [-1,1]:
        for u,v in [(-1,-1),(1,-1),(1,1),(-1,1)]:
            verts.append((x+u*w/2-12.5,y+v*d/2-16.5,z+k*h/2))
    for f in [(3,2,1,0),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]:
        faces.append(tuple(i+a for a in f))
block('Foundation',navy,12.5,16.5,-.34,26.35,34.35,.46)
block('Floor',ivory,12.5,16.5,-.06,26.15,34.15,.16)
for c in g['cells']:
    x,y,k=c['x'],c['y'],c['kind']
    if k=='rack':
        block('Steel frame',navy,x,y,.88,.94,.94,1.72)
        for j in range(3):
            block('Shelf',pale,x,y,.26+.52*j,.99,.98,.08)
            for i in [-1,1]:
                block('Bins',('9AB3C3','D0DCE0','6791AA')[(y+x+j)%3],x+i*.223,y,.51+.52*j,.4,.97,.37)
        block('Top rail',blue,x,y,1.82,.975,.976,.07)
        block('Lid',pale,x,y,1.87,.78,.81,.06)
    if k=='station':
        col=red if c['node']==7 else teal
        sign=1 if y==0 else -1
        block('Station',col,x,y,.7,1.82,1.15,1.36)
        block('Bench',navy,x,y+sign*.52,1.22,1.94,.65,.18)
        block('Station fascia',col,x,y,1.6,1.92,1.22,.28)
        block('Light',ivory,x,y,1.76,1.29,.15,.08)
        block('Approach',col,x,y+sign*1.48,.04,1.5,1.78,.02)
    if k=='park':
        block('Parking',pale,x,y,.025,.90,.9,.012)
for y in [0,33]:
    for x in [5.5,12.5,19.5]:
        block('Station pair',red if x==5.5 and y==0 else teal,x,y,.12,5.9,1.05,.18)
for y in [3,30]:
    for i in range(40):
        block('Lane marks','77939E',.7+i*.60,y,.031,.31,.075,.02)
def robot(x,y,loaded):
    block('Wheelbase',navy,x,y,.24,.85,.91,.34)
    block('Vehicle',gold,x,y,.51,.91,.96,.34)
    block('Skirt',navy,x,y,.67,.70,.69,.08)
    if loaded:
        block('Load',blue,x,y,1.03,.78,.78,.69)
        block('Cover',ivory,x,y,1.41,.8,.8,.09)
    for dx in [-.28,.28]:
        block('Headlight',ivory,x+dx,y-.49,.55,.13,.03,.11)
for c in g['cells']:
    x,y,k=c['x'],c['y'],c['kind']
    if (k in ['aisle','pick','apron'] and ((17*x+11*y+3*x*y)%31 in [0,3,17]) and y>=5) or (y in [1,2,3,4] and x in [4,7]):
        robot(x,y,(y<5 or (x+y)%3==0))
materials={}
for (name,color),(verts,faces) in batches.items():
    m=bpy.data.meshes.new(name)
    m.from_pydata(verts,[],faces)
    o=bpy.data.objects.new(name,m)
    scene.collection.objects.link(o)
    if color not in materials:
        mat=bpy.data.materials.new(color)
        mat.diffuse_color=tuple((int(color[i:i+2],16)/255)**2.2 for i in (0,2,4))+(1,)
        mat.use_nodes=True
        mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value=mat.diffuse_color
        materials[color]=mat
    m.materials.append(materials[color])
    mod=o.modifiers.new('Edge highlights','BEVEL')
    mod.width=.033
    mod.segments=2
def orient(obj,pos):
    obj.location=pos
    obj.rotation_euler=(Vector((0,0,.8))-Vector(pos)).to_track_quat('-Z','Y').to_euler()
bpy.ops.object.light_add(type='SUN')
sun=bpy.context.object
orient(sun,(-12,-14,32))
sun.data.energy=3.5
sun.data.angle=.26
bpy.ops.object.camera_add()
cam=bpy.context.object
scene.camera=cam
orient(cam,(11,-33,57))
cam.data.type='ORTHO'
cam.data.ortho_scale=39.8
scene.render.filepath='//warehouse.png'
bpy.ops.wm.save_as_mainfile(filepath=str(out/'warehouse.blend'),compress=True)
bpy.ops.render.render(write_still=True)
