"""Render clean orthographic 3D isometric RMFS warehouse (W-RMFS-6Z) in Blender 5.2.2 LTS."""
import json
import math
import os
import sys
from pathlib import Path

import bpy
from mathutils import Euler, Vector

FIG_DIR = Path(__file__).resolve().parent
GEOM = json.loads((FIG_DIR / "map_6z_geom.json").read_text())
W, H = GEOM["width"], GEOM["height"]
OUT_PNG = FIG_DIR / "fig1_blender_render.png"
OUT_BLEND = FIG_DIR / "fig1_blender_scene.blend"


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_mat(name, rgba, roughness=0.55, metallic=0.05, alpha=1.0):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (rgba[0], rgba[1], rgba[2], 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if alpha < 1.0:
        bsdf.inputs["Alpha"].default_value = alpha
        if hasattr(mat, "blend_method"):
            mat.blend_method = "BLEND"
    return mat


def hex_to_linear(hex_str):
    h = hex_str.lstrip("#")
    srgb = [int(h[i:i+2], 16) / 255.0 for i in (0, 2, 4)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in srgb]
    return tuple(lin)


def add_box(name, loc, scale, mat, bevel=0.0):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = scale
    obj.data.materials.append(mat)
    if bevel > 0:
        mod = obj.modifiers.new("Bevel", "BEVEL")
        mod.width = bevel
        mod.segments = 2
    return obj


def add_cylinder(name, loc, radius, depth, mat, verts=20):
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=radius, depth=depth, location=loc)
    obj = bpy.context.active_object
    obj.name = name
    obj.data.materials.append(mat)
    return obj


def main():
    clear_scene()
    scene = bpy.context.scene

    # Use Cycles CPU with OpenImageDenoise for razor-sharp architectural studio lighting & soft AO
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 48
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 2
    scene.render.resolution_x = 1800
    scene.render.resolution_y = 1480
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.film_transparent = True
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"

    # Pure white world studio illumination
    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    bg.inputs["Strength"].default_value = 0.85

    # Materials matched strictly to STYLE_GUIDE.md
    m_floor = make_mat("Floor", hex_to_linear("#F7F9FB"), roughness=0.75, metallic=0.0)
    m_floor_border = make_mat("FloorBorder", hex_to_linear("#CBD5E1"), roughness=0.7, metallic=0.0)
    m_aisle_stripe = make_mat("AisleTile", hex_to_linear("#EDF2F7"), roughness=0.8, metallic=0.0)
    m_rack_frame = make_mat("RackFrame", hex_to_linear("#7D8A97"), roughness=0.55, metallic=0.15)
    m_pod_box = make_mat("PodBox", hex_to_linear("#CBD5E1"), roughness=0.65, metallic=0.02)
    m_pod_accent = make_mat("PodAccent", hex_to_linear("#94A3B8"), roughness=0.6, metallic=0.05)

    # Editorial Okabe-Ito derived accents
    m_teal_zone = make_mat("TealPickupZone", hex_to_linear("#007F70"), roughness=0.45, alpha=0.22)
    m_teal_edge = make_mat("TealEdge", hex_to_linear("#007F70"), roughness=0.35)
    m_blue_zone = make_mat("BlueBankZone", hex_to_linear("#0072B2"), roughness=0.45, alpha=0.20)
    m_blue_edge = make_mat("BlueEdge", hex_to_linear("#0072B2"), roughness=0.35)
    m_verm_zone = make_mat("VermFaultZone", hex_to_linear("#D55E00"), roughness=0.40, alpha=0.28)
    m_verm_station = make_mat("VermStation", hex_to_linear("#D55E00"), roughness=0.35, metallic=0.1)
    m_healthy_station = make_mat("HealthyStation", hex_to_linear("#0072B2"), roughness=0.35, metallic=0.1)
    m_navy_station = make_mat("NavyStation", hex_to_linear("#193A56"), roughness=0.35, metallic=0.1)

    m_amr_body = make_mat("AMRChassis", hex_to_linear("#1E293B"), roughness=0.35, metallic=0.35)
    m_amr_top_fault = make_mat("AMRFault", hex_to_linear("#D55E00"), roughness=0.35, metallic=0.1)
    m_amr_top_healthy = make_mat("AMRHealthy", hex_to_linear("#0072B2"), roughness=0.35, metallic=0.1)
    m_amr_top_pick = make_mat("AMRPick", hex_to_linear("#007F70"), roughness=0.35, metallic=0.1)
    m_amr_top_idle = make_mat("AMRIdle", hex_to_linear("#64748B"), roughness=0.4, metallic=0.1)

    # Coordinate convention: center warehouse at (0, 0), bank 0 (y=0) in foreground-left!
    cx_off = (W - 1) / 2.0
    cy_off = (H - 1) / 2.0

    def xy(x, y):
        return (x - cx_off, cy_off - y)

    # Clean architectural base plinth
    add_box("BasePlinth", (0, 0, -0.35), (W + 1.4, H + 1.4, 0.7), m_floor_border)
    add_box("MainFloor", (0, 0, -0.02), (W + 0.6, H + 0.6, 0.08), m_floor)

    # Highlight zones (1: Pickup Zone z=0 in teal; 2: Degraded Bank 0 apron in vermilion; 3: Healthy Bank 1 apron in blue)
    # Zone 0 racks are in x in [3..8], y in [4..15]; Bank 0 apron is x in [2..9], y in [0..2]; Bank 1 apron x in [9..16], y in [0..2]
    z0_x0, z0_y0 = xy(5.5, 9.5)
    add_box("PickupOverlay", (z0_x0, z0_y0, 0.035), (6.4, 12.2, 0.02), m_teal_zone)
    # Thin crisp teal frame border around Zone 0
    for name, loc, sc in [
        ("ZF_N", (z0_x0, z0_y0 + 6.1, 0.05), (6.5, 0.16, 0.05)),
        ("ZF_S", (z0_x0, z0_y0 - 6.1, 0.05), (6.5, 0.16, 0.05)),
        ("ZF_W", (z0_x0 - 3.2, z0_y0, 0.05), (0.16, 12.2, 0.05)),
        ("ZF_E", (z0_x0 + 3.2, z0_y0, 0.05), (0.16, 12.2, 0.05)),
    ]:
        add_box(name, loc, sc, m_teal_edge)

    # Bank 0 degraded workstation apron (x in [2..8], y in [0..2])
    b0_x, b0_y = xy(5.5, 1.0)
    add_box("Bank0Overlay", (b0_x, b0_y, 0.038), (6.8, 3.0, 0.02), m_verm_zone)
    for name, loc, sc in [
        ("B0_N", (b0_x, b0_y + 1.5, 0.055), (6.9, 0.18, 0.05)),
        ("B0_S", (b0_x, b0_y - 1.5, 0.055), (6.9, 0.18, 0.05)),
        ("B0_W", (b0_x - 3.4, b0_y, 0.055), (0.18, 3.0, 0.05)),
        ("B0_E", (b0_x + 3.4, b0_y, 0.055), (0.18, 3.0, 0.05)),
    ]:
        add_box(name, loc, sc, m_verm_station)

    # Healthy Bank 1 (same-side backup 0->1, x in [9.5..15.5], y in [0..2])
    b1_x, b1_y = xy(12.5, 1.0)
    add_box("Bank1Overlay", (b1_x, b1_y, 0.036), (6.4, 3.0, 0.02), m_blue_zone)
    # Dashed blue border segments around Bank 1
    for i in range(-3, 4):
        if i % 2 == 0:
            add_box(f"B1_N_{i}", (b1_x + i * 0.9, b1_y + 1.5, 0.05), (0.65, 0.15, 0.045), m_blue_edge)
            add_box(f"B1_S_{i}", (b1_x + i * 0.9, b1_y - 1.5, 0.05), (0.65, 0.15, 0.045), m_blue_edge)

    # Build racks & workstations cleanly from exact geometry (merge racks by contiguous 2x12 columns for crispness)
    rack_cells = {(c["x"], c["y"]): c["zone"] for c in GEOM["cells"] if c["kind"] == "rack"}
    station_cells = [c for c in GEOM["cells"] if c["kind"] == "station"]

    # Render storage pods as crisp low-profile multi-tier shelving blocks (grouped nicely per pod cell)
    # Use slight gap so individual pod footprint is clean and architectural
    for (gx, gy), z_id in sorted(rack_cells.items()):
        px, py = xy(gx, gy)
        # Base shelf chassis
        add_box(f"Rack_{gx}_{gy}", (px, py, 0.68), (0.84, 0.84, 1.32), m_pod_box if (gx + gy) % 2 == 0 else m_pod_accent, bevel=0.04)
        # Clean darker cap frame line on top for crisp visual rhythm
        add_box(f"RackCap_{gx}_{gy}", (px, py, 1.36), (0.86, 0.86, 0.06), m_rack_frame)

    # Render 12 workstations across 6 banks (bank 0 in vermilion, bank 1 backup in navy, others in blue)
    for c in station_cells:
        gx, gy, nid = c["x"], c["y"], c["node"]
        px, py = xy(gx, gy)
        if nid == 7:  # Bank 0 (slow faulted bank)
            smat = m_verm_station
            h_desk = 0.85
        elif nid == 8:  # Bank 1 (same-side backup 0->1)
            smat = m_navy_station
            h_desk = 0.72
        else:
            smat = m_healthy_station
            h_desk = 0.72
        # Workstation desk / console + operator bay plinth
        add_box(f"Station_{gx}_{gy}", (px, py, h_desk / 2.0), (0.92, 0.86, h_desk), smat, bevel=0.05)
        add_box(f"StationScreen_{gx}_{gy}", (px, py + (0.28 if gy == 0 else -0.28), h_desk + 0.18), (0.55, 0.10, 0.32), m_amr_body)

    # Place stylized AMRs (flat circular/rounded dark chassis + colored cargo pod top)
    # 1. Dense queue backing up from degraded Bank 0 into the front apron & adjacent vertical aisle
    fault_queue_coords = [
        (4, 1), (4, 2), (4, 3), (5, 2), (6, 2), (7, 1), (7, 2), (7, 3),
        (3, 2), (3, 3), (2, 3), (8, 3), (4, 4), (4, 5), (4, 6), (7, 4), (7, 5),
        (9, 2), (9, 3), (2, 4), (2, 5), (2, 6),
    ]
    # 2. Active pickers inside Zone 0 & healthy aisles
    pick_amr_coords = [
        (4, 9), (4, 12), (7, 8), (7, 11), (7, 14),
        (11, 6), (11, 10), (14, 8), (14, 13), (18, 7), (21, 11),
        (4, 21), (7, 24), (11, 20), (14, 25), (18, 22), (21, 26),
    ]
    # 3. Healthy-bank bound loaded AMRs & backup-bank (Bank 1) flows
    healthy_amr_coords = [
        (11, 1), (11, 2), (14, 1), (14, 2), (12, 3), (15, 3),
        (18, 1), (18, 2), (21, 1), (21, 2), (19, 3),
        (10, 16), (13, 16), (16, 16), (20, 16), (6, 17), (12, 17), (17, 17),
        (4, 31), (7, 32), (11, 32), (14, 31), (18, 32), (21, 31),
    ]
    # 4. Parked/idle staging AMRs on flanks
    idle_amr_coords = [
        (0, 5), (0, 9), (0, 13), (0, 20), (0, 25), (1, 11), (1, 23),
        (25, 6), (25, 10), (25, 15), (25, 22), (25, 27), (24, 8), (24, 24),
    ]

    def place_amr(idx, gx, gy, top_mat, loaded=True):
        px, py = xy(gx, gy)
        # Low-profile robot chassis
        add_cylinder(f"AMR_base_{idx}", (px, py, 0.14), radius=0.34, depth=0.22, mat=m_amr_body, verts=20)
        if loaded:
            # Carried fulfillment tote/pod
            add_box(f"AMR_pod_{idx}", (px, py, 0.44), (0.52, 0.52, 0.36), top_mat, bevel=0.04)
        else:
            # Unloaded status ring
            add_cylinder(f"AMR_ring_{idx}", (px, py, 0.27), radius=0.22, depth=0.06, mat=top_mat, verts=16)

    k = 0
    for gx, gy in fault_queue_coords:
        place_amr(k, gx, gy, m_amr_top_fault, loaded=True); k += 1
    for gx, gy in pick_amr_coords:
        place_amr(k, gx, gy, m_amr_top_pick, loaded=False); k += 1
    for gx, gy in healthy_amr_coords:
        place_amr(k, gx, gy, m_amr_top_healthy, loaded=True); k += 1
    for gx, gy in idle_amr_coords:
        place_amr(k, gx, gy, m_amr_top_idle, loaded=False); k += 1

    # Soft studio sun lighting (key + fill, crisp architectural shadows)
    sun_data = bpy.data.lights.new("KeySun", type="SUN")
    sun_data.energy = 2.6
    sun_data.angle = math.radians(8.0)
    sun_obj = bpy.data.objects.new("KeySun", sun_data)
    scene.collection.objects.link(sun_obj)
    sun_obj.rotation_euler = Euler((math.radians(42), math.radians(18), math.radians(-35)), "XYZ")

    fill_data = bpy.data.lights.new("FillSun", type="SUN")
    fill_data.energy = 0.85
    fill_data.angle = math.radians(25.0)
    fill_obj = bpy.data.objects.new("FillSun", fill_data)
    scene.collection.objects.link(fill_obj)
    fill_obj.rotation_euler = Euler((math.radians(55), math.radians(-20), math.radians(140)), "XYZ")

    # Isometric orthographic camera viewing Bank 0 (top-left of 2D grid, i.e., +y in Blender) cleanly in foreground!
    cam_data = bpy.data.cameras.new("IsoCam")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = 37.5
    cam_obj = bpy.data.objects.new("IsoCam", cam_data)
    scene.collection.objects.link(cam_obj)
    # Position camera at (-28, +32, +32) looking slightly left-of-center so Bank 0 (negative x, positive y) sits crisp in front!
    cam_pos = Vector((-26.0, 30.0, 31.0))
    target = Vector((0.0, 0.5, 0.0))
    cam_obj.location = cam_pos
    direction = target - cam_pos
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam_obj

    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))
    scene.render.filepath = str(OUT_PNG)
    bpy.ops.render.render(write_still=True)
    print(f"[BLENDER DONE] {OUT_PNG} & {OUT_BLEND}")


if __name__ == "__main__":
    main()
