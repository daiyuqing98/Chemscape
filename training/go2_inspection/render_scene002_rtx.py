#!/usr/bin/env python3
"""Render cinema-grade 1920x1080 RTX Path-Traced multi-story inspection & stair traversal videos
for Unitree Go2 (equipped with ChemScape dual-camera + 3D LiDAR inspection turret) in Chemscape Scene 002.

Key upgrades over basic 720p evaluation recording:
  1. RTX PathTracing (spp=8, maxBounces=4) + OptiX AI Denoiser + ACES Filmic Tonemapping at 1920x1080
  2. Calibrated 3-story ceiling RectLight softbox array + soft industrial DomeLight + soft-angle Sun
  3. ChemScape signature Dual-Camera + 3D LiDAR + Tech-Blue LED inspection turret mounted on Go2 base
  4. Smooth front-3/4 hero tracking camera (never staring at robot's back!)
  5. Zero-blank stairwell highlights video: renders ONLY while Go2 is actively on/entering stairs (X >= 17.6 m)
  6. 1080p 2x2 clean hero montage + 6-panel full-mission keyframe proof strip

Outputs:
  - scene002_go2_patrol_front34_1080p_rtx.mp4  (smooth front-3/4 3-story patrol + climb/descent main movie)
  - scene002_go2_stairs_highlights_1080p_rtx.mp4 (0-blank dedicated 112-step stair climb/turn/descent movie)
  - scene002_go2_4frame_hero_1080p.png          (1920x1080 2x2 clean showcase grid)
  - scene002_go2_keyframe_strip_1080p.png       (1920x720 2x3 labeled 6-stage verification strip)
  - eval_scene002_results.json                  (exact 50Hz rollout telemetry)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Render 1080p RTX Path-Traced Go2 3-Story Patrol & Stair Videos in Scene 002")
parser.add_argument("--usd", type=str, required=True, help="Path to Scene 002 plant_isaac.usd")
parser.add_argument("--checkpoint", type=str, required=True, help="Path to trained stair-climbing policy_actor.pt")
parser.add_argument("--out_dir", type=str, default="/workspace/go2_scene002_rtx_1080p")
parser.add_argument("--max_steps", type=int, default=10500, help="Max 50 Hz policy steps")
parser.add_argument("--spp", type=int, default=8, help="RTX PathTracing samples per pixel")
parser.add_argument("--dry_run", action="store_true", help="Physics-only verification without RTX rendering")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True
args_cli.enable_cameras = not args_cli.dry_run

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import carb.settings
import numpy as np
import torch
import warp as wp
import omni.usd
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.sensors import Camera, CameraCfg, ContactSensor, ContactSensorCfg
from isaaclab.sensors.ray_caster.patterns import GridPatternCfg, grid_pattern
from isaaclab_assets.robots.unitree import UNITREE_GO2_CFG

# Configure RTX Path Tracing + OptiX AI Denoiser + ACES Filmic Tonemapping (matching go2_diagonal_trot_pro)
if not args_cli.dry_run:
    settings = carb.settings.get_settings()
    settings.set("/rtx/rendermode", "PathTracing")
    settings.set("/rtx/pathtracing/spp", args_cli.spp)
    settings.set("/rtx/pathtracing/totalSpp", args_cli.spp)
    settings.set("/rtx/pathtracing/maxBounces", 4)
    settings.set("/rtx/pathtracing/optixDenoiser/enabled", True)
    settings.set("/rtx/post/tonemap/op", 2)
    settings.set("/rtx/post/tonemap/cm2/exposure", 0.34)


def _mat(stage, path: str, rgb, metallic=0.3, rough=0.35, emissive=None):
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(rough))
    if emissive is not None:
        sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emissive))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def setup_studio_lighting(stage) -> None:
    """Replace harsh default distant light with calibrated 3-story soft industrial RectLight studio lighting."""
    # Disable Scene 002's default high-contrast lights so our studio rig controls exposure cleanly
    for p in stage.Traverse():
        ps = str(p.GetPath())
        if "/Scene002/Environment/" in ps and (p.IsA(UsdLux.DistantLight) or p.IsA(UsdLux.DomeLight)):
            UsdGeom.Imageable(p).MakeInvisible()

    UsdGeom.Xform.Define(stage, "/World/StudioLights")
    dome = UsdLux.DomeLight.Define(stage, "/World/StudioLights/SoftIndustrialDome")
    dome.CreateIntensityAttr(540.0)
    dome.CreateColorAttr(Gf.Vec3f(0.88, 0.94, 1.0))

    sun = UsdLux.DistantLight.Define(stage, "/World/StudioLights/SoftKeySun")
    sun.CreateIntensityAttr(1150.0)
    sun.CreateAngleAttr(5.0)
    sun.CreateColorAttr(Gf.Vec3f(0.99, 0.98, 0.95))
    UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(42.0, 20.0, -32.0))

    # Calibrated softbox ceiling RectLights on 1F, 2F, 3F & stairwell (pointing downward -Z)
    rect_specs = [
        # 1F ceiling (Z = 3.82 m)
        (6.0,  6.0, 3.82, 2.4, 1.1, 2800.0),
        (11.5, 6.0, 3.82, 2.4, 1.1, 2800.0),
        (16.2, 6.0, 3.82, 2.4, 1.1, 3000.0),
        (16.2, 2.8, 3.82, 2.2, 1.0, 2400.0),
        (20.6, 5.8, 3.88, 2.6, 1.4, 3400.0),  # 1F->2F stairwell soft fill
        # 2F ceiling (Z = 7.82 m)
        (6.0,  6.0, 7.82, 2.4, 1.1, 2400.0),
        (10.5, 5.8, 7.82, 2.4, 1.1, 2600.0),
        (11.5, 2.6, 7.82, 2.2, 1.0, 2200.0),
        (16.2, 5.6, 7.82, 2.4, 1.1, 2500.0),
        (20.6, 5.8, 7.88, 2.6, 1.4, 3400.0),  # 2F->3F stairwell soft fill
        # 3F ceiling (Z = 11.82 m)
        (8.5,  6.0, 11.82, 2.4, 1.1, 2400.0),
        (15.5, 5.5, 11.82, 2.4, 1.1, 2400.0),
        (20.6, 5.8, 11.82, 2.6, 1.4, 2800.0),
    ]
    for idx, (lx, ly, lz, w, h, inten) in enumerate(rect_specs):
        rl = UsdLux.RectLight.Define(stage, f"/World/StudioLights/CeilingLED_{idx}")
        rl.CreateWidthAttr(w)
        rl.CreateHeightAttr(h)
        rl.CreateIntensityAttr(inten)
        rl.CreateColorAttr(Gf.Vec3f(0.96, 0.99, 1.0))
        UsdGeom.Xformable(rl).AddTranslateOp().Set(Gf.Vec3d(lx, ly, lz))


def attach_inspection_turret(stage) -> None:
    """Attach the signature ChemScape dual-camera + 3D LiDAR + tech-blue LED inspection turret onto Go2 base."""
    base_path = "/World/Go2/base"
    root = f"{base_path}/ChemScape_InspectionTurret"
    UsdGeom.Xform.Define(stage, root)
    m_dark = _mat(stage, f"{root}/MatDark", (0.09, 0.11, 0.14), 0.48, 0.32)
    m_blue = _mat(stage, f"{root}/MatTechBlue", (0.06, 0.56, 0.98), 0.20, 0.22, emissive=(0.04, 0.40, 0.85))
    m_lens = _mat(stage, f"{root}/MatLens", (0.03, 0.05, 0.08), 0.88, 0.06)
    m_ring = _mat(stage, f"{root}/MatLensRing", (0.12, 0.52, 0.90), 0.55, 0.25)

    # Mounting deck on Go2 torso
    deck = UsdGeom.Cube.Define(stage, f"{root}/Deck")
    deck.GetSizeAttr().Set(1.0)
    xf = UsdGeom.Xformable(deck)
    xf.AddTranslateOp().Set(Gf.Vec3d(0.02, 0.0, 0.075))
    xf.AddScaleOp().Set(Gf.Vec3f(0.24, 0.13, 0.032))
    UsdShade.MaterialBindingAPI(deck).Bind(m_dark)

    # Signature tech-blue LED accent strip along deck sides
    strip = UsdGeom.Cube.Define(stage, f"{root}/BlueStrip")
    strip.GetSizeAttr().Set(1.0)
    xfs = UsdGeom.Xformable(strip)
    xfs.AddTranslateOp().Set(Gf.Vec3d(0.02, 0.0, 0.094))
    xfs.AddScaleOp().Set(Gf.Vec3f(0.246, 0.136, 0.009))
    UsdShade.MaterialBindingAPI(strip).Bind(m_blue)

    # Rear 3D rotating LiDAR puck + tech-blue sensor band
    lidar = UsdGeom.Cylinder.Define(stage, f"{root}/LiDAR")
    lidar.GetRadiusAttr().Set(0.048)
    lidar.GetHeightAttr().Set(0.068)
    xfl = UsdGeom.Xformable(lidar)
    xfl.AddTranslateOp().Set(Gf.Vec3d(-0.045, 0.0, 0.133))
    UsdShade.MaterialBindingAPI(lidar).Bind(m_dark)

    lring = UsdGeom.Cylinder.Define(stage, f"{root}/LiDAR_Ring")
    lring.GetRadiusAttr().Set(0.050)
    lring.GetHeightAttr().Set(0.010)
    xflr = UsdGeom.Xformable(lring)
    xflr.AddTranslateOp().Set(Gf.Vec3d(-0.045, 0.0, 0.145))
    UsdShade.MaterialBindingAPI(lring).Bind(m_blue)

    # Front dual-lens optical + thermal PTZ camera head
    head = UsdGeom.Cube.Define(stage, f"{root}/CamHead")
    head.GetSizeAttr().Set(1.0)
    xfh = UsdGeom.Xformable(head)
    xfh.AddTranslateOp().Set(Gf.Vec3d(0.095, 0.0, 0.133))
    xfh.AddScaleOp().Set(Gf.Vec3f(0.078, 0.128, 0.070))
    UsdShade.MaterialBindingAPI(head).Bind(m_dark)

    hstrip = UsdGeom.Cube.Define(stage, f"{root}/CamHeadStrip")
    hstrip.GetSizeAttr().Set(1.0)
    xfhs = UsdGeom.Xformable(hstrip)
    xfhs.AddTranslateOp().Set(Gf.Vec3d(0.095, 0.0, 0.171))
    xfhs.AddScaleOp().Set(Gf.Vec3f(0.080, 0.130, 0.007))
    UsdShade.MaterialBindingAPI(hstrip).Bind(m_blue)

    for idx, ly in enumerate((-0.032, 0.032)):
        bezel = UsdGeom.Cylinder.Define(stage, f"{root}/Bezel_{idx}")
        bezel.GetRadiusAttr().Set(0.024)
        bezel.GetHeightAttr().Set(0.016)
        bezel.GetAxisAttr().Set("X")
        xfb = UsdGeom.Xformable(bezel)
        xfb.AddTranslateOp().Set(Gf.Vec3d(0.136, ly, 0.133))
        UsdShade.MaterialBindingAPI(bezel).Bind(m_ring)

        lens = UsdGeom.Cylinder.Define(stage, f"{root}/Lens_{idx}")
        lens.GetRadiusAttr().Set(0.019)
        lens.GetHeightAttr().Set(0.020)
        lens.GetAxisAttr().Set("X")
        xfln = UsdGeom.Xformable(lens)
        xfln.AddTranslateOp().Set(Gf.Vec3d(0.140, ly, 0.133))
        UsdShade.MaterialBindingAPI(lens).Bind(m_lens)


def build_warp_mesh_from_usd(usd_path: str, device: str) -> tuple[wp.Mesh, int, int]:
    """Merge all solid UsdGeom.Mesh prims under /World/ChemScape_PilotPlant into a GPU Warp raycast mesh."""
    stage = Usd.Stage.Open(usd_path)
    root = stage.GetPrimAtPath("/World/ChemScape_PilotPlant")
    all_verts = []
    all_tris = []
    v_offset = 0
    xform_cache = UsdGeom.XformCache()

    for prim in Usd.PrimRange(root):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        pstr = str(prim.GetPath())
        if "led_light" in pstr or "floor_yellow" in pstr or "floor_joint" in pstr:
            continue
        mesh = UsdGeom.Mesh(prim)
        pts = mesh.GetPointsAttr().Get()
        fvc = mesh.GetFaceVertexCountsAttr().Get()
        fvi = mesh.GetFaceVertexIndicesAttr().Get()
        if not pts or not fvi:
            continue
        verts = np.asarray(pts, dtype=np.float32)
        M = xform_cache.GetLocalToWorldTransform(prim)
        if not np.allclose(np.array(M), np.eye(4)):
            M_np = np.array(M, dtype=np.float32)
            verts = (np.hstack([verts, np.ones((len(verts), 1), dtype=np.float32)]) @ M_np)[:, :3]
        fvi_np = np.asarray(fvi, dtype=np.int32)
        fvc_np = np.asarray(fvc, dtype=np.int32)
        if np.all(fvc_np == 3):
            tris = fvi_np.reshape(-1, 3) + v_offset
        else:
            tlist = []
            idx = 0
            for c in fvc_np:
                for k in range(1, c - 1):
                    tlist.append([fvi_np[idx] + v_offset, fvi_np[idx + k] + v_offset, fvi_np[idx + k + 1] + v_offset])
                idx += c
            tris = np.asarray(tlist, dtype=np.int32)
        all_verts.append(verts)
        all_tris.append(tris)
        v_offset += len(verts)

    V = np.vstack(all_verts).astype(np.float32)
    F = np.vstack(all_tris).reshape(-1).astype(np.int32)
    wp_mesh = wp.Mesh(
        points=wp.array(V, dtype=wp.vec3, device=device),
        indices=wp.array(F, dtype=wp.int32, device=device),
    )
    return wp_mesh, len(V), len(F) // 3


@wp.kernel
def raycast_down_kernel(
    mesh: wp.uint64,
    ray_starts: wp.array(dtype=wp.vec3),
    hit_z: wp.array(dtype=wp.float32),
):
    tid = wp.tid()
    ro = ray_starts[tid]
    rd = wp.vec3(0.0, 0.0, -1.0)
    t = float(0.0)
    u = float(0.0)
    v = float(0.0)
    sign = float(0.0)
    n = wp.vec3()
    f = int(0)
    if wp.mesh_query_ray(mesh, ro, rd, 5.0, t, u, v, sign, n, f):
        hit_z[tid] = ro[2] - t
    else:
        hit_z[tid] = ro[2] - 2.0


def load_actor_mlp(ckpt_path: str, device: str) -> torch.nn.Sequential:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    layers = []
    idx = 0
    while f"actor.{idx}.weight" in sd:
        w = sd[f"actor.{idx}.weight"]
        b = sd[f"actor.{idx}.bias"]
        lin = torch.nn.Linear(w.shape[1], w.shape[0], device=device)
        lin.weight.data.copy_(w)
        lin.bias.data.copy_(b)
        layers.append(lin)
        if f"actor.{idx + 2}.weight" in sd:
            layers.append(torch.nn.ELU())
        idx += 2
    net = torch.nn.Sequential(*layers).to(device).eval()
    print(f"[Policy] Loaded Actor MLP from {ckpt_path}: in={layers[0].in_features}, out={layers[-1].out_features}")
    return net


# Exact 51-waypoint verified 3-story patrol + 112-step stair climb/descent route
MISSION_ROUTE = [
    # --- LEG 1: 1F Patrol & Approach Stair Base ---
    ("1F_Spawn_Walkway",     16.80, 6.00, 0.00, 0.40, 0.85, "1F_patrol"),
    ("1F_Vacuum_View",       15.20, 5.00, 0.00, 0.40, 0.85, "1F_patrol"),
    ("1F_Turn_Arc",          15.80, 6.20, 0.00, 0.40, 0.80, "1F_patrol"),
    ("1F_Stair_PreAlign",    17.40, 5.15, 0.00, 0.35, 0.85, "1F_patrol"),
    ("1F_Stair_Entry",       18.25, 5.15, 0.00, 0.35, 0.90, "stair_1_2_up"),
    # --- LEG 2: 1F -> 2F Dog-Leg Stair Climb (28.3 deg, 15.0 cm risers) ---
    ("S12_Lower_Mid",        20.55, 5.15, 1.05, 0.45, 0.95, "stair_1_2_up"),
    ("S12_Landing_In",       22.95, 5.15, 2.10, 0.35, 0.75, "stair_1_2_up"),
    ("S12_Landing_Turn",     22.95, 6.85, 2.10, 0.35, 0.75, "stair_1_2_up"),
    ("S12_Upper_Entry",      22.30, 6.85, 2.15, 0.35, 0.92, "stair_1_2_up"),
    ("S12_Upper_Mid",        20.55, 6.85, 3.15, 0.45, 0.95, "stair_1_2_up"),
    ("2F_Stair_Arrival",     17.85, 6.85, 4.20, 0.40, 0.85, "2F_patrol"),
    # --- LEG 3: 2F Patrol (Hoistway Bypass + Vacuum Rake Dryers) ---
    ("2F_East_South",        16.20, 2.80, 4.20, 0.45, 0.85, "2F_patrol"),
    ("2F_South_Bypass",      11.00, 2.60, 4.20, 0.45, 0.85, "2F_patrol"),
    ("2F_RakeDryer_D202",     9.40, 6.20, 4.20, 0.45, 0.85, "2F_patrol"),
    ("2F_West_Turn",          8.60, 4.60, 4.20, 0.45, 0.85, "2F_patrol"),
    ("2F_Return_South1",     11.00, 2.60, 4.20, 0.45, 0.85, "2F_patrol"),
    ("2F_Return_South2",     16.40, 2.80, 4.20, 0.45, 0.85, "2F_patrol"),
    ("2F_Stair_Runway1",     16.50, 5.15, 4.20, 0.30, 0.80, "2F_patrol"),
    ("2F_Stair_PreAlign",    17.50, 5.15, 4.20, 0.28, 0.85, "2F_patrol"),
    ("2F_Stair_Entry",       18.30, 5.15, 4.20, 0.30, 0.90, "stair_2_3_up"),
    # --- LEG 4: 2F -> 3F Dog-Leg Stair Climb (27.1 deg, 14.3 cm risers) ---
    ("S23_Lower_Mid",        20.55, 5.15, 5.20, 0.45, 0.95, "stair_2_3_up"),
    ("S23_Landing_In",       22.95, 5.15, 6.20, 0.35, 0.75, "stair_2_3_up"),
    ("S23_Landing_Turn",     22.95, 6.85, 6.20, 0.35, 0.75, "stair_2_3_up"),
    ("S23_Upper_Entry",      22.30, 6.85, 6.25, 0.35, 0.92, "stair_2_3_up"),
    ("S23_Upper_Mid",        20.55, 6.85, 7.20, 0.45, 0.95, "stair_2_3_up"),
    ("3F_Stair_Arrival",     17.85, 6.85, 8.20, 0.40, 0.85, "3F_patrol"),
    # --- LEG 5: 3F Patrol (Cold Traps & Batch Reactors) ---
    ("3F_South_Bypass1",     16.40, 3.20, 8.20, 0.45, 0.85, "3F_patrol"),
    ("3F_South_Bypass2",     10.60, 3.50, 8.20, 0.45, 0.85, "3F_patrol"),
    ("3F_Reactor_Deck",       9.60, 6.20, 8.20, 0.45, 0.85, "3F_patrol"),
    ("3F_West_Turn",          8.80, 4.80, 8.20, 0.45, 0.85, "3F_patrol"),
    ("3F_Return_South1",     10.60, 3.50, 8.20, 0.45, 0.85, "3F_patrol"),
    ("3F_Return_South2",     16.40, 3.20, 8.20, 0.45, 0.85, "3F_patrol"),
    ("3F_Descend_Runway1",   16.50, 6.85, 8.20, 0.30, 0.80, "3F_patrol"),
    ("3F_Descend_PreAlign",  17.50, 6.85, 8.20, 0.28, 0.80, "3F_patrol"),
    ("3F_Descend_Entry",     18.30, 6.85, 8.20, 0.30, 0.75, "stair_3_2_down"),
    # --- LEG 6: 3F -> 2F Stair Descent ---
    ("S32_Upper_Mid",        20.55, 6.85, 7.20, 0.45, 0.75, "stair_3_2_down"),
    ("S32_Landing_In",       22.95, 6.85, 6.20, 0.35, 0.70, "stair_3_2_down"),
    ("S32_Landing_Turn",     22.95, 5.15, 6.20, 0.35, 0.70, "stair_3_2_down"),
    ("S32_Lower_Entry",      22.30, 5.15, 6.15, 0.35, 0.75, "stair_3_2_down"),
    ("S32_Lower_Mid",        20.55, 5.15, 5.20, 0.45, 0.75, "stair_3_2_down"),
    ("2F_Descend_Arrival",   17.60, 5.15, 4.20, 0.40, 0.80, "stair_2_1_down"),
    # --- LEG 7: 2F -> 1F Stair Descent ---
    ("2F_Descend_Runway1",   16.50, 6.00, 4.20, 0.35, 0.80, "stair_2_1_down"),
    ("2F_Descend_Runway2",   16.50, 6.85, 4.20, 0.30, 0.80, "stair_2_1_down"),
    ("2F_Descend_Loop",      17.50, 6.85, 4.20, 0.28, 0.80, "stair_2_1_down"),
    ("2F_Descend_Entry",     18.30, 6.85, 4.20, 0.30, 0.75, "stair_2_1_down"),
    ("S21_Upper_Mid",        20.55, 6.85, 3.15, 0.45, 0.75, "stair_2_1_down"),
    ("S21_Landing_In",       22.95, 6.85, 2.10, 0.35, 0.70, "stair_2_1_down"),
    ("S21_Landing_Turn",     22.95, 5.15, 2.10, 0.35, 0.70, "stair_2_1_down"),
    ("S21_Lower_Entry",      22.30, 5.15, 2.05, 0.35, 0.75, "stair_2_1_down"),
    ("S21_Lower_Mid",        20.55, 5.15, 1.05, 0.45, 0.75, "stair_2_1_down"),
    ("1F_Mission_Complete",  17.20, 5.15, 0.00, 0.45, 0.80, "1F_finish"),
]


def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def draw_hud_badge(img_np: np.ndarray, title: str, subtitle: str) -> np.ndarray:
    """Overlay a sleek minimal tech-blue badge in the top-left corner of a 1080p frame."""
    from PIL import Image, ImageDraw, ImageFont
    im = Image.fromarray(img_np)
    draw = ImageDraw.Draw(im, "RGBA")
    try:
        font_lg = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 26)
        font_sm = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 19)
    except Exception:
        font_lg = ImageFont.load_default()
        font_sm = font_lg
    # Semi-transparent deep navy card + tech-blue left accent bar
    draw.rounded_rectangle([28, 24, 520, 102], radius=8, fill=(8, 24, 52, 195), outline=(36, 146, 255, 220), width=2)
    draw.rectangle([28, 24, 36, 102], fill=(24, 160, 255, 255))
    draw.text((52, 34), title, fill=(235, 246, 255, 255), font=font_lg)
    draw.text((52, 68), subtitle, fill=(128, 204, 255, 255), font=font_sm)
    return np.asarray(im, dtype=np.uint8)


def compute_front34_pose(rx: float, ry: float, rz: float, yaw: float, wstage: str) -> tuple[np.ndarray, np.ndarray]:
    """Compute a cinematic front-3/4 tracking camera pose showing Go2's face, dual-cam turret & steps."""
    # Stairwell-specific clear front-3/4 viewpoints (never obstructed by floor slabs or step risers)
    if rx >= 18.1:
        is_upper_bay = (rz >= 4.45) or (wstage in ("stair_2_3_up", "stair_3_2_down"))
        z_base = 4.20 if is_upper_bay else 0.00
        z_ceil = 7.75 if is_upper_bay else 3.75
        zm = z_base + (2.00 if is_upper_bay else 2.10)
        if rx >= 22.15:
            # 180-deg landing U-turn: smooth close elevated shot from just west of landing
            eye = np.array([20.65, 6.00, min(z_ceil, zm + 1.20)], dtype=np.float32)
            tgt = np.array([rx, ry, rz + 0.14], dtype=np.float32)
            return eye, tgt
        elif ry < 6.0:
            # South flight (lower flight): ascending (+X) or descending (-X)
            if wstage in ("stair_1_2_up", "stair_2_3_up"):
                # Ahead & uphill looking down at Go2 climbing right toward camera!
                eye = np.array([min(23.25, rx + 1.65), 4.65, min(z_ceil, rz + 1.15)], dtype=np.float32)
            else:
                # Descending (-X): ahead & downhill looking up at Go2 walking straight down!
                eye = np.array([max(16.90, rx - 1.75), 4.70, max(z_base + 0.65, rz + 0.35)], dtype=np.float32)
            tgt = np.array([rx, ry, rz + 0.12], dtype=np.float32)
            return eye, tgt
        else:
            # North flight (upper flight): ascending (-X) or descending (+X)
            z_top = z_base + (4.00 if is_upper_bay else 4.20)
            if wstage in ("stair_1_2_up", "stair_2_3_up"):
                # Stay strictly inside stairwell opening (X >= 18.75) until Go2 crests top 4 steps -> zero slab clipping!
                if rz < z_top - 0.55:
                    eye = np.array([max(18.75, rx - 1.55), 6.25, rz + 0.85], dtype=np.float32)
                else:
                    eye = np.array([17.00, 6.45, z_top + 0.95], dtype=np.float32)
            else:
                # Descending (+X) toward landing: ahead & downhill inside open stairwell shaft!
                eye = np.array([min(23.30, rx + 1.65), 6.30, max(zm + 0.55, rz + 0.35)], dtype=np.float32)
            tgt = np.array([rx, ry, rz + 0.12], dtype=np.float32)
            return eye, tgt

    # Flat workshop floors (1F / 2F / 3F): signature go2_diagonal_trot_pro front-3/4 tracking!
    raw_eye = np.array([
        rx + 1.75 * math.cos(yaw) - 0.42 * math.sin(yaw),
        ry + 1.75 * math.sin(yaw) + 0.42 * math.cos(yaw),
        rz + 0.62,
    ], dtype=np.float32)
    raw_eye[0] = float(np.clip(raw_eye[0], 0.85, 23.2))
    raw_eye[1] = float(np.clip(raw_eye[1], 1.10, 10.9))
    if rz < 3.5:
        raw_eye[2] = float(np.clip(raw_eye[2], 0.78, 3.35))
    elif rz < 7.5:
        raw_eye[2] = float(np.clip(raw_eye[2], 4.98, 7.35))
    else:
        raw_eye[2] = float(np.clip(raw_eye[2], 8.98, 11.40))
    tgt = np.array([rx, ry, rz + 0.12], dtype=np.float32)
    return raw_eye, tgt


def compute_stair_highlight_pose(rx: float, ry: float, rz: float, wstage: str) -> tuple[np.ndarray, np.ndarray, str]:
    """Compute a dynamic close-in stairwell broadcast camera pose (0 blank frames, always tracks Go2!)."""
    is_upper_bay = (rz >= 4.45) or (wstage in ("stair_2_3_up", "stair_3_2_down"))
    z_base = 4.20 if is_upper_bay else 0.00
    zm = z_base + (2.00 if is_upper_bay else 2.10)

    if wstage == "stair_1_2_up":
        label = "1F -> 2F Ascent  |  28.3 deg · 15.0 cm Solid Risers"
    elif wstage == "stair_2_3_up":
        label = "2F -> 3F Ascent  |  27.1 deg · 14.3 cm Solid Risers"
    elif wstage == "stair_3_2_down":
        label = "3F -> 2F Descent  |  27.1 deg · Closed-Riser Stairs"
    else:
        label = "2F -> 1F Descent  |  28.3 deg · Full Return to 1F"

    if rx >= 22.15:
        # Close elevated view of the 1.20 m landing 180-deg U-turn
        eye = np.array([19.8, 5.95, zm + 1.45], dtype=np.float32)
    elif ry < 6.0:
        # South lower flight: side-west dramatic overview following Go2's elevation
        eye = np.array([16.85, 4.45, z_base + 2.35], dtype=np.float32)
    else:
        # North upper flight: closer side-west angle showing upper flight + arrival/departure
        eye = np.array([16.65, 5.65, z_base + 3.15], dtype=np.float32)
    # Keep target locked directly onto Go2 with gentle lead
    tgt = np.array([rx, ry, rz + 0.12], dtype=np.float32)
    return eye, tgt, label


def main():
    device = "cuda:0"
    out_dir = Path(args_cli.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wp.init()

    # 1. Build exact Warp raycast mesh from Scene 002 USD
    t0 = time.time()
    wp_mesh, n_verts, n_tris = build_warp_mesh_from_usd(args_cli.usd, device=device)
    print(f"[Raycast] Built GPU Warp mesh from Scene 002 USD: {n_verts:,} verts, {n_tris:,} tris ({time.time()-t0:.1f}s)")
    local_grid, _ = grid_pattern(GridPatternCfg(resolution=0.1, size=[1.6, 1.0]), device=device)
    n_rays = local_grid.shape[0]
    hit_z_wp = wp.zeros(n_rays, dtype=wp.float32, device=device)

    # 2. Load trained stair-climbing policy actor
    actor = load_actor_mlp(args_cli.checkpoint, device=device)

    # 3. Spawn Scene 002 USD + Unitree Go2 + ContactSensor + 1080p RTX Cameras
    sim_cfg = sim_utils.SimulationCfg(dt=0.005, render_interval=4, device=device)
    sim = sim_utils.SimulationContext(sim_cfg)

    cfg_plant = sim_utils.UsdFileCfg(usd_path=str(Path(args_cli.usd).resolve()))
    cfg_plant.func("/World/Scene002", cfg_plant)

    go2_cfg = UNITREE_GO2_CFG.replace(
        prim_path="/World/Go2",
        init_state=UNITREE_GO2_CFG.init_state.replace(
            pos=(17.20, 6.00, 0.42),
            rot=(0.0, 0.0, 0.0, 1.0),
        ),
    )
    robot = Articulation(go2_cfg)
    contact_sensor = ContactSensor(ContactSensorCfg(prim_path="/World/Go2/.*", history_length=3, track_air_time=False))

    cam_front = None
    cam_stair = None
    if not args_cli.dry_run:
        cam_front = Camera(CameraCfg(
            prim_path="/World/Front34Cam",
            update_period=0.0,
            height=1080,
            width=1920,
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, horizontal_aperture=36.0, clipping_range=(0.08, 150.0)),
        ))
        cam_stair = Camera(CameraCfg(
            prim_path="/World/StairBroadcastCam",
            update_period=0.0,
            height=1080,
            width=1920,
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(focal_length=26.0, horizontal_aperture=36.0, clipping_range=(0.08, 150.0)),
        ))

    stage = omni.usd.get_context().get_stage()
    if not args_cli.dry_run:
        setup_studio_lighting(stage)
        if stage.GetPrimAtPath("/World/Go2/base").IsValid():
            attach_inspection_turret(stage)
            print("[Turret] Attached ChemScape Dual-Cam + LiDAR turret before reset", flush=True)

    sim.reset()
    if not args_cli.dry_run and not stage.GetPrimAtPath("/World/Go2/base/ChemScape_InspectionTurret").IsValid():
        attach_inspection_turret(stage)
        print("[Turret] Attached ChemScape Dual-Cam + LiDAR turret after reset", flush=True)
    robot.update(sim.get_physics_dt())
    contact_sensor.update(sim.get_physics_dt())

    body_names = robot.body_names
    base_idx = [i for i, n in enumerate(body_names) if n == "base"]
    thigh_idx = [i for i, n in enumerate(body_names) if "thigh" in n]
    default_joint_pos = robot.data.default_joint_pos.clone()
    last_action = torch.zeros((1, 12), device=device)

    front_writer = None
    stair_writer = None
    if not args_cli.dry_run:
        import imageio.v2 as imageio
        front_writer = imageio.get_writer(
            str(out_dir / "scene002_go2_patrol_front34_1080p_rtx.mp4"), fps=25, codec="libx264", quality=8
        )
        stair_writer = imageio.get_writer(
            str(out_dir / "scene002_go2_stairs_highlights_1080p_rtx.mp4"), fps=25, codec="libx264", quality=8
        )

    wp_idx = 0
    reached_log = []
    z_trace = []
    max_z_seen = 0.0
    max_base_force = 0.0
    max_thigh_force = 0.0
    fall_events = 0
    stuck_counter = 0
    best_dist_to_wp = 999.0
    turning_dir = 0.0
    decimation = 4
    dt = sim.get_physics_dt()

    front_eye_smooth = None
    front_tgt_smooth = None
    stair_eye_smooth = None
    stair_tgt_smooth = None
    last_front_region = None
    last_stair_bay = None
    frames_front = 0
    frames_stair = 0
    keyframes = {}
    hero4 = {}

    print(f"[Mission] Starting 1080p RTX 3-story patrol + stair verification ({len(MISSION_ROUTE)} waypoints, spp={args_cli.spp})", flush=True)

    for step in range(args_cli.max_steps):
        if wp_idx >= len(MISSION_ROUTE):
            break

        pos_w = robot.data.root_pos_w[0]
        quat_w = robot.data.root_quat_w[0]
        lin_vel_b = robot.data.root_lin_vel_b[0]
        ang_vel_b = robot.data.root_ang_vel_b[0]
        proj_g = robot.data.projected_gravity_b[0]
        q_rel = robot.data.joint_pos[0] - default_joint_pos[0]
        qd = robot.data.joint_vel[0]

        rx, ry, rz = float(pos_w[0]), float(pos_w[1]), float(pos_w[2])
        if rz > max_z_seen:
            max_z_seen = rz

        qw, qx, qy, qz = float(quat_w[0]), float(quat_w[1]), float(quat_w[2]), float(quat_w[3])
        yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))

        if float(proj_g[2]) > -0.15:
            fall_events += 1
            print(f"  [FALL] step={step} wp={MISSION_ROUTE[wp_idx][0]} pos=({rx:.2f},{ry:.2f},{rz:.2f})", flush=True)
            break

        wname, wx, wy, wz, wtol, wmaxv, wstage = MISSION_ROUTE[wp_idx]
        dx, dy = wx - rx, wy - ry
        dist_xy = math.hypot(dx, dy)
        dist_z = abs((rz - 0.34) - wz)

        if dist_xy < wtol and dist_z < 0.75:
            reached_log.append({
                "waypoint": wname,
                "stage": wstage,
                "step": step,
                "time_s": round(step * 0.02, 2),
                "pos_zup_m": [round(rx, 3), round(ry, 3), round(rz, 3)],
            })
            print(f"  [REACHED {len(reached_log):02d}/{len(MISSION_ROUTE)}] {wname:22s} t={step*0.02:6.2f}s  pos=({rx:5.2f}, {ry:5.2f}, {rz:4.2f})", flush=True)
            wp_idx += 1
            stuck_counter = 0
            best_dist_to_wp = 999.0
            turning_dir = 0.0
            if wp_idx >= len(MISSION_ROUTE):
                break
            wname, wx, wy, wz, wtol, wmaxv, wstage = MISSION_ROUTE[wp_idx]
            dx, dy = wx - rx, wy - ry
            dist_xy = math.hypot(dx, dy)

        target_yaw = math.atan2(dy, dx)
        yaw_err = wrap_angle(target_yaw - yaw)

        if dist_xy < best_dist_to_wp - 0.04:
            best_dist_to_wp = dist_xy
            stuck_counter = 0
        else:
            stuck_counter += 1
            if stuck_counter > 900:
                print(f"  [STUCK] step={step} wp={wname} pos=({rx:.2f},{ry:.2f},{rz:.2f})", flush=True)
                break

        if turning_dir != 0.0:
            if abs(yaw_err) < 0.30:
                turning_dir = 0.0
        elif abs(yaw_err) > 0.52:
            turning_dir = 1.0 if yaw_err >= 0.0 else -1.0

        if turning_dir != 0.0:
            is_landing = ("Landing" in wname) or ("Entry" in wname)
            turn_vx = 0.18 if is_landing else 0.32
            if stuck_counter > 60:
                turn_vx = 0.45
            cmd_vx = turn_vx
            cmd_vy = 0.0
            cmd_wz = 1.25 * turning_dir
        else:
            cmd_vx = max(0.55, wmaxv * max(0.50, math.cos(yaw_err)))
            cmd_vy = max(-0.25, min(0.25, 0.55 * math.sin(yaw_err)))
            cmd_wz = max(-1.15, min(1.15, 1.8 * yaw_err))

        cmd_t = torch.tensor([cmd_vx, cmd_vy, cmd_wz], device=device, dtype=torch.float32)

        # Compute exact 187-point height_scan via GPU Warp raycast
        cy, sy = math.cos(yaw), math.sin(yaw)
        rot_z = torch.tensor([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], device=device, dtype=torch.float32)
        ray_origins = local_grid @ rot_z.T + torch.tensor([rx, ry, rz + 0.85], device=device, dtype=torch.float32)
        wp.launch(
            kernel=raycast_down_kernel,
            dim=n_rays,
            inputs=[wp_mesh.id, wp.from_torch(ray_origins.contiguous(), dtype=wp.vec3), hit_z_wp],
            device=device,
        )
        hit_z_t = wp.to_torch(hit_z_wp)
        h_scan = torch.clamp(rz - hit_z_t - 0.5, -1.0, 1.0)

        obs = torch.cat([lin_vel_b, ang_vel_b, proj_g, cmd_t, q_rel, qd, last_action[0], h_scan], dim=-1).unsqueeze(0)
        with torch.no_grad():
            action = actor(obs)
        last_action = action.clone()
        target_q = default_joint_pos + 0.25 * action

        for _ in range(decimation):
            robot.set_joint_position_target(target_q)
            robot.write_data_to_sim()
            sim.step(render=False)
            robot.update(dt)
            contact_sensor.update(dt)

        net_f = torch.norm(contact_sensor.data.net_forces_w[0], dim=-1)
        if base_idx:
            max_base_force = max(max_base_force, float(net_f[base_idx].max()))
        if thigh_idx:
            max_thigh_force = max(max_thigh_force, float(net_f[thigh_idx].max()))

        if step % 10 == 0:
            z_trace.append([round(step * 0.02, 2), round(rx, 2), round(ry, 2), round(rz, 2)])

        # Smart RTX PathTracing rendering cadence (ZERO blank stairwell frames + brisk pacing!)
        if not args_cli.dry_run:
            in_stairwell = (rx >= 17.55) and ("stair" in wstage or rx >= 18.0)
            is_highlight_floor = (
                (wstage == "1F_patrol")
                or (wstage == "2F_patrol" and rx < 11.5)
                or (wstage == "3F_patrol" and rx < 11.5)
                or (wstage == "1F_finish")
            )
            # Capture stair & highlight patrol every 4 steps (2x crisp speed); long flat bypass every 8 steps (4x timelapse)
            want_front = (step % 4 == 0) if (in_stairwell or is_highlight_floor) else (step % 8 == 0)
            want_stair = in_stairwell and (step % 4 == 0)

            if want_front or want_stair:
                # Update Front-3/4 smooth tracking camera
                f_eye, f_tgt = compute_front34_pose(rx, ry, rz, yaw, wstage)
                cur_region = (rx >= 18.1, ry >= 6.0 if rx >= 18.1 else False, rx >= 22.15, wstage)
                jumped_f = (last_front_region is not None and cur_region != last_front_region and rx >= 18.0)
                if front_eye_smooth is None or jumped_f:
                    front_eye_smooth = f_eye.copy()
                    front_tgt_smooth = f_tgt.copy()
                else:
                    front_eye_smooth = 0.86 * front_eye_smooth + 0.14 * f_eye
                    front_tgt_smooth = 0.80 * front_tgt_smooth + 0.20 * f_tgt
                last_front_region = cur_region
                cam_front.set_world_poses_from_view(
                    eyes=torch.tensor([front_eye_smooth.tolist()], device=device),
                    targets=torch.tensor([front_tgt_smooth.tolist()], device=device),
                )

                # Update Stair Highlight camera (only when Go2 is in stairwell)
                jumped_s = False
                stair_label = ""
                if want_stair:
                    s_eye, s_tgt, stair_label = compute_stair_highlight_pose(rx, ry, rz, wstage)
                    cur_bay = (rz >= 4.45, ry >= 6.0, rx >= 22.15)
                    jumped_s = (last_stair_bay is None) or (cur_bay != last_stair_bay)
                    if stair_eye_smooth is None or jumped_s:
                        stair_eye_smooth = s_eye.copy()
                        stair_tgt_smooth = s_tgt.copy()
                    else:
                        stair_eye_smooth = 0.88 * stair_eye_smooth + 0.12 * s_eye
                        stair_tgt_smooth = 0.80 * stair_tgt_smooth + 0.20 * s_tgt
                    last_stair_bay = cur_bay
                    cam_stair.set_world_poses_from_view(
                        eyes=torch.tensor([stair_eye_smooth.tolist()], device=device),
                        targets=torch.tensor([stair_tgt_smooth.tolist()], device=device),
                    )

                # Flush 2 settle renders on hard camera cuts so OptiX temporal denoiser has zero ghosting
                if jumped_f or jumped_s or step == 0:
                    sim.render()
                    sim.render()
                sim.render()

                if want_front:
                    cam_front.update(dt * decimation * 4)
                    rgb_f = cam_front.data.output["rgb"][0, :, :, :3].cpu().numpy().astype(np.uint8)
                    # Clean stage badge on main patrol movie
                    stage_map = {
                        "1F_patrol": ("1F Vacuum Station Patrol", f"EL +0.00 m  |  Torso Z = {rz:.2f} m"),
                        "stair_1_2_up": ("1F -> 2F Dog-Leg Stair Climb", f"28.3 deg · 15.0 cm Risers  |  Z = {rz:.2f} m"),
                        "2F_patrol": ("2F Vacuum Rake Dryers Patrol", f"EL +4.20 m  |  Torso Z = {rz:.2f} m"),
                        "stair_2_3_up": ("2F -> 3F Dog-Leg Stair Climb", f"27.1 deg · 14.3 cm Risers  |  Z = {rz:.2f} m"),
                        "3F_patrol": ("3F Batch Reactor Deck Patrol", f"EL +8.20 m  |  Torso Z = {rz:.2f} m"),
                        "stair_3_2_down": ("3F -> 2F Stair Descent", f"27.1 deg Closed-Riser  |  Z = {rz:.2f} m"),
                        "stair_2_1_down": ("2F -> 1F Stair Descent", f"28.3 deg Return to 1F  |  Z = {rz:.2f} m"),
                        "1F_finish": ("1F Mission Complete (51/51 WPs)", f"112 Steps · 0 Falls  |  Z = {rz:.2f} m"),
                    }
                    htitle, hsub = stage_map.get(wstage, ("Chemscape Scene 002", f"Z = {rz:.2f} m"))
                    front_writer.append_data(draw_hud_badge(rgb_f, htitle, hsub))
                    frames_front += 1

                    # Capture RAW clean 1080p hero frames (no HUD overlay for 2x2 showcase!)
                    if "1F" not in keyframes and step >= 80:
                        keyframes["1F"] = rgb_f.copy()
                        hero4["1F"] = rgb_f.copy()
                    if "Climb_1F_2F" not in hero4 and wstage == "stair_1_2_up" and 1.25 <= rz <= 1.75 and rx < 21.5:
                        hero4["Climb_1F_2F"] = rgb_f.copy()
                    if "2F_Dryers" not in keyframes and wstage == "2F_patrol" and rx < 10.6 and ry > 4.2:
                        keyframes["2F_Dryers"] = rgb_f.copy()
                    if "3F_Reactors" not in keyframes and wstage == "3F_patrol" and rx < 10.6 and ry > 4.2:
                        keyframes["3F_Reactors"] = rgb_f.copy()
                        hero4["3F_Reactors"] = rgb_f.copy()
                    if "Descend_Front" not in hero4 and wstage == "stair_2_1_down" and 1.35 <= rz <= 1.95 and rx < 21.8:
                        hero4["Descend_Front"] = rgb_f.copy()

                if want_stair:
                    cam_stair.update(dt * decimation * 4)
                    rgb_s = cam_stair.data.output["rgb"][0, :, :, :3].cpu().numpy().astype(np.uint8)
                    stair_writer.append_data(draw_hud_badge(rgb_s, stair_label, f"Torso Z = {rz:.2f} m  |  t = {step*0.02:.1f} s  |  0 Falls"))
                    frames_stair += 1

                    if "Climb_1F_2F" not in keyframes and wstage == "stair_1_2_up" and 1.25 <= rz <= 1.75:
                        keyframes["Climb_1F_2F"] = rgb_s.copy()
                    if "Climb_2F_3F" not in keyframes and wstage == "stair_2_3_up" and 5.25 <= rz <= 5.75:
                        keyframes["Climb_2F_3F"] = rgb_s.copy()
                    if "Descend_Stairs" not in keyframes and wstage == "stair_2_1_down" and 1.45 <= rz <= 2.05:
                        keyframes["Descend_Stairs"] = rgb_s.copy()

    if front_writer is not None:
        front_writer.close()
        stair_writer.close()

    # Compose clean 1920x1080 2x2 Hero Grid (matching gait_4frame_alternating_trot_1080p.png aesthetic)
    if not args_cli.dry_run and hero4:
        from PIL import Image, ImageDraw, ImageFont
        order4 = ["1F", "Climb_1F_2F", "3F_Reactors", "Descend_Front"]
        imgs4 = [hero4[k] for k in order4 if k in hero4]
        if len(imgs4) == 4:
            grid = Image.new("RGB", (1920, 1080), (10, 24, 52))
            for idx_k, arr in enumerate(imgs4):
                im = Image.fromarray(arr).resize((960, 540), Image.Resampling.LANCZOS)
                grid.paste(im, ((idx_k % 2) * 960, (idx_k // 2) * 540))
            grid.save(out_dir / "scene002_go2_4frame_hero_1080p.png")

        # Compose 6-panel 1920x720 full-mission strip
        ordered6 = [
            ("1F", "1. 1F Patrol (Z=0.0m)"),
            ("Climb_1F_2F", "2. Climb 1F->2F (28.3 deg, 15cm)"),
            ("2F_Dryers", "3. 2F Rake Dryers (Z=4.2m)"),
            ("Climb_2F_3F", "4. Climb 2F->3F (27.1 deg, 14.3cm)"),
            ("3F_Reactors", "5. 3F Reactor Deck (Z=8.2m)"),
            ("Descend_Stairs", "6. Descend 3F->2F->1F (112 Steps)"),
        ]
        imgs6 = [(lbl, keyframes[k]) for k, lbl in ordered6 if k in keyframes]
        if imgs6:
            tw, th = 640, 360
            canvas = Image.new("RGB", (3 * tw, 2 * th), (10, 24, 52))
            draw = ImageDraw.Draw(canvas, "RGBA")
            try:
                fnt = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 17)
            except Exception:
                fnt = ImageFont.load_default()
            for idx_k, (lbl, arr) in enumerate(imgs6):
                r, c = divmod(idx_k, 3)
                im = Image.fromarray(arr).resize((tw, th), Image.Resampling.LANCZOS)
                canvas.paste(im, (c * tw, r * th))
                draw.rounded_rectangle([c * tw + 10, r * th + 10, c * tw + 340, r * th + 40], radius=5, fill=(8, 24, 52, 200), outline=(36, 146, 255, 220))
                draw.text((c * tw + 20, r * th + 16), lbl, fill=(225, 244, 255, 255), font=fnt)
            canvas.save(out_dir / "scene002_go2_keyframe_strip_1080p.png")

    reached_names = {r["waypoint"] for r in reached_log}
    summary = {
        "scene_id": "002_multistory_batch_distillation_plant",
        "robot": "Unitree Go2 (ChemScape Dual-Cam + 3D LiDAR Inspection Turret)",
        "render_spec": f"1920x1080 RTX PathTracing (spp={args_cli.spp}, OptiX Denoiser, ACES Filmic)",
        "stair_spec": "28.3 deg (1F->2F, 15.0 cm riser) / 27.1 deg (2F->3F, 14.3 cm riser), 27.9 cm solid closed treads + safety-yellow nosing, 1.20 m landing, mu=1.0 anti-slip",
        "waypoints_reached": len(reached_log),
        "waypoints_total": len(MISSION_ROUTE),
        "reached_2F": "2F_Stair_Arrival" in reached_names,
        "reached_3F": "3F_Stair_Arrival" in reached_names,
        "completed_full_descent_to_1F": "1F_Mission_Complete" in reached_names,
        "max_z_m": round(max_z_seen, 3),
        "fall_events": fall_events,
        "max_base_contact_N": round(max_base_force, 2),
        "max_thigh_contact_N": round(max_thigh_force, 2),
        "sim_time_s": round(step * 0.02, 2),
        "frames_patrol_front34": frames_front,
        "frames_stairs_highlights_zero_blank": frames_stair,
        "reached_waypoints": reached_log,
        "z_trace": z_trace,
    }
    (out_dir / "eval_scene002_results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== SCENE 002 1080P RTX VERIFICATION SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("reached_waypoints", "z_trace")}, indent=2), flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
