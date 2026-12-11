#!/usr/bin/env python3
"""Mount physics-articulated valves onto Chemscape OpenUSD anchors & spawn Unitree G1 humanoid.

This script bridges Chemscape workshops with articulated valve manipulation (e.g. Rusty Valve):
  1. Opens `downloads/scenes/001_resin_purification_pilot/plant_isaac.usd`
  2. Reads verified humanoid standing poses from `training/configs/001_humanoid_valve_tasks.json`
  3. Mounts either:
       - Your Rusty Valve articulated USD (`--valve-usd /path/to/ball_valve_dn25.usd`), OR
       - A built-in articulated lever ball valve with `UsdPhysics.RevoluteJoint` (0-90 deg, torque damping)
     directly onto the target valve anchor (default: `V-T007`, z=+1.20 m, 0.72 m open clearance)
  4. Optionally spawns a Unitree G1 humanoid standing at the verified collision-free stance facing the valve!

Usage (Isaac Sim Python on Linux/Windows RTX):
    ~/.local/share/ov/pkg/isaac-sim-*/python.sh training/humanoid_valves/mount_rusty_valves.py \
        --target-valve V-T007 --spawn-g1
    ~/.local/share/ov/pkg/isaac-sim-*/python.sh training/humanoid_valves/mount_rusty_valves.py \
        --scene 002_multistory_batch_distillation_plant --spawn-g1
"""
import argparse
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description="Mount articulated valves & spawn Unitree G1 in Chemscape")
parser.add_argument("--scene", type=str, default="001_resin_purification_pilot",
                    help="Scene ID (001_resin_purification_pilot or 002_multistory_batch_distillation_plant)")
parser.add_argument("--usd", type=str, default=None, help="Path to plant_isaac.usd (default: downloads/scenes/<scene>/plant_isaac.usd)")
parser.add_argument("--target-valve", type=str, default=None, help="Valve tag from <scene_prefix>_humanoid_valve_tasks.json (default: first Tier-1 starter)")
parser.add_argument("--all-tier1", action="store_true", help="Mount articulated valves on all Tier-1 starter valves of the scene")
parser.add_argument("--valve-usd", type=str, default=None, help="Optional Rusty Valve articulated USD asset path")
parser.add_argument("--damping", type=float, default=2.5, help="Revolute joint damping (N*m*s/rad) for built-in lever")
parser.add_argument("--spawn-g1", action="store_true", help="Spawn official NVIDIA Isaac Sim Unitree G1 facing target valve")
parser.add_argument("--save-usd", type=str, default=None, help="Optional output path to save assembled training stage")
parser.add_argument("--headless", action="store_true", help="Run headless (e.g. just assemble & save USD)")
args = parser.parse_args()

try:
    from isaacsim import SimulationApp
except ImportError:
    from omni.isaac.kit import SimulationApp

simulation_app = SimulationApp({"headless": args.headless, "width": 1920, "height": 1080})

import omni.usd
from pxr import Gf, Sdf, UsdGeom, UsdPhysics

try:
    from isaacsim.core.utils.stage import add_reference_to_stage
    from isaacsim.storage.native import get_assets_root_path
except ImportError:
    from omni.isaac.core.utils.stage import add_reference_to_stage
    from omni.isaac.core.utils.nucleus import get_assets_root_path


def create_builtin_articulated_lever(stage, parent_path: str, pos_xyz: tuple[float, float, float], damping: float) -> str:
    """Create a physics-enabled 90-degree lever ball valve with UsdPhysicsRevoluteJoint."""
    root = f"{parent_path}_Articulated"
    xform = UsdGeom.Xform.Define(stage, root)
    xform.AddTranslateOp().Set(Gf.Vec3d(*pos_xyz))
    UsdPhysics.ArticulationRootAPI.Apply(xform.GetPrim())

    # Fixed valve body
    body_path = f"{root}/ValveBody"
    body = UsdGeom.Cylinder.Define(stage, body_path)
    body.GetRadiusAttr().Set(0.032)
    body.GetHeightAttr().Set(0.09)
    body.GetDisplayColorAttr().Set([Gf.Vec3f(0.18, 0.36, 0.68)])
    UsdPhysics.CollisionAPI.Apply(body.GetPrim())

    # Dynamic lever handle (rotates 0 -> 90 deg around +Z stem)
    handle_path = f"{root}/ValveHandle"
    handle = UsdGeom.Cube.Define(stage, handle_path)
    handle.GetSizeAttr().Set(1.0)
    handle.GetDisplayColorAttr().Set([Gf.Vec3f(0.95, 0.68, 0.12)])
    h_xf = UsdGeom.Xformable(handle)
    h_xf.AddTranslateOp().Set(Gf.Vec3d(0.075, 0.0, 0.065))
    h_xf.AddScaleOp().Set(Gf.Vec3f(0.15, 0.022, 0.018))
    UsdPhysics.RigidBodyAPI.Apply(handle.GetPrim())
    UsdPhysics.CollisionAPI.Apply(handle.GetPrim())
    mass_api = UsdPhysics.MassAPI.Apply(handle.GetPrim())
    mass_api.CreateMassAttr(0.35)

    # Revolute joint with realistic industrial turning resistance
    joint_path = f"{root}/StemRevoluteJoint"
    joint = UsdPhysics.RevoluteJoint.Define(stage, joint_path)
    joint.CreateAxisAttr("Z")
    joint.CreateLowerLimitAttr(0.0)
    joint.CreateUpperLimitAttr(90.0)
    joint.CreateBody0Rel().SetTargets([Sdf.Path(body_path)])
    joint.CreateBody1Rel().SetTargets([Sdf.Path(handle_path)])
    joint.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 0.065))
    joint.CreateLocalPos1Attr().Set(Gf.Vec3f(-0.075, 0.0, 0.0))
    drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
    drive.CreateTypeAttr("force")
    drive.CreateDampingAttr(damping)
    drive.CreateStiffnessAttr(0.0)
    drive.CreateMaxForceAttr(25.0)

    return root


def main() -> None:
    usd_path = Path(args.usd).resolve() if args.usd else (REPO_ROOT / "downloads" / "scenes" / args.scene / "plant_isaac.usd")
    TASKS_JSON = REPO_ROOT / "training" / "configs" / f"{args.scene.split('_')[0]}_humanoid_valve_tasks.json"
    assert usd_path.exists(), f"USD not found: {usd_path}. Run scripts/download_scene.py first."

    task_doc = json.loads(TASKS_JSON.read_text(encoding="utf-8"))
    by_tag = {t["valve_tag"]: t for t in task_doc["tasks"]}
    if args.target_valve is None:
        args.target_valve = task_doc["tier1_recommended_starters"][0]
    if args.target_valve not in by_tag:
        raise ValueError(f"Unknown floor valve '{args.target_valve}'. Tier-1 starters: {task_doc['tier1_recommended_starters']}")

    print(f"[Chemscape] Opening workshop USD: {usd_path}")
    omni.usd.get_context().open_stage(str(usd_path))
    for _ in range(10):
        simulation_app.update()

    stage = omni.usd.get_context().get_stage()
    mount_root = "/World/Articulated_Valves"
    UsdGeom.Xform.Define(stage, mount_root)

    targets = [by_tag[t] for t in task_doc["tier1_recommended_starters"]] if args.all_tier1 else [by_tag[args.target_valve]]

    for task in targets:
        tag = task["valve_tag"]
        pos = tuple(task["valve_pos_zup_m"])
        safe_id = tag.replace("-", "_").replace("'", "p")
        dst = f"{mount_root}/Valve_{safe_id}"
        if args.valve_usd:
            add_reference_to_stage(usd_path=str(Path(args.valve_usd).resolve()), prim_path=dst)
            prim = stage.GetPrimAtPath(dst)
            xf = UsdGeom.Xformable(prim)
            xf.ClearXformOpOrder()
            xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
            print(f"[Chemscape] Mounted Rusty Valve USD at {tag} -> {pos}")
        else:
            created = create_builtin_articulated_lever(stage, dst, pos, args.damping)
            print(f"[Chemscape] Created built-in articulated 90° lever valve at {tag} ({created}) -> {pos}")

    # Spawn Unitree G1 humanoid facing the primary target valve
    primary = by_tag[args.target_valve]
    sx, sy, sz = primary["recommended_stand_zup_m"]
    pelvis_z = sz + 0.78   # G1 pelvis height above the local floor slab (1F/2F/3F)
    yaw = primary["recommended_stand_yaw_deg"]
    print(f"\n[Chemscape] Recommended Humanoid Stance for {args.target_valve} ({primary.get('description') or primary.get('pipeline', '')}):")
    print(f"  • Valve Pose (Z-up):  {primary['valve_pos_zup_m']} (height +{primary['ergonomic_height_m']:.2f} m)")
    print(f"  • Stand Pose (Z-up):  ({sx:.3f}, {sy:.3f}, {pelvis_z:.2f}) | yaw = {yaw:.1f}° | clearance = {primary['stand_clearance_m']:.2f} m")

    if args.spawn_g1:
        assets_root = get_assets_root_path()
        if not assets_root:
            print("[Chemscape] Warning: Isaac Sim assets root unavailable (offline). Drag Unitree G1 manually to the stance above.")
        else:
            g1_url = f"{assets_root}/Isaac/Robots/Unitree/G1/g1.usd"
            g1_prim_path = "/World/Robots/Unitree_G1"
            try:
                add_reference_to_stage(usd_path=g1_url, prim_path=g1_prim_path)
                prim = stage.GetPrimAtPath(g1_prim_path)
                if prim.IsValid():
                    xf = UsdGeom.Xformable(prim)
                    xf.ClearXformOpOrder()
                    xf.AddTranslateOp().Set(Gf.Vec3d(sx, sy, pelvis_z))
                    xf.AddRotateZOp().Set(yaw)
                print(f"[Chemscape] Spawned Unitree G1 at ({sx:.2f}, {sy:.2f}, {pelvis_z:.2f}) facing {args.target_valve}!")
            except Exception as exc:
                print(f"[Chemscape] Could not auto-spawn Unitree G1 from {g1_url}: {exc}")

    if args.save_usd:
        out_usd = str(Path(args.save_usd).resolve())
        stage.Export(out_usd)
        print(f"[Chemscape] Saved assembled humanoid training stage to: {out_usd}")

    if not args.headless:
        while simulation_app.is_running():
            simulation_app.update()

    simulation_app.close()


if __name__ == "__main__":
    main()
