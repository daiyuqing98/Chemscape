#!/usr/bin/env python3
"""Multi-scene NVIDIA Isaac Sim launcher for Chemscape (OpenUSD, Z-up).

Usage (Linux):
    ~/.local/share/ov/pkg/isaac-sim-*/python.sh scripts/launch_isaac_sim.py --scene 001_resin_purification_pilot --robot go2

Usage (Windows PowerShell):
    & "$env:LOCALAPPDATA\\ov\\pkg\\isaac-sim-*\\python.bat" scripts\\launch_isaac_sim.py --scene 001_resin_purification_pilot --robot go2

Compatible with NVIDIA Isaac Sim 4.2 / 4.5 / 5.0+.
"""
import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
INDEX_PATH = REPO_ROOT / "scenes_index.json"


def resolve_scene_config(scene_id: str) -> dict:
    index = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
    for s in index["scenes"]:
        if s["id"] == scene_id:
            return s
    available = [s["id"] for s in index["scenes"]]
    raise ValueError(f"Unknown scene '{scene_id}'. Available: {available}")


def find_usd_path(scene_id: str, explicit_usd: str | None) -> Path:
    if explicit_usd:
        p = Path(explicit_usd).expanduser().resolve()
        if p.exists():
            return p
        raise FileNotFoundError(f"Specified USD file not found: {p}")

    candidates = [
        REPO_ROOT / "downloads" / "scenes" / scene_id / "plant_isaac.usd",
        REPO_ROOT / "downloads" / scene_id / "plant_isaac.usd",
        REPO_ROOT / "scenes" / scene_id / "plant_isaac.usd",
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        f"USD file for '{scene_id}' not found.\n"
        f"Download it first with:\n  python scripts/download_scene.py --scene {scene_id}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch a Chemscape OpenUSD scene in NVIDIA Isaac Sim")
    parser.add_argument(
        "--scene",
        type=str,
        default="001_resin_purification_pilot",
        help="Scene ID from scenes_index.json (default: 001_resin_purification_pilot)",
    )
    parser.add_argument(
        "--usd",
        type=str,
        default=None,
        help="Optional explicit path to a local plant_isaac.usd file",
    )
    parser.add_argument(
        "--robot",
        type=str,
        choices=["go2", "spot", "carter", "none"],
        default="go2",
        help="Robot to spawn on the main maintenance walkway (default: go2)",
    )
    parser.add_argument(
        "--camera",
        type=str,
        default="MainAisle_PipeBridge",
        help="Pre-aimed USD camera name under /World/Cameras/ (default: MainAisle_PipeBridge)",
    )
    parser.add_argument("--headless", action="store_true", help="Run headless for cloud rendering or batch RL")
    args = parser.parse_args()

    scene_cfg = resolve_scene_config(args.scene)
    usd_path = find_usd_path(args.scene, args.usd)
    nav = scene_cfg.get("robot_navigation", {})
    spawn_xyz = nav.get("default_spawn_zup_m", [8.2, 3.55, 0.42])
    spawn_yaw = float(nav.get("default_spawn_yaw_deg", 180.0))

    # 1. Start Isaac Sim (supports Isaac Sim 4.5+/5.x and 4.0-4.2)
    try:
        from isaacsim import SimulationApp
    except ImportError:
        try:
            from omni.isaac.kit import SimulationApp
        except ImportError:
            print("[Error] Please run this script using Isaac Sim's bundled Python (python.sh / python.bat).")
            sys.exit(1)

    simulation_app = SimulationApp({"headless": args.headless, "width": 1920, "height": 1080})

    import omni.usd
    from pxr import Gf, UsdGeom

    try:
        from isaacsim.core.utils.stage import add_reference_to_stage
        from isaacsim.storage.native import get_assets_root_path
    except ImportError:
        from omni.isaac.core.utils.stage import add_reference_to_stage
        from omni.isaac.core.utils.nucleus import get_assets_root_path

    try:
        from omni.kit.viewport.utility import get_active_viewport
    except ImportError:
        get_active_viewport = None

    print(f"[ChemScape] Opening OpenUSD stage: {usd_path}")
    omni.usd.get_context().open_stage(str(usd_path))

    for _ in range(15):
        simulation_app.update()

    # Set active camera if available
    cam_path = f"/World/Cameras/{args.camera}"
    if get_active_viewport is not None:
        vp = get_active_viewport()
        stage = omni.usd.get_context().get_stage()
        if vp is not None and stage.GetPrimAtPath(cam_path).IsValid():
            vp.set_active_camera(cam_path)
            print(f"[ChemScape] Active camera set to {cam_path}")

    # Spawn robot on the walkway
    if args.robot != "none":
        assets_root = get_assets_root_path()
        if not assets_root:
            print("[ChemScape] Warning: Isaac Sim assets root not found (offline). Skipping robot spawn.")
        else:
            z_offsets = {"go2": 0.42, "spot": 0.65, "carter": 0.05}
            robot_urls = {
                "go2": (f"{assets_root}/Isaac/Robots/Unitree/Go2/go2.usd", "/World/Robots/Unitree_Go2"),
                "spot": (f"{assets_root}/Isaac/Robots/BostonDynamics/spot/spot.usd", "/World/Robots/Spot"),
                "carter": (f"{assets_root}/Isaac/Robots/Carter/nova_carter.usd", "/World/Robots/Nova_Carter"),
            }
            usd_url, prim_path = robot_urls[args.robot]
            pos = Gf.Vec3d(float(spawn_xyz[0]), float(spawn_xyz[1]), z_offsets[args.robot])
            print(f"[ChemScape] Spawning {args.robot} at {pos} from {usd_url}")
            try:
                add_reference_to_stage(usd_path=usd_url, prim_path=prim_path)
                stage = omni.usd.get_context().get_stage()
                prim = stage.GetPrimAtPath(prim_path)
                if prim.IsValid():
                    xf = UsdGeom.Xformable(prim)
                    xf.ClearXformOpOrder()
                    xf.AddTranslateOp().Set(pos)
                    xf.AddRotateZOp().Set(spawn_yaw)
            except Exception as exc:
                print(f"[ChemScape] Could not auto-spawn {args.robot}: {exc}")

    # Print valve anchor summary
    stage = omni.usd.get_context().get_stage()
    anchor_root = stage.GetPrimAtPath("/World/ChemScape_PilotPlant/Interactive_Valves_Anchors")
    n_anchors = len(anchor_root.GetChildren()) if anchor_root.IsValid() else 0

    print("\n============================================================")
    print(f"  Chemscape Loaded: {scene_cfg['title']}")
    print(f"  • Scene ID:       {args.scene}")
    print(f"  • Cameras:        /World/Cameras/* ({', '.join(scene_cfg.get('cameras', []))})")
    print(f"  • Valve Anchors:  {n_anchors} prims under /World/ChemScape_PilotPlant/Interactive_Valves_Anchors")
    print("============================================================\n")

    while simulation_app.is_running():
        simulation_app.update()

    simulation_app.close()


if __name__ == "__main__":
    main()
