#!/usr/bin/env python3
"""Train or visualize Unitree Go2 industrial inspection patrol in Chemscape (NVIDIA Isaac Lab).

Modes:
  1. Visual Patrol Waypoint Preview (instant verification, no training needed):
     ./isaaclab.sh -p training/go2_inspection/train_go2_inspection.py --mode preview

  2. Parallel PPO Reinforcement Learning (rsl_rl, recommended on cloud RTX 4090 / L40S):
     ./isaaclab.sh -p training/go2_inspection/train_go2_inspection.py --mode train --num_envs 64 --max_iterations 500 --headless

  3. Play back a trained checkpoint:
     ./isaaclab.sh -p training/go2_inspection/train_go2_inspection.py --mode play --checkpoint logs/rsl_rl/chemscape_go2/model_500.pt
"""
import argparse
import json
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Chemscape Unitree Go2 Inspection Training & Preview")
parser.add_argument("--mode", choices=["preview", "train", "play"], default="preview")
parser.add_argument("--num_envs", type=int, default=64, help="Parallel workshops for training (64-256 on RTX 4090)")
parser.add_argument("--max_iterations", type=int, default=500, help="PPO training iterations")
parser.add_argument("--checkpoint", type=str, default=None, help="Path to trained .pt policy for --mode play")
parser.add_argument("--log_dir", type=str, default="logs/rsl_rl/chemscape_go2", help="Output directory for checkpoints")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# Imports after SimulationApp launch
import torch
from isaaclab.envs import ManagerBasedRLEnv
from pxr import Gf, UsdGeom

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "training" / "go2_inspection"))
from chemscape_go2_env_cfg import (  # noqa: E402
    ChemscapeGo2InspectionEnvCfg,
    ChemscapeGo2InspectionPlayCfg,
    load_inspection_waypoints,
)


def draw_patrol_beacons(stage) -> None:
    """Place glowing tech-blue waypoint markers along the verified 10-point inspection route."""
    wps = load_inspection_waypoints()["waypoints"]
    root_path = "/World/Inspection_Waypoints"
    UsdGeom.Xform.Define(stage, root_path)
    for wp in wps:
        x, y, _ = wp["pos_zup_m"]
        prim_path = f"{root_path}/{wp['id']}"
        sphere = UsdGeom.Sphere.Define(stage, prim_path)
        sphere.GetRadiusAttr().Set(0.14 if wp["kind"] == "inspection" else 0.09)
        sphere.GetDisplayColorAttr().Set([Gf.Vec3f(0.15, 0.65, 1.0) if wp["kind"] == "inspection" else Gf.Vec3f(0.45, 0.85, 1.0)])
        xf = UsdGeom.Xformable(sphere)
        xf.AddTranslateOp().Set(Gf.Vec3d(x, y, 0.25))
    print(f"[Chemscape] Placed {len(wps)} verified inspection waypoint beacons under {root_path}")


def run_preview() -> None:
    cfg = ChemscapeGo2InspectionPlayCfg()
    env = ManagerBasedRLEnv(cfg=cfg)
    import omni.usd
    draw_patrol_beacons(omni.usd.get_context().get_stage())

    obs, _ = env.reset()
    print("[Chemscape] Preview running! Unitree Go2 is standing at WP01_MainAisle_Start with 10 patrol beacons.")
    while simulation_app.is_running():
        with torch.inference_mode():
            actions = torch.zeros(env.action_space.shape, device=env.device)
            obs, _, _, _, _ = env.step(actions)
    env.close()


def run_train() -> None:
    try:
        from rsl_rl.runners import OnPolicyRunner
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    except ImportError as exc:
        raise ImportError(
            "rsl_rl is required for `--mode train`. Inside your Isaac Lab environment run:\n"
            "  ./isaaclab.sh -i rsl_rl"
        ) from exc

    cfg = ChemscapeGo2InspectionEnvCfg()
    cfg.scene.num_envs = args_cli.num_envs
    env = ManagerBasedRLEnv(cfg=cfg)
    env = RslRlVecEnvWrapper(env)

    runner_cfg = {
        "seed": 42,
        "device": "cuda:0",
        "num_steps_per_env": 24,
        "max_iterations": args_cli.max_iterations,
        "save_interval": 50,
        "experiment_name": "chemscape_go2_inspection",
        "empirical_normalization": False,
        "policy": {
            "class_name": "ActorCritic",
            "init_noise_std": 1.0,
            "actor_hidden_dims": [256, 128, 64],
            "critic_hidden_dims": [256, 128, 64],
            "activation": "elu",
        },
        "algorithm": {
            "class_name": "PPO",
            "value_loss_coef": 1.0,
            "use_clipped_value_loss": True,
            "clip_param": 0.2,
            "entropy_coef": 0.01,
            "num_learning_epochs": 5,
            "num_mini_batches": 4,
            "learning_rate": 1.0e-3,
            "schedule": "adaptive",
            "gamma": 0.99,
            "lam": 0.95,
            "desired_kl": 0.01,
            "max_grad_norm": 1.0,
        },
    }

    log_dir = Path(args_cli.log_dir).resolve()
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Chemscape] Starting PPO training: {args_cli.num_envs} parallel workshops -> {log_dir}")
    runner = OnPolicyRunner(env, runner_cfg, log_dir=str(log_dir), device="cuda:0")
    runner.learn(num_learning_iterations=args_cli.max_iterations, init_at_random_ep_len=True)
    env.close()


def run_play() -> None:
    if not args_cli.checkpoint:
        raise ValueError("Please pass `--checkpoint /path/to/model_xxx.pt` for --mode play")
    from rsl_rl.runners import OnPolicyRunner
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    import omni.usd

    cfg = ChemscapeGo2InspectionPlayCfg()
    env = RslRlVecEnvWrapper(ManagerBasedRLEnv(cfg=cfg))
    draw_patrol_beacons(omni.usd.get_context().get_stage())

    runner_cfg = {
        "seed": 42,
        "device": "cuda:0",
        "num_steps_per_env": 24,
        "max_iterations": 1,
        "empirical_normalization": False,
        "policy": {
            "class_name": "ActorCritic",
            "init_noise_std": 1.0,
            "actor_hidden_dims": [256, 128, 64],
            "critic_hidden_dims": [256, 128, 64],
            "activation": "elu",
        },
        "algorithm": {"class_name": "PPO"},
    }
    runner = OnPolicyRunner(env, runner_cfg, log_dir=None, device="cuda:0")
    runner.load(args_cli.checkpoint)
    policy = runner.get_inference_policy(device="cuda:0")

    obs, _ = env.get_observations()
    while simulation_app.is_running():
        with torch.inference_mode():
            actions = policy(obs)
            obs, _, _, _ = env.step(actions)
    env.close()


if __name__ == "__main__":
    if args_cli.mode == "preview":
        run_preview()
    elif args_cli.mode == "train":
        run_train()
    else:
        run_play()
    simulation_app.close()
