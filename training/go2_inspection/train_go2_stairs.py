"""Train a stair-capable Unitree Go2 locomotion policy in NVIDIA Isaac Lab 2.1.0 for Chemscape Scene 002.

Trains on a tailored rough-terrain mix (flat slabs + 14-18 cm solid stairs + inverted descending stairs +
slopes) using UnitreeGo2RoughEnvCfg (with height_scanner RayCaster), so the resulting policy can:
  - climb & descend 27-28.3 deg industrial stairs (14.3-15.0 cm risers, 27.9 cm treads)
  - execute tight 180-deg yaw turns on 1.20 m intermediate landings
  - walk cleanly across flat concrete workshop floors at up to 1.0 m/s
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Train stair-capable Unitree Go2 PPO policy for Chemscape Scene 002")
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--max_iterations", type=int, default=400)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--resume", type=str, default=None, help="Optional checkpoint to resume/fine-tune from")
parser.add_argument("--out_dir", type=str, default="/workspace/go2_scene002_run_v2")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner

from isaaclab.utils import configclass
import isaaclab.terrains as terrain_gen
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg, RslRlVecEnvWrapper
from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.rough_env_cfg import UnitreeGo2RoughEnvCfg


@configclass
class ChemscapeStairsGo2EnvCfg(UnitreeGo2RoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = args_cli.num_envs
        from isaaclab.managers import RewardTermCfg as RewTerm, SceneEntityCfg
        import isaaclab.envs.mdp as mdp
        # Tailor terrain generator directly to Scene 002's 14.3-15.0 cm risers & 27.9 cm treads + flat concrete slabs
        # Disable slow curriculum so ALL 4,096 envs immediately practice 11-17 cm stairs (ascending & descending)!
        tg = self.scene.terrain.terrain_generator
        tg.curriculum = False
        tg.num_rows = 10
        tg.num_cols = 20
        self.scene.terrain.max_init_terrain_level = None
        self.curriculum.terrain_levels = None
        tg.sub_terrains = {
            "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.12),
            "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
                proportion=0.44,
                step_height_range=(0.12, 0.175),
                step_width=0.28,
                platform_width=1.4,
                border_width=0.8,
                holes=False,
            ),
            "pyramid_stairs_inv": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
                proportion=0.44,
                step_height_range=(0.12, 0.175),
                step_width=0.28,
                platform_width=1.4,
                border_width=0.8,
                holes=False,
            ),
        }

        # Command ranges covering safe industrial patrol + tight landing U-turns + backward recovery
        self.commands.base_velocity.ranges.lin_vel_x = (-0.5, 1.0)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.4, 0.4)
        self.commands.base_velocity.ranges.ang_vel_z = (-1.2, 1.2)
        self.commands.base_velocity.rel_standing_envs = 0.03

        # Official rough-terrain stair-climbing recipe: DO NOT penalize torso pitch (flat_orientation=0)
        # or calf/thigh riser brushes (undesired_contacts=None), and soften lin_vel_z so +28 deg climbing thrives!
        self.rewards.track_lin_vel_xy_exp.weight = 2.5
        self.rewards.track_ang_vel_z_exp.weight = 1.0
        self.rewards.flat_orientation_l2.weight = 0.0
        self.rewards.lin_vel_z_l2.weight = -0.4
        self.rewards.feet_air_time.weight = 0.15
        self.rewards.undesired_contacts = None
        self.rewards.base_height_l2 = RewTerm(
            func=mdp.base_height_l2,
            weight=-2.0,
            params={"target_height": 0.34, "sensor_cfg": SceneEntityCfg("height_scanner")},
        )

        self.episode_length_s = 20.0


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    env_cfg = ChemscapeStairsGo2EnvCfg()
    env_cfg.seed = args_cli.seed
    env_cfg.sim.device = "cuda:0"

    env = gym.make("Isaac-Velocity-Rough-Unitree-Go2-v0", cfg=env_cfg)
    env = RslRlVecEnvWrapper(env)

    runner_cfg = RslRlOnPolicyRunnerCfg(
        num_steps_per_env=24,
        max_iterations=args_cli.max_iterations,
        save_interval=100,
        experiment_name="go2_scene002_stairs",
        empirical_normalization=False,
        policy=RslRlPpoActorCriticCfg(
            init_noise_std=1.0,
            actor_hidden_dims=[512, 256, 128],
            critic_hidden_dims=[512, 256, 128],
            activation="elu",
        ),
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=0.01,
            num_learning_epochs=5,
            num_mini_batches=4,
            learning_rate=1.0e-3,
            schedule="adaptive",
            gamma=0.99,
            lam=0.95,
            desired_kl=0.01,
            max_grad_norm=1.0,
        ),
    )

    out_dir = Path(args_cli.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runner = OnPolicyRunner(env, runner_cfg.to_dict(), log_dir=str(out_dir), device="cuda:0")
    if args_cli.resume:
        print(f"[Chemscape] Resuming weights from {args_cli.resume}")
        runner.load(args_cli.resume, load_optimizer=False)
    print(f"[Chemscape] Starting focused 11-17.5 cm stair PPO training: {args_cli.num_envs} envs x {args_cli.max_iterations} iters -> {out_dir}")
    runner.learn(num_learning_iterations=args_cli.max_iterations, init_at_random_ep_len=True)

    final_pt = out_dir / "policy_actor.pt"
    torch.save(runner.alg.policy.state_dict(), final_pt)
    print(f"[Chemscape] Saved trained actor weights to {final_pt}")
    os._exit(0)


if __name__ == "__main__":
    main()
