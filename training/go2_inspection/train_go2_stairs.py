"""Fine-tune an athletic, upright, zero-splay stair-climbing Unitree Go2 PPO policy in NVIDIA Isaac Lab 2.1.0.

Key posture refinements for Scene 002's 28.3-deg / 27.1-deg (15.0 cm / 14.3 cm) solid closed-riser stairs:
  - Strong hip-abduction deviation penalty (`.*_hip_joint`, weight=-1.8) prevents frog-leg/crab-leg splaying
  - Mild thigh/calf deviation penalty (`-0.12`) preserves natural athletic dog-leg articulation
  - Raised target torso height (`0.36 m`, weight=-3.0) keeps Go2 standing tall and proud while ascending
  - Stronger rhythmic `feet_air_time` (`0.40`) + smooth `action_rate_l2` (`-0.025`) produce clean crisp step-lifts
  - Tailored industrial stair velocity range (`vx in [-0.4, 0.85] m/s`) avoids frantic scrambling
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Train athletic stair-capable Unitree Go2 PPO policy for Chemscape Scene 002")
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--max_iterations", type=int, default=260)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--resume", type=str, default=None, help="Checkpoint (full runner .pt or policy state_dict .pt) to fine-tune from")
parser.add_argument("--out_dir", type=str, default="/workspace/go2_stairs_athletic")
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
class ChemscapeAthleticStairsGo2EnvCfg(UnitreeGo2RoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = args_cli.num_envs
        from isaaclab.managers import RewardTermCfg as RewTerm, SceneEntityCfg
        import isaaclab.envs.mdp as mdp

        # Focus all 4,096 parallel envs on Scene 002's exact 13-17 cm solid stair geometry + flat concrete slabs
        tg = self.scene.terrain.terrain_generator
        tg.curriculum = False
        tg.num_rows = 10
        tg.num_cols = 20
        self.scene.terrain.max_init_terrain_level = None
        self.curriculum.terrain_levels = None
        tg.sub_terrains = {
            "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.14),
            "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
                proportion=0.36,
                step_height_range=(0.13, 0.17),
                step_width=0.28,
                platform_width=1.4,
                border_width=0.8,
                holes=False,
            ),
            "pyramid_stairs_inv": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
                proportion=0.50,
                step_height_range=(0.13, 0.17),
                step_width=0.28,
                platform_width=1.4,
                border_width=0.8,
                holes=False,
            ),
        }

        # Controlled industrial stair patrol speeds (prevents frantic high-speed leg splaying!)
        self.commands.base_velocity.ranges.lin_vel_x = (-0.4, 0.85)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.35, 0.35)
        self.commands.base_velocity.ranges.ang_vel_z = (-1.2, 1.2)
        self.commands.base_velocity.rel_standing_envs = 0.03

        # Athletic upright stair-climbing reward shaping:
        # 1. Allow natural +28 deg pitch on stairs (flat_orientation_l2 = 0, undesired_contacts = None)
        # 2. Strongly tuck hip-abduction joints so legs stay clean & parallel underneath shoulders (ZERO frog-leg splay!)
        # 3. Encourage crisp rhythmic foot lifts & tall 0.36 m upright torso height
        self.rewards.track_lin_vel_xy_exp.weight = 2.6
        self.rewards.track_ang_vel_z_exp.weight = 1.1
        self.rewards.flat_orientation_l2.weight = 0.0
        self.rewards.lin_vel_z_l2.weight = -0.35
        self.rewards.undesired_contacts = None
        self.rewards.feet_air_time.weight = 0.40
        self.rewards.feet_air_time.params["threshold"] = 0.32
        self.rewards.action_rate_l2.weight = -0.025
        self.rewards.dof_torques_l2.weight = -2.0e-4

        self.rewards.base_height_l2 = RewTerm(
            func=mdp.base_height_l2,
            weight=-3.0,
            params={"target_height": 0.36, "sensor_cfg": SceneEntityCfg("height_scanner")},
        )
        self.rewards.joint_deviation_hip = RewTerm(
            func=mdp.joint_deviation_l1,
            weight=-1.8,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_joint"])},
        )
        self.rewards.joint_deviation_legs = RewTerm(
            func=mdp.joint_deviation_l1,
            weight=-0.12,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_thigh_joint", ".*_calf_joint"])},
        )

        self.episode_length_s = 20.0


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    env_cfg = ChemscapeAthleticStairsGo2EnvCfg()
    env_cfg.seed = args_cli.seed
    env_cfg.sim.device = "cuda:0"

    env = gym.make("Isaac-Velocity-Rough-Unitree-Go2-v0", cfg=env_cfg)
    env = RslRlVecEnvWrapper(env)

    runner_cfg = RslRlOnPolicyRunnerCfg(
        num_steps_per_env=24,
        max_iterations=args_cli.max_iterations,
        save_interval=100,
        experiment_name="go2_scene002_stairs_athletic",
        empirical_normalization=False,
        policy=RslRlPpoActorCriticCfg(
            init_noise_std=0.6,
            actor_hidden_dims=[512, 256, 128],
            critic_hidden_dims=[512, 256, 128],
            activation="elu",
        ),
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=0.008,
            num_learning_epochs=5,
            num_mini_batches=4,
            learning_rate=6.0e-4,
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
        print(f"[Chemscape] Loading initial weights from {args_cli.resume}", flush=True)
        sd = torch.load(args_cli.resume, map_location="cuda:0", weights_only=False)
        if isinstance(sd, dict) and "model_state_dict" in sd:
            runner.load(args_cli.resume, load_optimizer=False)
        else:
            runner.alg.policy.load_state_dict(sd, strict=False)
            print("[Chemscape] Loaded policy state_dict directly into ActorCritic", flush=True)

    print(f"[Chemscape] Starting athletic stair-posture fine-tuning: {args_cli.num_envs} envs x {args_cli.max_iterations} iters -> {out_dir}", flush=True)
    runner.learn(num_learning_iterations=args_cli.max_iterations, init_at_random_ep_len=True)

    final_pt = out_dir / "policy_actor.pt"
    torch.save(runner.alg.policy.state_dict(), final_pt)
    print(f"[Chemscape] Saved athletic stair policy weights to {final_pt}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
