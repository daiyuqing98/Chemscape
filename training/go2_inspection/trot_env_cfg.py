"""Shared Isaac Lab EnvCfg for Periodic Diagonal-Trot Unitree Go2 (FL+RR alternating with FR+RL at 2.0 Hz)."""
import math
import torch
import isaaclab.envs.mdp as mdp
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab_tasks.manager_based.locomotion.velocity.config.go2.flat_env_cfg import UnitreeGo2FlatEnvCfg

TROT_FREQ_HZ = 2.0
SWING_PEAK_H = 0.11  # 11 cm crisp visible foot clearance during swing!


def gait_clock_obs(env) -> torch.Tensor:
    """2D periodic phase clock [sin(2*pi*f*t), cos(2*pi*f*t)] for rhythmic diagonal trot."""
    t = (env.episode_length_buf.float() if hasattr(env, "episode_length_buf") else torch.zeros(env.num_envs, device=env.device)) * env.step_dt
    phase = 2.0 * math.pi * TROT_FREQ_HZ * t
    return torch.stack([torch.sin(phase), torch.cos(phase)], dim=-1)


def _foot_phase_signs(env, foot_names: list[str]) -> torch.Tensor:
    """Return sin(phase_i) per foot: FL & RR in phase (+), FR & RL opposite phase (-)."""
    t = (env.episode_length_buf.float() if hasattr(env, "episode_length_buf") else torch.zeros(env.num_envs, device=env.device)) * env.step_dt
    s = torch.sin(2.0 * math.pi * TROT_FREQ_HZ * t)  # (N,)
    signs = [1.0 if ("FL" in n or "RR" in n) else -1.0 for n in foot_names]
    sign_t = torch.tensor(signs, device=env.device, dtype=torch.float32).unsqueeze(0)  # (1, 4)
    return s.unsqueeze(1) * sign_t  # (N, 4), >0 means desired SWING, <=0 means desired STANCE


def _moving_mask(env, command_name: str = "base_velocity") -> torch.Tensor:
    cmd = env.command_manager.get_command(command_name)
    return ((torch.norm(cmd[:, :2], dim=1) > 0.10) | (torch.abs(cmd[:, 2]) > 0.10)).float()


def trot_contact_phase_reward(env, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Reward exact alternating diagonal contact: (FL+RR) lift while (FR+RL) plant, then alternate!"""
    sensor = env.scene.sensors[sensor_cfg.name]
    foot_ids = sensor_cfg.body_ids
    foot_names = [sensor.body_names[i] for i in foot_ids]
    sin_f = _foot_phase_signs(env, foot_names)  # >0 swing, <=0 stance
    in_contact = (sensor.data.net_forces_w[:, foot_ids, 2] > 1.0).float()
    desired_contact = (sin_f <= 0.0).float()
    # Strong smooth match (ignore tiny deadband near phase crossing)
    weight = torch.abs(sin_f).clamp(min=0.15)
    match = (1.0 - torch.abs(in_contact - desired_contact)) * weight
    rew = match.sum(dim=1) / weight.sum(dim=1)
    return rew * _moving_mask(env)


def trot_foot_clearance_reward(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Reward crisp alternating foot lift to ~11 cm during each foot swing phase."""
    robot = env.scene[asset_cfg.name]
    foot_ids = asset_cfg.body_ids
    foot_names = [robot.body_names[i] for i in foot_ids]
    sin_f = _foot_phase_signs(env, foot_names)  # (N, 4)
    swing_mask = (sin_f > 0.05).float()
    # Foot link center sits ~0.022 m above sole when planted
    foot_z = robot.data.body_pos_w[:, foot_ids, 2] - 0.022
    target_z = SWING_PEAK_H * torch.clamp(sin_f, min=0.0)
    err_sq = (foot_z - target_z) ** 2
    rew_per_foot = torch.exp(-err_sq / (0.04 ** 2)) * swing_mask
    return (rew_per_foot.sum(dim=1) / 2.0) * _moving_mask(env)


def feet_slide_penalty(env, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize horizontal foot sliding/skating when a foot is touching the ground."""
    sensor = env.scene.sensors[sensor_cfg.name]
    robot = env.scene[asset_cfg.name]
    in_contact = (sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2] > 1.0).float()
    foot_vel_xy = torch.norm(robot.data.body_lin_vel_w[:, asset_cfg.body_ids, :2], dim=-1)
    return torch.sum(foot_vel_xy * in_contact, dim=1)


@configclass
class TrotGo2EnvCfg(UnitreeGo2FlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        # Add 2D periodic gait clock to policy observations (50-dim total)
        self.observations.policy.gait_clock = ObsTerm(func=gait_clock_obs)

        # Crisp forward & turning tracking
        self.rewards.track_lin_vel_xy_exp.weight = 2.5
        self.rewards.track_ang_vel_z_exp.weight = 1.2
        self.rewards.flat_orientation_l2.weight = -5.0
        self.rewards.feet_air_time = None  # Replaced by explicit periodic diagonal-trot phase + clearance!

        # Upright sleek industrial quadruped posture
        self.rewards.base_height = RewTerm(
            func=mdp.base_height_l2,
            weight=-35.0,
            params={"target_height": 0.34},
        )
        self.rewards.hip_deviation = RewTerm(
            func=mdp.joint_deviation_l1,
            weight=-1.0,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_joint"])},
        )
        self.rewards.undesired_contacts = RewTerm(
            func=mdp.undesired_contacts,
            weight=-2.0,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_thigh|.*_hip"), "threshold": 1.0},
        )

        # Explicit alternating diagonal trot + clear foot lift + zero floor skating
        self.rewards.trot_contact_phase = RewTerm(
            func=trot_contact_phase_reward,
            weight=2.8,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot")},
        )
        self.rewards.trot_foot_clearance = RewTerm(
            func=trot_foot_clearance_reward,
            weight=3.2,
            params={"asset_cfg": SceneEntityCfg("robot", body_names=".*_foot")},
        )
        self.rewards.feet_slide = RewTerm(
            func=feet_slide_penalty,
            weight=-0.5,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
                "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
            },
        )
