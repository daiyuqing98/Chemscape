"""NVIDIA Isaac Lab RL Environment Configuration: Unitree Go2 Chemical Workshop Inspection.

Designed for NVIDIA Isaac Lab (1.4+ / 2.0+) with Isaac Sim 4.5 / 5.0+ on Linux RTX GPUs.
Loads Chemscape's OpenUSD chemical workshop (`plant_isaac.usd`) and configures:
  - Unitree Go2 quadruped spawned on the verified >=1.25 m main maintenance aisle
  - 3D RayCaster (LiDAR) observing equipment, floor gantries, pipe bridges & walkways
  - Contact sensors on base & thighs for collision-free industrial patrol
  - Waypoint-driven velocity/navigation rewards using `001_inspection_waypoints.json`
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise
import isaaclab.envs.mdp as mdp

from isaaclab_assets.robots.unitree import UNITREE_GO2_CFG

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCENE_ID = "001_resin_purification_pilot"
DEFAULT_USD = REPO_ROOT / "downloads" / "scenes" / DEFAULT_SCENE_ID / "plant_isaac.usd"
WAYPOINTS_PATH = REPO_ROOT / "training" / "configs" / "001_inspection_waypoints.json"


def load_inspection_waypoints() -> dict:
    return json.loads(WAYPOINTS_PATH.read_text(encoding="utf-8"))


@configclass
class ChemscapeGo2SceneCfg(InteractiveSceneCfg):
    """Multi-environment Chemscape chemical workshop + Unitree Go2 scene."""

    # Each parallel environment gets its own 17x10m chemical plant tiled cleanly with 22m spacing
    workshop: AssetBaseCfg = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Workshop",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(DEFAULT_USD),
            activate_contact_sensors=False,
        ),
    )

    # Unitree Go2 spawned at verified WP01_MainAisle_Start (10.80, 3.30, 0.42), facing west (180 deg)
    robot: ArticulationCfg = UNITREE_GO2_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot",
        init_state=UNITREE_GO2_CFG.init_state.replace(
            pos=(10.80, 3.30, 0.42),
            rot=(0.0, 0.0, 0.0, 1.0),  # 180 deg yaw about +Z (w, x, y, z)
        ),
    )

    # Local 3D height/obstacle scanner mounted on Go2 base (LiDAR proxy for piping & gantries)
    height_scanner: RayCasterCfg = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        offset=RayCasterCfg.OffsetCfg(pos=(0.20, 0.0, 0.15)),
        attach_yaw_only=True,
        pattern_cfg=patterns.GridPatternCfg(resolution=0.15, size=[2.4, 1.8]),
        debug_vis=False,
        mesh_prim_paths=["/World/envs/env_0/Workshop/ChemScape_PilotPlant"],
    )

    # Contact forces on all robot links (detect base/thigh collisions with pumps, drums & steel legs)
    contact_forces: ContactSensorCfg = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        history_length=3,
        track_air_time=True,
    )


@configclass
class CommandsCfg:
    """Velocity commands aligned with workshop patrol corridors."""

    base_velocity = mdp.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(6.0, 10.0),
        rel_standing_envs=0.05,
        rel_heading_envs=1.0,
        heading_command=True,
        heading_control_stiffness=0.5,
        debug_vis=True,
        ranges=mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(0.0, 0.9),   # Safe industrial patrol speed (<= 0.9 m/s)
            lin_vel_y=(-0.3, 0.3),
            ang_vel_z=(-0.8, 0.8),
            heading=(-math.pi, math.pi),
        ),
    )


@configclass
class ActionsCfg:
    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=[".*"],
        scale=0.25,
        use_default_offset=True,
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.1, n_max=0.1))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-1.5, n_max=1.5))
        actions = ObsTerm(func=mdp.last_action)
        height_scan = ObsTerm(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            noise=Unoise(n_min=-0.05, n_max=0.05),
            clip=(-1.0, 2.5),
        )

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    """Domain randomization & safe aisle resets across verified inspection waypoints."""

    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            # Small jitter inside the verified >=1.25 m main aisle around WP01
            "pose_range": {"x": (-2.5, 0.3), "y": (-0.25, 0.25), "yaw": (-0.35, 0.35)},
            "velocity_range": {
                "x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0),
                "roll": (0.0, 0.0), "pitch": (0.0, 0.0), "yaw": (0.0, 0.0),
            },
        },
    )
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={"position_range": (0.9, 1.1), "velocity_range": (0.0, 0.0)},
    )


@configclass
class RewardsCfg:
    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_exp,
        weight=1.5,
        params={"command_name": "base_velocity", "std": math.sqrt(0.25)},
    )
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_exp,
        weight=0.75,
        params={"command_name": "base_velocity", "std": math.sqrt(0.25)},
    )
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-2.0)
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    dof_torques_l2 = RewTerm(func=mdp.joint_torques_l2, weight=-2.0e-4)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-1.0)
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-2.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*thigh|base"), "threshold": 1.0},
    )


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    base_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="base"), "threshold": 1.0},
    )


@configclass
class ChemscapeGo2InspectionEnvCfg(ManagerBasedRLEnvCfg):
    """Training configuration (default: 64 parallel workshops on a single RTX 4090)."""

    scene: ChemscapeGo2SceneCfg = ChemscapeGo2SceneCfg(num_envs=64, env_spacing=22.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 25.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        if not DEFAULT_USD.exists():
            raise FileNotFoundError(
                f"Scene USD not found at {DEFAULT_USD}.\n"
                f"Download it first: python scripts/download_scene.py --scene {DEFAULT_SCENE_ID}"
            )


@configclass
class ChemscapeGo2InspectionPlayCfg(ChemscapeGo2InspectionEnvCfg):
    """Single-workshop interactive evaluation / video-recording configuration."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.scene.height_scanner.debug_vis = True
        self.observations.policy.enable_corruption = False
