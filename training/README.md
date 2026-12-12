# Chemscape Quadruped Inspection Training Suite (NVIDIA Isaac Lab)

Ready-to-run training configurations, RL environments, and verification scripts for training **industrial inspection robots (Unitree Go2)** inside Chemscape's code-compliant virtual chemical workshops (**Scene 001** and **Scene 002**).

> **Hardware Requirement:** NVIDIA RTX GPU on Linux (e.g., local workstation or cloud RTX 4090 / L40S on Vast.ai / RunPod / NVIDIA Brev) with **NVIDIA Isaac Sim 4.5 / 5.0+** and **NVIDIA Isaac Lab**.

---

## Directory Layout

```text
training/
├── README.md
├── configs/
│   ├── 001_inspection_waypoints.json      # Scene 001: 10 verified collision-free patrol waypoints (clr >= 0.49 m)
│   └── 002_inspection_waypoints.json      # Scene 002: 24 multi-floor (1F->2F->3F) patrol waypoints (Isaac Lab verified)
└── go2_inspection/
    ├── chemscape_go2_env_cfg.py           # Scene 001 Isaac Lab ManagerBasedRLEnvCfg (Unitree Go2 + RayCaster LiDAR)
    ├── train_go2_inspection.py            # Scene 001 preview, rsl_rl PPO parallel training, and checkpoint playback
    ├── trot_env_cfg.py                    # Scene 001 2.0 Hz periodic diagonal-trot EnvCfg
    ├── train_go2_stairs.py                # Scene 002 stair-capable Go2 PPO fine-tuning (12-17.5 cm stairs, 4096 envs)
    ├── eval_scene002_stairs.py            # Scene 002 headless 51-waypoint 3-story climb & descent USD verifier
    └── render_scene002_rtx.py             # Scene 002 1080p RTX PathTracing + Dual-Cam/LiDAR turret cinematic renderer
```

---

## Scene 001 (Single-Story Pilot Plant): Unitree Go2 Diagonal-Trot Inspection Patrol

### 1. Download Workshop 001 (OpenUSD)

```bash
git clone https://github.com/daiyuqing98/Chemscape.git
cd Chemscape
pip install -r requirements.txt
python scripts/download_scene.py --scene 001_resin_purification_pilot --usd-only
```

### 2. Instant Visual Preview (Verify Workshop + 10 Inspection Beacons)

From your Isaac Lab installation directory (replace `/path/to/Chemscape`):

```bash
./isaaclab.sh -p /path/to/Chemscape/training/go2_inspection/train_go2_inspection.py --mode preview
```

This spawns **Unitree Go2** at `WP01_MainAisle_Start` (`10.80, 3.30, 0.42`) and places 10 glowing tech-blue patrol beacons along the verified inspection route passing beneath the `+2.36 m` portal pipe bridge (`GNT2`), solvent bay (`BUND`), metering pump (`PM001`), resin column rotameters (`FI-1`–`FI-3`), and downstream vessels (`A006`/`A007`).

### 3. Parallel PPO Reinforcement Learning (`rsl_rl`, Headless Cloud RTX 4090)

```bash
./isaaclab.sh -p /path/to/Chemscape/training/go2_inspection/train_go2_inspection.py \
    --mode train \
    --num_envs 64 \
    --max_iterations 500 \
    --headless
```

- Uses `env_spacing = 22.0 m` so 64–256 parallel `17×10 m` chemical workshops tile cleanly with zero cross-environment overlap.
- `RayCaster` simulates a 3D LiDAR scanning all `361` static `UsdPhysics` colliders; `ContactSensor` penalizes base/thigh collisions with pumps, drums, and steel gantry legs.
- Pretrained diagonal-trot checkpoint (`model_419.pt`, **95.9% alternation match, 100% survival**) & 1080p RTX videos are hosted on Hugging Face at [`checkpoints/001_go2_diagonal_trot/`](https://huggingface.co/datasets/Deep-Synth/Chemscape/tree/main/checkpoints/001_go2_diagonal_trot).

### 4. Evaluate & Record Video

```bash
./isaaclab.sh -p /path/to/Chemscape/training/go2_inspection/train_go2_inspection.py \
    --mode play \
    --checkpoint logs/rsl_rl/chemscape_go2/model_500.pt
```

---

## Scene 002 (Three-Story Plant): Unitree Go2 3-Story Patrol & 112-Step Stair Traversal

Scene `002_multistory_batch_distillation_plant` has been **physics-verified in NVIDIA Isaac Lab 2.1.0** for full three-story Unitree Go2 patrol and dog-leg staircase ascent/descent (`51 / 51` waypoints, `112` steps across `1F → 2F → 3F → 2F → 1F`, `max Z = 8.597 m`, `0` falls, `0.0 N` base contact):

- `configs/002_inspection_waypoints.json`: `24` patrol waypoints on 1F, 2F and 3F (Z includes the floor elevation), with `stair_transitions` pairs for the OSHA/GB-compliant `28.3° / 27.1°` solid closed-riser dog-leg staircase (`15.0 cm / 14.3 cm` risers × `27.9 cm` treads, `1.20 m` landings, baked-in `μ = 1.0` anti-slip `PhysicsMaterial`).
- **Pretrained Stair Policy & 720p RTX Videos:** Hosted on Hugging Face at [`checkpoints/002_go2_multistory_stairs/`](https://huggingface.co/datasets/Deep-Synth/Chemscape/tree/main/checkpoints/002_go2_multistory_stairs).

```bash
# 1. Download Scene 002 USD:
python scripts/download_scene.py --scene 002_multistory_batch_distillation_plant --usd-only

# 2. Fine-tune a stair-capable Unitree Go2 policy (4096 envs, 12-17.5 cm stairs):
./isaaclab.sh -p /path/to/Chemscape/training/go2_inspection/train_go2_stairs.py \
    --num_envs 4096 --max_iterations 180 --resume /path/to/official_rough_go2_checkpoint.pt

# 3. Run full 51-waypoint 3-story patrol + climb/descent verification in Scene 002 USD:
./isaaclab.sh -p /path/to/Chemscape/training/go2_inspection/eval_scene002_stairs.py \
    --usd downloads/scenes/002_multistory_batch_distillation_plant/plant_isaac.usd \
    --checkpoint downloads/checkpoints/002_go2_multistory_stairs/policy_actor.pt \
    --record
```
