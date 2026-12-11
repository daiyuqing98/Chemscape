# Chemscape Robot Training Suite (NVIDIA Isaac Lab / Isaac Sim)

Ready-to-run training configurations and assembly scripts for training **industrial inspection robots (Unitree Go2 / Spot / Nova Carter)** and **humanoid robots (Unitree G1 / H1)** inside Chemscape's code-compliant virtual chemical workshops.

> **Hardware Requirement:** NVIDIA RTX GPU on Linux (e.g., local workstation or cloud RTX 4090 / L40S on NVIDIA Brev / AutoDL / RunPod) with **NVIDIA Isaac Sim 4.5 / 5.0+** and **NVIDIA Isaac Lab**.

---

## Directory Layout

```text
training/
├── README.md
├── configs/
│   ├── 001_inspection_waypoints.json      # 10 verified collision-free patrol waypoints (clr >= 0.49 m)
│   ├── 001_humanoid_valve_tasks.json      # 17 floor-accessible manual ball valves + verified standing poses
│   ├── 002_inspection_waypoints.json      # 24 multi-floor (1F->2F->3F) patrol waypoints, stair transitions (geometry-verified)
│   └── 002_humanoid_valve_tasks.json      # 23 floor-operable ball/gate/control valves + standing poses (geometry-verified)
├── go2_inspection/
│   ├── chemscape_go2_env_cfg.py           # Isaac Lab ManagerBasedRLEnvCfg (Unitree Go2 + RayCaster LiDAR)
│   └── train_go2_inspection.py            # Preview, rsl_rl PPO parallel training, and checkpoint playback
└── humanoid_valves/
    └── mount_rusty_valves.py              # Mount articulated 90° lever valves (or Rusty Valve USDs) & spawn Unitree G1
```

---

## Track 1: Industrial Inspection Robot (Unitree Go2 in Isaac Lab)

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
- Checkpoints save every 50 iterations under `logs/rsl_rl/chemscape_go2/`.

### 4. Evaluate & Record Video

```bash
./isaaclab.sh -p /path/to/Chemscape/training/go2_inspection/train_go2_inspection.py \
    --mode play \
    --checkpoint logs/rsl_rl/chemscape_go2/model_500.pt
```

---

## Track 2: Humanoid Valve Manipulation (Unitree G1 + Rusty Valve)

All 17 ground-accessible manual ball valves in `001_resin_purification_pilot` have pre-verified collision-free humanoid standing poses (`0.55 m` offset, facing the valve stem) in [configs/001_humanoid_valve_tasks.json](configs/001_humanoid_valve_tasks.json).

**Recommended Tier-1 Open-Space Starter Valves:**
- `V-T007` (`z = +1.20 m`, `0.72 m` open standing clearance — Washing Vessel feed valve)
- `V-M` (`z = +1.56 m`, `0.69 m` clearance — Outlet header valve)
- `V-M1'` (`z = +1.14 m`, `0.66 m` clearance — Methanol drum A outlet)
- `V-MW` (`z = +1.20 m`, `0.47 m` clearance — Sampling valve)

### Mount Articulated Valves & Spawn Unitree G1

```bash
# Built-in 90° RevoluteJoint test lever valve + Unitree G1 standing at verified pose:
~/.local/share/ov/pkg/isaac-sim-*/python.sh training/humanoid_valves/mount_rusty_valves.py \
    --target-valve V-T007 \
    --spawn-g1 \
    --save-usd downloads/scenes/001_resin_purification_pilot/plant_humanoid_VT007.usd

# Or mount your torque-calibrated Rusty Valve USD asset onto all 6 Tier-1 valves:
~/.local/share/ov/pkg/isaac-sim-*/python.sh training/humanoid_valves/mount_rusty_valves.py \
    --all-tier1 \
    --valve-usd /path/to/rusty-valve/assets/ball_valve_dn25.usd \
    --spawn-g1
```

Once assembled, export the saved stage (`plant_humanoid_VT007.usd`) directly into your Isaac Lab humanoid manipulation environment or collect teleoperation / IK demonstrations into **LeRobot** format for ACT / Diffusion Policy / VLA fine-tuning.

---

## Scene 002 (Three-Story Plant): Geometry-Verified Configs

Scene `002_multistory_batch_distillation_plant` ships two task configs generated from a per-floor occupancy-grid analysis. That analysis covers equipment, pipes, valves, columns, rooms, safety showers and floor openings in the `0–1.9 m` body band above each slab.

- `configs/002_inspection_waypoints.json`: `24` patrol waypoints on 1F, 2F and 3F (Z includes the floor elevation), with `stair_transitions` pairs for the dog-leg staircase. Every waypoint has `min_clearance_m` and is connected to the stair arrival point for a `0.35 m` body radius. On 2F/3F the route bypasses the railed central hoistway through the south bay.
- `configs/002_humanoid_valve_tasks.json`: `23` standing poses (position + yaw facing the valve) for every ball / gate / control valve that can be operated from the floor. Chainwheel valves (`9`) are listed separately. `11` rear-access valves are excluded because no collision-free pose connects to the walkways.

```bash
# Humanoid valve task in Scene 002 (stand height follows the valve's floor: 1F / 2F / 3F)
~/.local/share/ov/pkg/isaac-sim-*/python.sh training/humanoid_valves/mount_rusty_valves.py \
    --scene 002_multistory_batch_distillation_plant --spawn-g1
```

> **Status:** Geometry-verified only. The Go2 PPO trainer and pretrained checkpoint currently target Scene 001; multi-floor RL training (including stair traversal) on Scene 002 has not been run yet.
