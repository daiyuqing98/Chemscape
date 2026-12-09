<div align="center">

# Chemscape

**Realistic Virtual Chemical Plant Workshops for Training Humanoid & Industrial Inspection Robots**

*Procedural P&ID-to-3D Scene Generator & Open-Source Simulation-Ready Chemical Workshops (OpenUSD · NVIDIA Isaac Sim · glTF 2.0)*

[![License: MIT](https://img.shields.io/badge/License-MIT-0ea5e9.svg?style=flat-square)](LICENSE)
[![Hugging Face Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-CC199398%2FChemscape-1d4ed8.svg?style=flat-square)](https://huggingface.co/datasets/CC199398/Chemscape)
[![Live 3D Viewer](https://img.shields.io/badge/%F0%9F%A4%97%20Space-Interactive%203D%20Viewer-0284c7.svg?style=flat-square)](https://huggingface.co/spaces/CC199398/Chemscape)
[![Isaac Sim](https://img.shields.io/badge/NVIDIA%20Isaac%20Sim-4.2%20%7C%204.5%20%7C%205.0+-0369a1.svg?style=flat-square)](#-quick-start-nvidia-isaac-sim)
[![Rusty Valve](https://img.shields.io/badge/Companion-Rusty%20Valve-1e40af.svg?style=flat-square)](https://github.com/rusty-valve/rusty-valve)

<p align="center">
  <img src="assets/001_preview_isaac.gif" alt="Chemscape Virtual Chemical Plant Workshop for Humanoid and Inspection Robot Training" width="88%">
</p>

</div>

---

## Mission: Real-World Chemical Workshops Built for Robot Training

**Chemscape** is an open-source **chemical plant scene generator** and growing library of **realistic, physics-ready virtual chemical workshops** specifically engineered for training **humanoid robots** and **industrial inspection robots** (quadrupeds, wheeled AMRs, and mobile manipulators).

Standard generative 3D rooms break down in Embodied AI training—pipes float in mid-air, walkways narrow into dead-end collision traps, and valves are placed at impossible heights or buried inside equipment. Every Chemscape workshop is procedurally synthesized from **real 2D industrial P&IDs** and verified against **22 hard/soft chemical-plant engineering codes**, turning real engineering standards directly into **physically grounded robot affordances**:

### Built for Two Core Robotics Training Pipelines

| Target Robot Class | Supported Platforms | Ready-to-Train Tasks in Chemscape Workshops | Engineered Physical Guarantees |
| :--- | :--- | :--- | :--- |
| **Humanoid Robots & Mobile Manipulators** | Unitree G1 / H1, Figure-class, mobile bimanual arms | Whole-body loco-manipulation, turning manual ball valves (lever/handwheel), sampling-station operation, climbing/working alongside grated steel platforms (`PLT1`–`PLT3`) | **`23/23` manual valves inside `0.7–1.6 m`** human-ergonomic SE(3) workspace · **`≤ 400 mm`** reach from platform edges · **`≥ 100 mm`** adjacent handle clearance · Drop-in **[Rusty Valve](https://github.com/rusty-valve/rusty-valve)** torque-accurate articulated valve anchors |
| **Industrial Inspection Robots** | Unitree Go2, Boston Dynamics Spot, ANYmal, Nova Carter (AMR) | Autonomous factory patrol, LiDAR & visual SLAM in dense piping, obstacle-aware navigation under pipe bridges, visual reading of rotameters (`FI-1`–`FI-3`), leak/spill-bund monitoring | **`≥ 1.25 m`** clear maintenance aisles · **`+2.36 m` (`≥ 2.20 m` spec)** overhead pipe-bridge headroom · **`0`** ceiling hanger rods · **`361`** full static `UsdPhysics` triangle-mesh colliders & **`0`** geometric collisions |

<p align="center">
  <img src="assets/001_gantry_bridge.png" alt="Code-Compliant Geometry and Robot Affordances" width="96%">
</p>

---

## Verified RL Training Showcase (NVIDIA Isaac Lab · RTX Path Tracing)

To validate that Chemscape's code-compliant virtual workshops work out-of-the-box for real robotics training, we trained an **industrial inspection Unitree Go2** (equipped with a 3D LiDAR + dual-lens optical/thermal PTZ camera head) using a **2.0 Hz periodic diagonal-trot clock** (`training/go2_inspection/trot_env_cfg.py`) across **4,096 parallel environments (41.3M timesteps)**:

- **Diagonal Trot Alternation Match**: **`95.9%`** (`FL+RR` alternating crisply with `FR+RL` at `10.0–10.8 cm` peak swing foot clearance, zero floor skating)
- **Upright Industrial Posture**: **`0.37–0.39 m`** steady torso height · **`100.0%` episode survival** (`1000 / 1000` steps) · **`0` collisions** passing beneath the `+2.36 m` portal pipe bridge (`GNT2`)
- **Pretrained Checkpoint & 1080p RTX Videos**: Hosted on [Hugging Face (`checkpoints/001_go2_diagonal_trot/`)](https://huggingface.co/datasets/CC199398/Chemscape/tree/main/checkpoints/001_go2_diagonal_trot)

<p align="center">
  <img src="assets/001_go2_trot_patrol_rtx.gif" alt="Trained Unitree Go2 Industrial Inspection Patrol in Chemscape (NVIDIA Isaac Sim RTX)" width="88%">
</p>

<p align="center">
  <img src="assets/001_go2_trot_4frame.png" alt="4-Frame Alternating Diagonal Trot Gait Verification (FL+RR vs FR+RL 10cm Foot Clearance)" width="88%">
</p>

---

## Generated Virtual Chemical Workshops

Large 3D assets (`.usd`, `.glb`) are hosted on [Hugging Face Datasets](https://huggingface.co/datasets/CC199398/Chemscape) to keep this GitHub repository lightweight and fast to clone.

| Scene ID | Virtual Chemical Workshop | Footprint (m) | Equipment | Pipelines | Trainable Valve Anchors | Code Audit | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| [`001_resin_purification_pilot`](scenes/001_resin_purification_pilot/README.md) | Fine-Chemical Resin Purification Pilot Workshop | `17.0 × 10.0 × 4.4` | 19 | 37 (`162.8 m`) | 30 (`23` manual) | **100%** (`0` collisions) | ✅ **Released** |
| `002_distillation_column_farm` | Multi-Column Distillation & Dual-Tier Pipe Rack | — | — | — | — | — | 🔜 Upcoming |
| `003_battery_recycling_skid` | Hydrometallurgical Precipitation & 6-Column Ion Exchange | — | — | — | — | — | 🔜 Upcoming |
| `004_bio_desulfurization_tower` | Biogas Desulfurization & Scrubber Workshop | — | — | — | — | — | 🔜 Upcoming |
| `005_rto_thermal_oxidizer` | Regenerative Thermal Oxidizer (3-Chamber RTO) | — | — | — | — | — | 🔜 Upcoming |

> **Inspect the workshop in your browser (zero install):** Open the interactive [Chemscape 3D Viewer Space](https://huggingface.co/spaces/CC199398/Chemscape) to orbit the workshop, inspect every robot-reachable valve's Z-up coordinates, toggle pipeline services, and audit all 22 engineering constraints.

<p align="center">
  <img src="assets/001_overview.png" alt="Interactive WebGL Overview and Code Audit" width="96%">
</p>

---

## Quick Start (NVIDIA Isaac Sim)

### 1. Clone this repository & install dependencies

```bash
git clone https://github.com/daiyuqing98/Chemscape.git
cd Chemscape
pip install -r requirements.txt
```

### 2. Download Virtual Workshop 001 from Hugging Face

```bash
python scripts/download_scene.py --scene 001_resin_purification_pilot
```

Downloads `plant_isaac.usd` (`5.25 MB`), `plant.glb` (`16.25 MB`), and full robot-affordance metadata into `./downloads/scenes/001_resin_purification_pilot/`.

### 3. Launch in NVIDIA Isaac Sim (4.2 / 4.5 / 5.0+)

- **Linux:**
  ```bash
  ~/.local/share/ov/pkg/isaac-sim-*/python.sh scripts/launch_isaac_sim.py \
      --scene 001_resin_purification_pilot \
      --robot go2 \
      --camera MainAisle_PipeBridge
  ```
- **Windows (PowerShell):**
  ```powershell
  & "$env:LOCALAPPDATA\ov\pkg\isaac-sim-*\python.bat" scripts\launch_isaac_sim.py `
      --scene 001_resin_purification_pilot `
      --robot go2 `
      --camera MainAisle_PipeBridge
  ```
- **Training Humanoid Robots (Unitree G1 / H1, etc.):** Open `downloads/scenes/001_resin_purification_pilot/plant_isaac.usd` directly in Isaac Sim (or launch with `--robot none`), then spawn your humanoid asset onto the main walkway (`X=8.2, Y=3.55, Z=0.0`) or directly in front of the resin column (`A003`) and solvent bay (`D001`–`D005`) valve banks.

CLI flags:
- `--robot`: `go2` (Unitree Go2 quadruped), `spot` (Boston Dynamics Spot), `carter` (Nova Carter AMR), or `none` (bring your own humanoid / custom robot)
- `--camera`: `Hero_Isometric`, `MainAisle_PipeBridge`, `SolventBay_Gantry`, `ResinColumn_Valves`, `Quadruped_EyeLevel_Walkway`
- `--headless`: Run headless for parallel RL / VLA training and cloud batch data collection

---

## Humanoid Manipulation: Valve Anchors & Rusty Valve Integration

Every OpenUSD workshop exports `/World/ChemScape_PilotPlant/Interactive_Valves_Anchors` with exact **Z-up meter poses** and structured manipulation metadata for every inline valve and instrument:

- `chemscape:valveTag` (e.g., `V-R0`, `V-MW`, `V-T1`)
- `chemscape:deviceKind` (`ball`, `drain`, `check`, `rota`)
- `chemscape:pipeline` (e.g., `PL-A00305`)
- `chemscape:dn` (nominal diameter in mm, e.g., `25`)
- `chemscape:ergoHeightM` (height above floor or operator platform, `0.70–1.60 m`)

Inspect all 30 manipulation/inspection targets locally without Isaac Sim:

```bash
python scripts/inspect_valves.py --scene 001_resin_purification_pilot
```

Or iterate them directly in Isaac Sim to swap in torque-calibrated, articulated `PhysicsRevoluteJoint` valves from **[Rusty Valve](https://github.com/rusty-valve/rusty-valve)** for humanoid RL / VLA policy training:

```python
import omni.usd
from pxr import UsdGeom

stage = omni.usd.get_context().get_stage()
root = stage.GetPrimAtPath("/World/ChemScape_PilotPlant/Interactive_Valves_Anchors")
for prim in root.GetChildren():
    tag = prim.GetAttribute("chemscape:valveTag").Get()
    kind = prim.GetAttribute("chemscape:deviceKind").Get()
    pos = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0).ExtractTranslation()
    if kind == "ball":
        print(f"{tag:8s} -> Z-up ({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}) m")
```

---

## Robot Training Suite (Isaac Lab & Rusty Valve)

Ready-to-run training code and geometrically verified task configs live in [`training/`](training/README.md):

- **Unitree Go2 Inspection Patrol (`training/go2_inspection/`)**: Periodic 2.0 Hz diagonal-trot Isaac Lab RL environment (`trot_env_cfg.py`, **95.9% alternation match, 100% survival**) + multi-workshop PPO trainer (`train_go2_inspection.py`) + 10 collision-free patrol waypoints (`min clearance ≥ 0.49 m`) and pretrained `model_419.pt` on Hugging Face.
- **Unitree G1 Humanoid Valve Manipulation (`training/humanoid_valves/`)**: Verified floor-standing poses for all 17 ground-level manual ball valves (`configs/001_humanoid_valve_tasks.json`) + `mount_rusty_valves.py` to mount articulated `PhysicsRevoluteJoint` valves (or your **[Rusty Valve](https://github.com/rusty-valve/rusty-valve)** USD assets) and spawn Unitree G1 facing the target valve.

---

## Scene Generator Architecture & Open-Source Roadmap

Chemscape turns real chemical engineering specifications into diverse, Sim2Real-ready training workshops:

```text
2D P&ID & Equipment Spec ──▶ Spatial Layout & Rules Engine (22 Hard/Soft Engineering Constraints)
                         ──▶ Orthogonal SE(3) Auto-Piping & Floor-Gantry Support Synthesis
                         ──▶ OpenUSD / glTF / WebGL Export (Isaac Sim + Humanoid & Inspection Targets)
```

- ✅ **Released now**: Virtual Workshop `001_resin_purification_pilot` (`.usd`, `.glb`, metadata, audit report), multi-scene downloader & Isaac Sim launcher, valve affordance inspector, and `scripts/export_isaac_usd.py` (`glTF → Z-up Isaac Sim OpenUSD` exporter).
- 🔜 **Next releases**: More P&ID-generated virtual chemical workshops (distillation column farms, battery recycling skids, biogas scrubbers, RTO units), MuJoCo MJCF exports, randomized workshop topologies for Sim2Real domain randomization, and modular generator components.

---

## Repository Structure

```text
Chemscape/
├── README.md
├── LICENSE                            # MIT
├── requirements.txt
├── scenes_index.json                  # Master catalog of all released virtual workshops
├── assets/                            # Lightweight preview renders & GIFs
├── scripts/
│   ├── download_scene.py              # Download one or all workshops from Hugging Face
│   ├── launch_isaac_sim.py            # Multi-scene Isaac Sim launcher + robot spawner
│   ├── inspect_valves.py              # Inspect SE(3) valve affordances & inspection targets
│   └── export_isaac_usd.py            # Convert Chemscape plant.glb + meta -> Isaac Sim OpenUSD
├── training/
│   ├── README.md                      # Isaac Lab Go2 inspection & G1 humanoid training guide
│   ├── configs/                       # Collision-free patrol waypoints & humanoid stance poses
│   ├── go2_inspection/                # Unitree Go2 Isaac Lab RL env + rsl_rl PPO trainer
│   └── humanoid_valves/               # Articulated valve mounting (Rusty Valve) + Unitree G1 spawn
└── scenes/
    └── 001_resin_purification_pilot/
        ├── README.md                  # Workshop spec, robot zones & OpenUSD stage hierarchy
        ├── scene_meta.json            # Equipment, pipelines, nozzles, bounding boxes
        ├── valve_anchors.json         # 30 valve/instrument coordinates (Z-up & Y-up)
        └── rules_report.json          # 22-check engineering & robot-affordance audit
```

---

## Citation

If you use **Chemscape** in humanoid robotics, industrial inspection, Sim2Real benchmarks, or world-model research, please cite:

```bibtex
@misc{chemscape_2026,
  title        = {Chemscape: Realistic Virtual Chemical Plant Workshops and Procedural Scene Generator for Training Humanoid and Inspection Robots},
  author       = {Dai, Yuqing and Chemscape Contributors},
  year         = {2026},
  howpublished = {\url{https://github.com/daiyuqing98/Chemscape}},
  note         = {Dataset hosted at https://huggingface.co/datasets/CC199398/Chemscape}
}
```

## License

Released under the [MIT License](LICENSE). All released virtual chemical workshops (`.usd`, `.glb`), structured metadata, and scripts are free for academic and commercial robotics training.
