<div align="center">

# Chemscape

**Realistic Virtual Chemical Plant Workshops for Training Humanoid & Industrial Inspection Robots**

*Procedural P&ID-to-3D Scene Generator & Open-Source Simulation-Ready Chemical Workshops (OpenUSD · NVIDIA Isaac Sim · glTF 2.0)*

[![License: MIT](https://img.shields.io/badge/License-MIT-0ea5e9.svg?style=flat-square)](LICENSE)
[![Hugging Face Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-CC199398%2FChemscape-1d4ed8.svg?style=flat-square)](https://huggingface.co/datasets/CC199398/Chemscape)
[![Live 3D Viewer](https://img.shields.io/badge/%F0%9F%A4%97%20Space-Interactive%203D%20Viewer-0284c7.svg?style=flat-square)](https://huggingface.co/spaces/CC199398/Chemscape)
[![Released Scenes](https://img.shields.io/badge/Released%20Workshops-2%20Scenes%20(001%20%26%20002)-0284c7.svg?style=flat-square)](#-released-virtual-chemical-workshops-2-scenes)
[![Isaac Sim](https://img.shields.io/badge/NVIDIA%20Isaac%20Sim-4.2%20%7C%204.5%20%7C%205.0+-0369a1.svg?style=flat-square)](#-quick-start-nvidia-isaac-sim)
[![Rusty Valve](https://img.shields.io/badge/Companion-Rusty%20Valve-1e40af.svg?style=flat-square)](https://github.com/rusty-valve/rusty-valve)

<p align="center">
  <img src="assets/001_preview_isaac.gif" alt="Chemscape Virtual Chemical Plant Workshop for Humanoid and Inspection Robot Training" width="88%">
</p>

</div>

---

## Mission: Real-World Chemical Workshops Built for Robot Training

**Chemscape** is an open-source **chemical plant scene generator** and growing dataset of **realistic, physics-ready virtual chemical workshops** specifically engineered for training **humanoid robots** and **industrial inspection robots** (quadrupeds, wheeled AMRs, and mobile manipulators).

Standard generative 3D rooms break down in Embodied AI training—pipes float in mid-air, walkways narrow into dead-end collision traps, and valves are placed at impossible heights or buried inside equipment. Every Chemscape workshop is procedurally synthesized from **industrial chemical process specs** and verified against **strict chemical-plant engineering codes**, turning real engineering standards directly into **physically grounded robot affordances**.

### Two Released Chemical Plant Training Bases (Single-Story Pilot + Three-Story Production)

Chemscape currently ships **2 complete, code-audited virtual chemical plant scenes** spanning two distinct industrial scales:

1. **Scene 001 (`001_resin_purification_pilot`)** — *Single-Story Fine-Chemical Resin Purification Pilot Workshop* (`17.0 × 10.0 × 4.4 m`): Compact pilot-scale skid with elevated steel platforms (`PLT1`–`PLT3`), 3-tier solvent drum gantry, `+2.36 m` portal pipe bridges, `30` valve/instrument anchors, and a pretrained Unitree Go2 inspection patrol checkpoint.
2. **Scene 002 (`002_multistory_batch_distillation_plant`)** — *Three-Story Batch Reaction, Vacuum Drying & Dual-Column Distillation Workshop* (`24.0 × 12.0 × 12.6 m`): Full-scale 3-level reinforced-concrete frame (`1F/2F/3F` solid slabs + OSHA/GB `28.3° / 27.1°` solid closed-riser dog-leg staircases with baked-in `μ = 1.0` anti-slip physics) with floor-penetrating jacketed batch reactors, gravity-fed horizontal vacuum rake dryers, dual cross-floor `5000 L` vacuum distillation columns, 10-pump oil-free vacuum station, `50` multi-floor valve/instrument anchors (`23` with verified humanoid standing poses, `9` chainwheel-operated), `956` static `UsdPhysics` colliders, and a **physics-verified Unitree Go2 3-story patrol & stair-traversal policy**.

---

## Released Virtual Chemical Workshops (2 Scenes)

Large 3D assets (`.usd`, `.glb`) are hosted on [Hugging Face Datasets (`CC199398/Chemscape`)](https://huggingface.co/datasets/CC199398/Chemscape) to keep this GitHub repository lightweight and fast to clone.

| Scene ID | Virtual Chemical Workshop | Stories | Footprint (m) | Equipment | Pipelines | Trainable Valve Anchors | Physics Colliders | Code Audit | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [`001_resin_purification_pilot`](scenes/001_resin_purification_pilot/README.md) | Fine-Chemical Resin Purification Pilot Workshop | `1F` | `17.0 × 10.0 × 4.4` | 19 | 37 (`162.8 m`) | 30 (`23` operable) | 361 | **100%** (`0` collisions) | ✅ **Released** |
| [`002_multistory_batch_distillation_plant`](scenes/002_multistory_batch_distillation_plant/README.md) | Three-Story Batch Reaction, Vacuum Drying & Dual-Column Distillation Workshop | `3F` | `24.0 × 12.0 × 12.6` | 42 | 117 (`593.3 m`) | 50 (`43` operable) | 956 | **100%** (`0` collisions) | ✅ **Released** |
| `003_battery_recycling_skid` | Hydrometallurgical Precipitation & 6-Column Ion Exchange | `1F` | — | — | — | — | — | — | 🔜 Upcoming |
| `004_bio_desulfurization_tower` | Biogas Desulfurization & Scrubber Workshop | `1F` | — | — | — | — | — | — | 🔜 Upcoming |
| `005_rto_thermal_oxidizer` | Regenerative Thermal Oxidizer (3-Chamber RTO) | `1F` | — | — | — | — | — | — | 🔜 Upcoming |

> **Inspect both workshops in your browser (zero install):** Open the interactive [Chemscape 3D Viewer Space](https://huggingface.co/spaces/CC199398/Chemscape) and switch between **Scene 001** and **Scene 002** (with 1F / 2F / 3F floor slicing) to inspect every equipment unit, pipeline service, valve Z-up coordinate, and engineering code audit.

### Visual Gallery: Scene 001 vs. Scene 002

| Scene 001 · Single-Story Resin Purification Pilot (`1F`) | Scene 002 · Three-Story Batch Reaction & Distillation Plant (`3F`) |
| :---: | :---: |
| <img src="assets/001_overview.png" alt="Scene 001 Overview" width="100%"> | <img src="assets/002_overview.png" alt="Scene 002 Three-Story Overview" width="100%"> |
| <img src="assets/001_gantry_bridge.png" alt="Scene 001 Gantry and Pipe Bridge" width="100%"> | <img src="assets/002_f2_dryers_distillation.png" alt="Scene 002 2F Vacuum Rake Dryers and Slurry Gate Valves" width="100%"> |

<p align="center">
  <img src="assets/002_f1_vacuum_station.png" alt="Scene 002 1F 10-Pump Oil-Free Vacuum Station and DN150 Manifold" width="88%">
</p>

---

### Built for Two Core Robotics Training Pipelines

| Target Robot Class | Supported Platforms | Ready-to-Train Tasks Across Scenes 001 & 002 | Engineered Physical Guarantees |
| :--- | :--- | :--- | :--- |
| **Humanoid Robots & Mobile Manipulators** | Unitree G1 / H1, Figure-class, mobile bimanual arms | Whole-body loco-manipulation, turning lever ball valves, handwheel gate valves (`D201/D202` slurry chutes), chainwheel valves, sampling-station operation, working on grated platforms & multi-story concrete decks | **`40` humanoid valve tasks with verified standing poses** (`17` in Scene 001 + `23` in Scene 002) plus `9` chainwheel valves in Scene 002 · Drop-in **[Rusty Valve](https://github.com/rusty-valve/rusty-valve)** torque-accurate articulated valve anchors |
| **Industrial Inspection Robots** | Unitree Go2, Boston Dynamics Spot, ANYmal, Nova Carter (AMR) | Single-story & multi-story factory patrol, staircase climbing (`1F→2F→3F`), LiDAR & visual SLAM in dense piping, navigation under pipe bridges, visual reading of rotameters (`FI-*`) & gauges, spill-bund monitoring | **`≥ 1.25 m`** (Scene 001) & **`3.25 m`** (Scene 002; continuous on 1F, hoistway bypass on 2F/3F) clear maintenance aisles · **`≥ 2.20 m`** overhead headroom · **`1,317`** total static `UsdPhysics` triangle-mesh colliders & **`0`** geometric collisions |

---

## Verified RL Training Showcases (NVIDIA Isaac Lab · RTX Rendering)

To validate that Chemscape's code-compliant virtual workshops work out-of-the-box for real robotics training, we verified Unitree Go2 policies in **both Scene 001 (single-story pilot)** and **Scene 002 (three-story production plant with dog-leg staircases)**:

### 1. Scene 002 — Three-Story Patrol & 112-Step Dog-Leg Stair Traversal (Isaac Lab 2.1.0)

Using a stair-capable Unitree Go2 PPO policy fine-tuned on `12–17.5 cm` stairs (`training/go2_inspection/train_go2_stairs.py`) directly inside Scene 002's unmodified `956`-collider OpenUSD stage (`plant_isaac.usd`, with `28.3° / 27.1°` closed-riser stairs & baked-in `μ = 1.0` anti-slip `UsdPhysics.MaterialAPI`):

- **Full Round-Trip 3-Story Mission**: **`51 / 51` waypoints (`100.0%`)** across `1F Patrol → 1F→2F Climb → 2F Rake Dryers (Hoistway Bypass) → 2F→3F Climb → 3F Reactor Deck → 3F→2F→1F Descent` (`175.1 s` sim time)
- **Stair-Climbing & Descent Reliability**: **`112` consecutive solid stair steps** (`56` ascending + `56` descending, `16.4 m` cumulative elevation `Z = 0.0 → 4.2 → 8.2 → 4.2 → 0.0 m`, peak torso `Z = 8.597 m`) + **`4` × `180°` landing U-turns** · **`0` falls** · **`0.0 N` peak base contact**
- **Pretrained Stair Checkpoint & 720p RTX Videos**: Hosted on [Hugging Face (`checkpoints/002_go2_multistory_stairs/`)](https://huggingface.co/datasets/CC199398/Chemscape/tree/main/checkpoints/002_go2_multistory_stairs)

<p align="center">
  <img src="assets/002_go2_multistory_strip.png" alt="Unitree Go2 Isaac Lab 3-Story Patrol and 112-Step Stair Climb/Descent Verification in Scene 002" width="92%">
</p>

### 2. Scene 001 — Periodic Diagonal-Trot Inspection Patrol (4,096 Envs · 41.3M Steps)

Trained an **industrial inspection Unitree Go2** (3D LiDAR + dual-lens optical/thermal PTZ head) in Scene 001 using a **2.0 Hz periodic diagonal-trot clock** (`training/go2_inspection/trot_env_cfg.py`) across **4,096 parallel environments (41.3M timesteps)**:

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

## Quick Start (NVIDIA Isaac Sim)

### 1. Clone this repository & install dependencies

```bash
git clone https://github.com/daiyuqing98/Chemscape.git
cd Chemscape
pip install -r requirements.txt
```

### 2. List & download Scene 001, Scene 002, or all workshops from Hugging Face

```bash
# List all available virtual workshops
python scripts/download_scene.py --list

# Download Scene 001 (Single-Story Pilot Plant)
python scripts/download_scene.py --scene 001_resin_purification_pilot

# Download Scene 002 (Three-Story Batch Reaction & Distillation Plant)
python scripts/download_scene.py --scene 002_multistory_batch_distillation_plant

# Or download all released workshops at once
python scripts/download_scene.py --all
```

Downloads `plant_isaac.usd` (`5.25 MB` for 001 / `6.80 MB` for 002), `plant.glb`, and full robot-affordance metadata into `./downloads/scenes/<scene_id>/`.

### 3. Launch in NVIDIA Isaac Sim (4.2 / 4.5 / 5.0+)

- **Scene 001 (Linux):**
  ```bash
  ~/.local/share/ov/pkg/isaac-sim-*/python.sh scripts/launch_isaac_sim.py \
      --scene 001_resin_purification_pilot \
      --robot go2 \
      --camera MainAisle_PipeBridge
  ```
- **Scene 002 (Linux):**
  ```bash
  ~/.local/share/ov/pkg/isaac-sim-*/python.sh scripts/launch_isaac_sim.py \
      --scene 002_multistory_batch_distillation_plant \
      --robot go2 \
      --camera MainAisle_PipeBridge
  ```
- **Windows (PowerShell):**
  ```powershell
  & "$env:LOCALAPPDATA\ov\pkg\isaac-sim-*\python.bat" scripts\launch_isaac_sim.py `
      --scene 002_multistory_batch_distillation_plant `
      --robot go2 `
      --camera MainAisle_PipeBridge
  ```
- **Training Humanoid Robots (Unitree G1 / H1, etc.):** Open `downloads/scenes/<scene_id>/plant_isaac.usd` directly in Isaac Sim (or launch with `--robot none`), then spawn your humanoid asset onto the 1F/2F/3F walkways directly in front of the valve banks.

CLI flags:
- `--robot`: `go2` (Unitree Go2 quadruped), `spot` (Boston Dynamics Spot), `carter` (Nova Carter AMR), or `none` (bring your own humanoid / custom robot)
- `--camera`: `Hero_Isometric`, `MainAisle_PipeBridge`, `Quadruped_EyeLevel_Walkway` (both scenes); plus Scene 001 (`SolventBay_Gantry`, `ResinColumn_Valves`) or Scene 002 (`Floor1_VacuumPumpStation`, `Floor2_Dryers_Distillation`, `Floor3_BatchReactors_ColdTraps`)
- `--headless`: Run headless for parallel RL / VLA training and cloud batch data collection

---

## Humanoid Manipulation: Valve Anchors & Rusty Valve Integration

Every OpenUSD workshop exports `/World/ChemScape_PilotPlant/Interactive_Valves_Anchors` with exact **Z-up meter poses** and structured manipulation metadata for every inline valve and instrument (`30` in Scene 001, `50` in Scene 002):

- `chemscape:valveTag` (e.g., `V-R0`, `V-SLR01`, `V-VP01`, `TV-R301`)
- `chemscape:deviceKind` (`ball`, `gate`, `control`, `drain`, `check`, `rota`)
- `chemscape:pipeline` (e.g., `PL-A00305`, `PL-SLR01`)
- `chemscape:dn` (nominal diameter in mm, e.g., `25`, `40`, `50`, `80`)
- `chemscape:floor` (`1`, `2`, or `3`) and `chemscape:ergoHeightM` (height above local floor or operator platform)

Inspect all manipulation/inspection targets locally without Isaac Sim:

```bash
python scripts/inspect_valves.py --scene 001_resin_purification_pilot
python scripts/inspect_valves.py --scene 002_multistory_batch_distillation_plant
python scripts/inspect_valves.py --scene 002_multistory_batch_distillation_plant --floor 2 --kind gate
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
    if kind in ("ball", "gate", "control"):
        print(f"{tag:10s} [{kind:7s}] -> Z-up ({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}) m")
```

---

## Robot Training Suite (Isaac Lab & Rusty Valve)

Ready-to-run training code and geometrically verified task configs live in [`training/`](training/README.md):

- **Unitree Go2 Inspection Patrol (`training/go2_inspection/`)**: Periodic 2.0 Hz diagonal-trot Isaac Lab RL environment (`trot_env_cfg.py`, **95.9% alternation match, 100% survival**) + multi-workshop PPO trainer (`train_go2_inspection.py`) + collision-free patrol waypoints and pretrained `model_419.pt` on Hugging Face.
- **Scene 002 configs (`training/configs/002_*.json`)**: `24` collision-checked multi-floor patrol waypoints (1F → 2F → 3F via the staircase) and `23` humanoid valve standing poses. These are geometry-verified only; no RL policy has been trained on Scene 002 yet.
- **Unitree G1 Humanoid Valve Manipulation (`training/humanoid_valves/`)**: Verified floor-standing poses (`configs/001_humanoid_valve_tasks.json`) + `mount_rusty_valves.py` to mount articulated `PhysicsRevoluteJoint` valves (or your **[Rusty Valve](https://github.com/rusty-valve/rusty-valve)** USD assets) and spawn Unitree G1 facing the target valve.

---

## Scene Generator Architecture & Open-Source Roadmap

Chemscape turns real chemical engineering specifications into diverse, Sim2Real-ready training workshops:

```text
2D P&ID & Equipment Spec ──▶ Multi-Story Spatial Layout & Code Compliance Engine
                         ──▶ Orthogonal SE(3) Auto-Piping & Structural Support Synthesis
                         ──▶ OpenUSD / glTF / WebGL Export (Isaac Sim + Humanoid & Inspection Targets)
```

- ✅ **Released now**:
  - **Scene `001_resin_purification_pilot`** (1F fine-chemical pilot workshop, `.usd`, `.glb`, metadata, audit report)
  - **Scene `002_multistory_batch_distillation_plant`** (3F solid-slab batch reaction, vacuum drying & dual-column distillation workshop, `.usd`, `.glb`, metadata, MTO BOM, audit report)
  - Multi-scene downloader & Isaac Sim launcher, valve affordance inspector, and `scripts/export_isaac_usd.py` (`glTF → Z-up Isaac Sim OpenUSD` exporter)
- 🔜 **Next releases**: More P&ID-generated virtual chemical workshops (hydrometallurgical battery recycling skids, biogas scrubbers, RTO units), MuJoCo MJCF exports, randomized workshop topologies for Sim2Real domain randomization, and modular generator components.

---

## Repository Structure

```text
Chemscape/
├── README.md
├── LICENSE                            # MIT
├── requirements.txt
├── scenes_index.json                  # Master catalog of all released virtual workshops (001 & 002)
├── assets/                            # Lightweight preview renders & GIFs for Scenes 001 & 002
├── scripts/
│   ├── download_scene.py              # Download one or all workshops from Hugging Face
│   ├── launch_isaac_sim.py            # Multi-scene Isaac Sim launcher + robot spawner
│   ├── inspect_valves.py              # Inspect SE(3) valve affordances & inspection targets
│   └── export_isaac_usd.py            # Convert Chemscape plant.glb + meta -> Isaac Sim OpenUSD
├── training/
│   ├── README.md                      # Isaac Lab Go2 inspection & G1 humanoid training guide
│   ├── configs/                       # Patrol waypoints & humanoid stance poses (001_*.json, 002_*.json)
│   ├── go2_inspection/                # Unitree Go2 Isaac Lab RL env + rsl_rl PPO trainer
│   └── humanoid_valves/               # Articulated valve mounting (Rusty Valve) + Unitree G1 spawn
└── scenes/
    ├── 001_resin_purification_pilot/
    │   ├── README.md                  # Scene 001 spec, robot zones & OpenUSD stage hierarchy
    │   ├── scene_meta.json            # 19 equipment, 37 pipelines, nozzles, bounding boxes
    │   ├── valve_anchors.json         # 30 valve/instrument coordinates (Z-up & Y-up)
    │   └── rules_report.json          # 22-check engineering & robot-affordance audit (100%)
    └── 002_multistory_batch_distillation_plant/
        ├── README.md                  # Scene 002 3-story spec, robot zones & OpenUSD hierarchy
        ├── scene_meta.json            # 42 equipment, 117 pipelines, 3 floors, bounding boxes
        ├── valve_anchors.json         # 50 multi-floor valve/instrument coordinates (Z-up & Y-up)
        ├── rules_report.json          # 15-check multi-story engineering & collision audit (100%)
        └── mto.csv                    # 123-row English Material Take-Off (BOM)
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
