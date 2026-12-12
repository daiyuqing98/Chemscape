<div align="center">

# Chemscape

**Realistic Virtual Chemical Plant Workshops for Industrial Inspection Robot Training**

*Procedural P&ID-to-3D Scene Generator & Open-Source Simulation-Ready Chemical Workshops (OpenUSD · NVIDIA Isaac Sim · glTF 2.0)*

[![DeepSynth](https://img.shields.io/badge/DeepSynth-HF%20Organization-1e40af.svg?style=flat-square)](https://huggingface.co/Deep-Synth)
[![License: MIT](https://img.shields.io/badge/License-MIT-0ea5e9.svg?style=flat-square)](LICENSE)
[![Hugging Face Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-Deep-Synth%2FChemscape-1d4ed8.svg?style=flat-square)](https://huggingface.co/datasets/Deep-Synth/Chemscape)
[![Live 3D Viewer](https://img.shields.io/badge/%F0%9F%A4%97%20Space-Interactive%203D%20Viewer-0284c7.svg?style=flat-square)](https://huggingface.co/spaces/Deep-Synth/Chemscape)
[![Released Scenes](https://img.shields.io/badge/Released%20Workshops-2%20Scenes%20(001%20%26%20002)-0284c7.svg?style=flat-square)](#-released-virtual-chemical-workshops-2-scenes)
[![Isaac Sim](https://img.shields.io/badge/NVIDIA%20Isaac%20Sim-4.2%20%7C%204.5%20%7C%205.0+-0369a1.svg?style=flat-square)](#-quick-start-nvidia-isaac-sim)

<p align="center">
  <img src="assets/001_preview_isaac.gif" alt="Chemscape Virtual Chemical Plant Workshop for Industrial Inspection Robot Training" width="88%">
</p>

</div>

> **Part of [DeepSynth](https://huggingface.co/Deep-Synth)** — Chemscape focuses on standards-compliant chemical plant scene generation. For contact-rich interactive valve models (with torque/resistance curves), manipulation benchmarks, and robot exams, see our sister project **[Rusty Valve](https://github.com/rusty-valve/rusty-valve)**.

---

## Mission: Real-World Chemical Workshops Built for Robot Inspection & Navigation

**Chemscape** is an open-source **chemical plant scene generator** and growing dataset of **realistic, physics-ready virtual chemical workshops** engineered for training **industrial inspection robots** (quadrupeds such as Unitree Go2 / Spot / ANYmal and wheeled AMRs).

Standard generative 3D rooms break down in Embodied AI training—pipes float in mid-air, walkways narrow into dead-end collision traps, and stairs or clearances fail real physical traversal. Every Chemscape workshop is procedurally synthesized from **industrial chemical process specs** and verified against **strict chemical-plant engineering codes**, turning real engineering standards directly into **physically grounded simulation environments**.

### Two Released Chemical Plant Training Bases (Single-Story Pilot + Three-Story Production)

Chemscape currently ships **2 complete, code-audited virtual chemical plant scenes** spanning two distinct industrial scales, both physics-verified with **Unitree Go2** patrol policies in NVIDIA Isaac Lab:

1. **Scene 001 (`001_resin_purification_pilot`)** — *Single-Story Fine-Chemical Resin Purification Pilot Workshop* (`17.0 × 10.0 × 4.4 m`): Compact pilot-scale skid with elevated steel platforms (`PLT1`–`PLT3`), 3-tier solvent drum gantry, `+2.36 m` portal pipe bridges, `30` inline valve/instrument anchors, and a pretrained Unitree Go2 periodic diagonal-trot patrol checkpoint.
2. **Scene 002 (`002_multistory_batch_distillation_plant`)** — *Three-Story Batch Reaction, Vacuum Drying & Dual-Column Distillation Workshop* (`24.0 × 12.0 × 12.6 m`): Full-scale 3-level reinforced-concrete frame (`1F/2F/3F` solid slabs + OSHA/GB `28.3° / 27.1°` solid closed-riser dog-leg staircases with baked-in `μ = 1.0` anti-slip physics) with floor-penetrating jacketed batch reactors, gravity-fed horizontal vacuum rake dryers, dual cross-floor `5000 L` vacuum distillation columns, 10-pump oil-free vacuum station, `50` multi-floor valve/instrument anchors, `956` static `UsdPhysics` colliders, and a **physics-verified Unitree Go2 3-story patrol & stair-traversal policy**.

---

## Released Virtual Chemical Workshops (2 Scenes)

Large 3D assets (`.usd`, `.glb`) and pretrained checkpoints are hosted on [Hugging Face Datasets (`Deep-Synth/Chemscape`)](https://huggingface.co/datasets/Deep-Synth/Chemscape) to keep this GitHub repository lightweight and fast to clone.

| Scene ID | Virtual Chemical Workshop | Stories | Footprint (m) | Equipment | Pipelines | Valve & Instrument Anchors | Physics Colliders | Code Audit | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [`001_resin_purification_pilot`](scenes/001_resin_purification_pilot/README.md) | Fine-Chemical Resin Purification Pilot Workshop | `1F` | `17.0 × 10.0 × 4.4` | 19 | 37 (`162.8 m`) | 30 | 361 | **100%** (`0` collisions) | ✅ **Released** |
| [`002_multistory_batch_distillation_plant`](scenes/002_multistory_batch_distillation_plant/README.md) | Three-Story Batch Reaction, Vacuum Drying & Dual-Column Distillation Workshop | `3F` | `24.0 × 12.0 × 12.6` | 42 | 117 (`593.3 m`) | 50 | 956 | **100%** (`0` collisions) | ✅ **Released** |
| `003_battery_recycling_skid` | Hydrometallurgical Precipitation & 6-Column Ion Exchange | `1F` | — | — | — | — | — | — | 🔜 Upcoming |
| `004_bio_desulfurization_tower` | Biogas Desulfurization & Scrubber Workshop | `1F` | — | — | — | — | — | — | 🔜 Upcoming |
| `005_rto_thermal_oxidizer` | Regenerative Thermal Oxidizer (3-Chamber RTO) | `1F` | — | — | — | — | — | — | 🔜 Upcoming |

> **Inspect both workshops in your browser (zero install):** Open the interactive [Chemscape 3D Viewer Space](https://huggingface.co/spaces/Deep-Synth/Chemscape) and switch between **Scene 001** and **Scene 002** (with 1F / 2F / 3F floor slicing) to inspect every equipment unit, pipeline service, valve/instrument Z-up coordinate, and engineering code audit.

### Visual Gallery: Scene 001 vs. Scene 002

| Scene 001 · Single-Story Resin Purification Pilot (`1F`) | Scene 002 · Three-Story Batch Reaction & Distillation Plant (`3F`) |
| :---: | :---: |
| <img src="assets/001_overview.png" alt="Scene 001 Overview" width="100%"> | <img src="assets/002_overview.png" alt="Scene 002 Three-Story Overview" width="100%"> |
| <img src="assets/001_gantry_bridge.png" alt="Scene 001 Gantry and Pipe Bridge" width="100%"> | <img src="assets/002_f2_dryers_distillation.png" alt="Scene 002 2F Vacuum Rake Dryers and Slurry Gate Valves" width="100%"> |

<p align="center">
  <img src="assets/002_f1_vacuum_station.png" alt="Scene 002 1F 10-Pump Oil-Free Vacuum Station and DN150 Manifold" width="88%">
</p>

---

### Engineered Physical Guarantees for Industrial Inspection Robots

| Supported Platforms | Ready-to-Train Tasks Across Scenes 001 & 002 | Engineered Physical Guarantees |
| :--- | :--- | :--- |
| **Quadrupeds & Wheeled AMRs** (Unitree Go2, Boston Dynamics Spot, ANYmal, Nova Carter) | Single-story & multi-story factory patrol, dog-leg staircase climbing & descent (`1F→2F→3F→2F→1F`), LiDAR & visual SLAM in dense piping, navigation under portal pipe bridges, visual reading of rotameters (`FI-*`) & gauges, spill-bund monitoring | **`≥ 1.25 m`** (Scene 001) & **`3.25 m`** (Scene 002; continuous on 1F, hoistway bypass on 2F/3F) clear maintenance aisles · **`≥ 2.20 m`** overhead headroom · **`28.3° / 27.1°`** solid closed-riser stairs (`μ = 1.0`) · **`1,317`** total static `UsdPhysics` triangle-mesh colliders & **`0`** geometric collisions |

---

## Verified Quadruped Inspection RL Showcases (NVIDIA Isaac Lab · RTX Rendering)

To validate that Chemscape's code-compliant virtual workshops work out-of-the-box for real robotics training, we verified **Unitree Go2** inspection policies in **both Scene 001 (single-story pilot)** and **Scene 002 (three-story production plant with dog-leg staircases)**:

### 1. Scene 002 — Three-Story Patrol & 112-Step Dog-Leg Stair Traversal (1080p RTX Path Tracing)

Using a stair-capable **industrial inspection Unitree Go2** (equipped with ChemScape's dual-lens optical/thermal camera head + 3D LiDAR turret) fine-tuned on `12–17.5 cm` stairs (`training/go2_inspection/train_go2_stairs.py`) directly inside Scene 002's unmodified `956`-collider OpenUSD stage (`plant_isaac.usd`, with `28.3° / 27.1°` closed-riser stairs, safety-yellow anti-slip nosings & baked-in `μ = 1.0` `UsdPhysics.MaterialAPI`):

- **Full Round-Trip 3-Story Mission**: **`51 / 51` waypoints (`100.0%`)** across `1F Patrol → 1F→2F Climb → 2F Rake Dryers (Hoistway Bypass) → 2F→3F Climb → 3F Reactor Deck → 3F→2F→1F Descent` (`187.6 s` sim time)
- **Athletic Stair-Climbing & Descent Posture**: **`112` consecutive solid stair steps** (`56` ascending + `56` descending, `16.4 m` cumulative elevation `Z = 0.0 → 4.2 → 8.2 → 4.2 → 0.0 m`, peak torso `Z = 8.59 m`) + **`4` × `180°` landing U-turns** · **`3.24°`** mean hip abduction on stairs (tucked, zero-splay upright gait) · **`0` falls** · **`0.0 N` peak base contact**
- **Pretrained Stair Checkpoint & 1080p RTX Path-Traced Videos**: Hosted on [Hugging Face (`checkpoints/002_go2_multistory_stairs/`)](https://huggingface.co/datasets/Deep-Synth/Chemscape/tree/main/checkpoints/002_go2_multistory_stairs) (zero-blank stair highlights + smooth front-3/4 patrol movies)

<p align="center">
  <img src="assets/002_go2_stairs_rtx.gif" alt="Unitree Go2 Climbing and Descending Scene 002 Dog-Leg Industrial Stairs (1080p RTX Path Tracing)" width="88%">
</p>

<p align="center">
  <img src="assets/002_go2_4frame_hero_1080p.png" alt="Unitree Go2 with Dual-Camera and LiDAR Inspection Turret Climbing and Descending Scene 002 Stairs (1080p RTX Path Tracing)" width="92%">
</p>

<p align="center">
  <img src="assets/002_go2_multistory_strip.png" alt="6-Stage Unitree Go2 3-Story Patrol and 112-Step Stair Climb/Descent Verification in Scene 002 (1080p RTX)" width="92%">
</p>

### 2. Scene 001 — Periodic Diagonal-Trot Inspection Patrol (4,096 Envs · 41.3M Steps)

Trained an **industrial inspection Unitree Go2** (3D LiDAR + dual-lens optical/thermal PTZ head) in Scene 001 using a **2.0 Hz periodic diagonal-trot clock** (`training/go2_inspection/trot_env_cfg.py`) across **4,096 parallel environments (41.3M timesteps)**:

- **Diagonal Trot Alternation Match**: **`95.9%`** (`FL+RR` alternating crisply with `FR+RL` at `10.0–10.8 cm` peak swing foot clearance, zero floor skating)
- **Upright Industrial Posture**: **`0.37–0.39 m`** steady torso height · **`100.0%` episode survival** (`1000 / 1000` steps) · **`0` collisions** passing beneath the `+2.36 m` portal pipe bridge (`GNT2`)
- **Pretrained Checkpoint & 1080p RTX Videos**: Hosted on [Hugging Face (`checkpoints/001_go2_diagonal_trot/`)](https://huggingface.co/datasets/Deep-Synth/Chemscape/tree/main/checkpoints/001_go2_diagonal_trot)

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

Downloads `plant_isaac.usd` (`5.25 MB` for 001 / `6.80 MB` for 002), `plant.glb`, and full scene metadata into `./downloads/scenes/<scene_id>/`.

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

CLI flags:
- `--robot`: `go2` (Unitree Go2 quadruped), `spot` (Boston Dynamics Spot), `carter` (Nova Carter AMR), or `none` (scene only / custom robot)
- `--camera`: `Hero_Isometric`, `MainAisle_PipeBridge`, `Quadruped_EyeLevel_Walkway` (both scenes); plus Scene 001 (`SolventBay_Gantry`, `ResinColumn_Valves`) or Scene 002 (`Floor1_VacuumPumpStation`, `Floor2_Dryers_Distillation`, `Floor3_BatchReactors_ColdTraps`)
- `--headless`: Run headless for parallel RL training and cloud batch rendering

---

## Structured Scene Metadata: Valve & Instrument Anchors

Every OpenUSD workshop exports `/World/ChemScape_PilotPlant/Interactive_Valves_Anchors` with exact **Z-up meter coordinates** and structured industrial metadata for every inline valve and instrument (`30` in Scene 001, `50` in Scene 002)—useful for visual inspection targeting (rotameters, gauges, isolation valves) and downstream scene integration:

- `chemscape:valveTag` (e.g., `V-R0`, `FI-1`, `V-SLR01`, `FI-201`)
- `chemscape:deviceKind` (`ball`, `gate`, `control`, `drain`, `check`, `rota`)
- `chemscape:pipeline` (e.g., `PL-A00305`, `PL-SLR01`)
- `chemscape:dn` (nominal diameter in mm, e.g., `25`, `40`, `50`, `80`)
- `chemscape:floor` (`1`, `2`, or `3`) and `chemscape:ergoHeightM` (height above local floor or operator platform)

Inspect all valve & instrument coordinates locally without Isaac Sim:

```bash
python scripts/inspect_valves.py --scene 001_resin_purification_pilot
python scripts/inspect_valves.py --scene 002_multistory_batch_distillation_plant
python scripts/inspect_valves.py --scene 002_multistory_batch_distillation_plant --floor 2 --kind rota
```

---

## Quadruped Inspection Training Suite (NVIDIA Isaac Lab)

Ready-to-run Unitree Go2 RL training scripts, evaluation verifiers, and collision-checked patrol waypoints live in [`training/`](training/README.md):

- **Scene 001 — Periodic Diagonal-Trot Inspection Patrol (`training/go2_inspection/`)**: 2.0 Hz periodic diagonal-trot Isaac Lab RL environment (`trot_env_cfg.py`, **95.9% alternation match, 100% survival**), `rsl_rl` PPO trainer (`train_go2_inspection.py`), 10 collision-free patrol waypoints (`configs/001_inspection_waypoints.json`), and pretrained `model_419.pt` on Hugging Face.
- **Scene 002 — Multi-Story Patrol & Stair Traversal (`training/go2_inspection/`)**: Stair-capable Go2 PPO trainer (`train_go2_stairs.py`), 24 multi-floor patrol waypoints (`configs/002_inspection_waypoints.json`), end-to-end 51-waypoint 3-story USD verifier (`eval_scene002_stairs.py`, **112 steps, 0 falls, 0.0 N base contact**), and pretrained `policy_actor.pt` on Hugging Face.

---

## Scene Generator Architecture & Open-Source Roadmap

Chemscape turns real chemical engineering specifications into diverse, Sim2Real-ready training workshops:

```text
2D P&ID & Equipment Spec ──▶ Multi-Story Spatial Layout & Code Compliance Engine
                         ──▶ Orthogonal SE(3) Auto-Piping & Structural Support Synthesis
                         ──▶ OpenUSD / glTF / WebGL Export (NVIDIA Isaac Sim + Inspection Metadata)
```

- ✅ **Released now**:
  - **Scene `001_resin_purification_pilot`** (1F fine-chemical pilot workshop, `.usd`, `.glb`, metadata, audit report, verified Go2 patrol policy)
  - **Scene `002_multistory_batch_distillation_plant`** (3F solid-slab batch reaction, vacuum drying & dual-column distillation workshop, `.usd`, `.glb`, metadata, MTO BOM, audit report, verified Go2 3-story stair-climbing policy)
  - Multi-scene downloader & Isaac Sim launcher, valve/instrument coordinate inspector, and `scripts/export_isaac_usd.py` (`glTF → Z-up Isaac Sim OpenUSD` exporter)
- 🔜 **Next releases**: More P&ID-generated virtual chemical workshops (hydrometallurgical battery recycling skids, biogas scrubbers, RTO units), MuJoCo MJCF exports, randomized workshop topologies for Sim2Real domain randomization, and modular generator components.

---

## Repository Structure

```text
Chemscape/
├── README.md
├── LICENSE                            # MIT
├── requirements.txt
├── scenes_index.json                  # Master catalog of all released virtual workshops (001 & 002)
├── assets/                            # Lightweight preview renders & Go2 patrol GIFs for Scenes 001 & 002
├── scripts/
│   ├── download_scene.py              # Download one or all workshops from Hugging Face
│   ├── launch_isaac_sim.py            # Multi-scene Isaac Sim launcher + inspection robot spawner
│   ├── inspect_valves.py              # Inspect SE(3) valve & instrument anchor coordinates
│   └── export_isaac_usd.py            # Convert Chemscape plant.glb + meta -> Isaac Sim OpenUSD
├── training/
│   ├── README.md                      # Isaac Lab Unitree Go2 inspection & stair-climbing guide
│   ├── configs/
│   │   ├── 001_inspection_waypoints.json  # Scene 001 collision-free patrol waypoints
│   │   └── 002_inspection_waypoints.json  # Scene 002 1F/2F/3F multi-story patrol waypoints
│   └── go2_inspection/                # Unitree Go2 Isaac Lab RL envs, PPO trainers & 3-story verifier
└── scenes/
    ├── 001_resin_purification_pilot/
    │   ├── README.md                  # Scene 001 spec, robot zones & OpenUSD stage hierarchy
    │   ├── scene_meta.json            # 19 equipment, 37 pipelines, nozzles, bounding boxes
    │   ├── valve_anchors.json         # 30 valve/instrument coordinates (Z-up & Y-up)
    │   └── rules_report.json          # 22-check engineering & robot-navigation audit (100%)
    └── 002_multistory_batch_distillation_plant/
        ├── README.md                  # Scene 002 3-story spec, robot zones & OpenUSD hierarchy
        ├── scene_meta.json            # 42 equipment, 117 pipelines, 3 floors, bounding boxes
        ├── valve_anchors.json         # 50 multi-floor valve/instrument coordinates (Z-up & Y-up)
        ├── rules_report.json          # 15-check multi-story engineering & collision audit (100%)
        └── mto.csv                    # 123-row English Material Take-Off (BOM)
```

---

## Citation

If you use **Chemscape** in industrial inspection robotics, multi-story navigation, Sim2Real benchmarks, or world-model research, please cite:

```bibtex
@misc{chemscape_2026,
  title        = {Chemscape: Realistic Virtual Chemical Plant Workshops and Procedural Scene Generator for Industrial Inspection Robot Training},
  author       = {Dai, Yuqing and Chemscape Contributors},
  year         = {2026},
  howpublished = {\url{https://github.com/daiyuqing98/Chemscape}},
  note         = {Dataset hosted at https://huggingface.co/datasets/Deep-Synth/Chemscape}
}
```

## License

Released under the [MIT License](LICENSE). All released virtual chemical workshops (`.usd`, `.glb`), structured metadata, and scripts are free for academic and commercial robotics training.
