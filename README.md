<div align="center">

# Chemscape

**Procedural Chemical Plant Scene Generator & Code-Compliant 3D Industrial Worlds for Embodied AI and Sim2Real**

[![License: MIT](https://img.shields.io/badge/License-MIT-0ea5e9.svg?style=flat-square)](LICENSE)
[![Hugging Face Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-CC199398%2FChemscape-1d4ed8.svg?style=flat-square)](https://huggingface.co/datasets/CC199398/Chemscape)
[![Live 3D Viewer](https://img.shields.io/badge/%F0%9F%A4%97%20Space-Interactive%203D%20Viewer-0284c7.svg?style=flat-square)](https://huggingface.co/spaces/CC199398/Chemscape)
[![Isaac Sim](https://img.shields.io/badge/NVIDIA%20Isaac%20Sim-4.2%20%7C%204.5%20%7C%205.0+-0369a1.svg?style=flat-square)](#-quick-start-nvidia-isaac-sim)
[![Rusty Valve](https://img.shields.io/badge/Companion-Rusty%20Valve-1e40af.svg?style=flat-square)](https://github.com/rusty-valve/rusty-valve)

<p align="center">
  <img src="assets/001_preview_isaac.gif" alt="Chemscape Scene 001 Preview" width="88%">
</p>

</div>

---

## Overview

**Chemscape** is a procedural **chemical plant scene generator** and growing open library of **generated 3D chemical plant worlds** built for **Physical AI, mobile navigation, SLAM, and Sim2Real industrial manipulation**.

Unlike purely generative 3D meshes that produce floating pipes, blocked walkways, and unreachable valves, Chemscape synthesizes complete plant layouts directly from **2D industrial P&IDs** under **22 hard/soft plant-engineering constraints**:

- **Collision-Free & Physics-Ready**: Full static triangle-mesh `UsdPhysics` colliders across vessels, pumps, floor-mounted steel gantries, pipe racks, stairs, platforms, and flanged pipelines (`361` colliders, `0` geometric collisions in Scene 001).
- **Navigable by Construction**: Guaranteed `≥ 1.25 m` main maintenance walkways and `≥ 2.20 m` portal pipe-bridge headroom (`+2.36 m` in Scene 001) for quadrupeds (Unitree Go2, Spot), humanoids (G1, H1), and AMRs (Nova Carter).
- **Manipulation-Ready Valve Affordances**: Every manual valve is placed inside a verified `0.7–1.6 m` reachable SE(3) envelope (`≤ 400 mm` from platform edges, `≥ 100 mm` handle clearance) and exported as structured OpenUSD anchors for drop-in articulated valves from **[Rusty Valve](https://github.com/rusty-valve/rusty-valve)**.
- **OpenUSD + glTF 2.0 Pipeline**: Distributed as **Z-up binary OpenUSD (`.usd`)** for NVIDIA Isaac Sim / Omniverse and **Y-up glTF 2.0 (`.glb`)** for WebGL, Blender, Genesis, or MuJoCo—complete with an open `glTF → Isaac Sim OpenUSD` exporter (`scripts/export_isaac_usd.py`).

<p align="center">
  <img src="assets/001_gantry_bridge.png" alt="Code-Compliant Geometry and Physical Affordances" width="96%">
</p>

---

## Generated Scene Catalog

Large 3D assets (`.usd`, `.glb`) are hosted on [Hugging Face Datasets](https://huggingface.co/datasets/CC199398/Chemscape) to keep this GitHub repository lightweight and fast to clone.

| Scene ID | Industrial Process | Footprint (m) | Equipment | Pipelines | Valves / Inst. | Code Audit | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| [`001_resin_purification_pilot`](scenes/001_resin_purification_pilot/README.md) | Fine-Chemical Resin Purification Pilot Plant | `17.0 × 10.0 × 4.4` | 19 | 37 (`162.8 m`) | 30 (`23` manual) | **100%** (`0` collisions) | ✅ **Released** |
| `002_distillation_column_farm` | Multi-Column Distillation & Dual-Tier Pipe Rack | — | — | — | — | — | 🔜 Upcoming |
| `003_battery_recycling_skid` | Hydrometallurgical Precipitation & 6-Column Ion Exchange | — | — | — | — | — | 🔜 Upcoming |
| `004_bio_desulfurization_tower` | Biogas Desulfurization & Scrubber Skid | — | — | — | — | — | 🔜 Upcoming |
| `005_rto_thermal_oxidizer` | Regenerative Thermal Oxidizer (3-Chamber RTO) | — | — | — | — | — | 🔜 Upcoming |

> **Explore in your browser (zero install):** Open the interactive [Chemscape 3D Viewer Space](https://huggingface.co/spaces/CC199398/Chemscape) to orbit the plant, toggle pipeline services, inspect valve ergonomics, and audit all 22 engineering checks.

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

### 2. Download Scene 001 from Hugging Face

```bash
python scripts/download_scene.py --scene 001_resin_purification_pilot
```

This downloads `plant_isaac.usd` (`5.25 MB`), `plant.glb` (`16.25 MB`), and structured metadata into `./downloads/scenes/001_resin_purification_pilot/`.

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
- **Zero-code GUI option:** Open `downloads/scenes/001_resin_purification_pilot/plant_isaac.usd` via `File → Open` in Isaac Sim, switch cameras under `Perspective → Cameras`, and drag any robot onto the main walkway (`X=8.2, Y=3.55, Z=0.42`).

CLI flags:
- `--robot`: `go2` (Unitree Go2), `spot` (Boston Dynamics Spot), `carter` (Nova Carter), or `none`
- `--camera`: `Hero_Isometric`, `MainAisle_PipeBridge`, `SolventBay_Gantry`, `ResinColumn_Valves`, `Quadruped_EyeLevel_Walkway`
- `--headless`: Run headless for cloud batch rendering or RL training

---

## Articulated Valve Anchors & Rusty Valve Integration

Every OpenUSD scene exports `/World/ChemScape_PilotPlant/Interactive_Valves_Anchors` with exact **Z-up meter poses** and custom USD attributes:

- `chemscape:valveTag` (e.g., `V-R0`, `V-MW`, `V-T1`)
- `chemscape:deviceKind` (`ball`, `drain`, `check`, `rota`)
- `chemscape:pipeline` (e.g., `PL-A00305`)
- `chemscape:dn` (nominal diameter in mm, e.g., `25`)
- `chemscape:ergoHeightM` (ergonomic height above floor or platform, `0.70–1.60 m`)

Inspect all 30 manipulation targets locally without Isaac Sim:

```bash
python scripts/inspect_valves.py --scene 001_resin_purification_pilot
```

Or iterate them directly in Isaac Sim to mount articulated `PhysicsRevoluteJoint` valves from **[Rusty Valve](https://github.com/rusty-valve/rusty-valve)**:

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

## Generator Architecture & Open-Source Roadmap

Chemscape's P&ID-to-3D generation pipeline consists of four stages:

```text
2D P&ID & Equipment Spec ──▶ Spatial Layout & Rules Engine (22 Hard/Soft Constraints)
                         ──▶ Orthogonal SE(3) Auto-Piping & Floor-Gantry Support Synthesis
                         ──▶ OpenUSD / glTF / WebGL Export (Isaac Sim + Rusty Valve Anchors)
```

- ✅ **Released now**: Generated Scene `001_resin_purification_pilot` (`.usd`, `.glb`, metadata, audit report), multi-scene downloader/launcher, valve affordance inspector, and `scripts/export_isaac_usd.py` (`glTF → Z-up Isaac Sim OpenUSD` compiler).
- 🔜 **Next releases**: Additional P&ID-generated industrial plant scenes (distillation columns, hydrometallurgical battery recycling skids, biogas scrubbers, RTO units), MuJoCo MJCF exports, and modular open-source releases of the procedural layout/routing generator components.

---

## Repository Structure

```text
Chemscape/
├── README.md
├── LICENSE                            # MIT
├── requirements.txt
├── scenes_index.json                  # Master catalog for all released worlds
├── assets/                            # Lightweight preview renders & GIFs
├── scripts/
│   ├── download_scene.py              # Download one or all scenes from Hugging Face
│   ├── launch_isaac_sim.py            # Multi-scene Isaac Sim launcher + robot spawner
│   ├── inspect_valves.py              # Inspect SE(3) valve affordances & coordinates
│   └── export_isaac_usd.py            # Convert Chemscape plant.glb + meta -> Isaac Sim OpenUSD
└── scenes/
    └── 001_resin_purification_pilot/
        ├── README.md                  # Scene specification & OpenUSD stage hierarchy
        ├── scene_meta.json            # Equipment, pipelines, nozzles, bounding boxes
        ├── valve_anchors.json         # 30 inline valve/instrument coordinates (Z-up & Y-up)
        └── rules_report.json          # 22-check engineering & affordance audit
```

---

## Citation

If you use **Chemscape** in robotics research, Sim2Real benchmarks, or world-model evaluation, please cite:

```bibtex
@misc{chemscape_2026,
  title        = {Chemscape: Procedural Chemical Plant Scene Generator and Code-Compliant 3D Worlds for Embodied AI},
  author       = {Dai, Yuqing and Chemscape Contributors},
  year         = {2026},
  howpublished = {\url{https://github.com/daiyuqing98/Chemscape}},
  note         = {Dataset hosted at https://huggingface.co/datasets/CC199398/Chemscape}
}
```

## License

Released under the [MIT License](LICENSE). All released 3D scene assets (`.usd`, `.glb`), structured metadata, and scripts are free for academic and commercial use.
