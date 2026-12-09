# Scene 001: Fine-Chemical Resin Purification Pilot Workshop

**Scene ID:** `001_resin_purification_pilot`  
**Footprint:** `17.0 m × 10.0 m × 4.4 m` indoor chemical pilot workshop  
**Engineering Code Audit:** **100.0%** (`13/13` Hard Constraints, `9/9` Soft Objectives, `0` geometric collisions)

---

## Robot Training Overview

Synthesized directly from a real 2D industrial P&ID into a realistic, physics-ready **virtual chemical plant workshop** engineered for training **humanoid robots** (loco-manipulation & valve turning) and **industrial inspection robots** (quadrupeds & AMRs performing autonomous patrol, SLAM, and instrument reading):

- **Core Process Skid (`X: 0–12.6 m`)**:
  - Process Water IBC (`U001`), Elevated Dissolving Tank (`A001`) with `+1.00 m` steel charging platform (`PLT1`)
  - Hydraulic Diaphragm Metering Pump (`PM001`) with API 520 Safety Relief Valve (`PSV1`) & Bag Filter (`BFA`)
  - `160 L` Stainless-Steel Resin Column (`A003`) with L-shaped grated operator platform (`PLT2`, EL `+1.79 m`)
  - Buffer Tank (`A005`) with step platform (`PLT3`), Filtrate Receiver (`C001`), and vertical Sampling Station (`SAMPLE`)
  - **Solvent Bay**: 5 closed-head PE methanol/eluate drums (`D00X`, `D001`, `D002`, `D003`, `D005`) inside a grounded spill containment bund (`BUND`), served by a 3-tier floor-mounted steel gantry (`GNT1`)
- **Downstream Battery-Limit Zone (`X: 12.6–17.0 m`)**:
  - Distillation Vessel (`A006`), Washing Vessel (`A007`), AODD Pump (`PD003`), Bag Filter (`BFB`), and Purified Product Outlet (`PROD`)

## Humanoid & Inspection Robot Affordances

| Property | Value | Training Use Case |
| :--- | :--- | :--- |
| **Main Walkway Clear Width** | `≥ 1.25 m` | Inspection patrol & SLAM for Unitree Go2, Spot, ANYmal, Nova Carter, G1/H1 |
| **Portal Pipe-Bridge Headroom** | `+2.36 m` (`≥ 2.20 m` spec) | Safe full-height passage for humanoid & quadruped robots under `GNT2` / `GNT4` |
| **Ceiling Hanger Rods** | `0` | Clean floor-mounted gantries (`4`), stanchions (`35`), wall bracket (`1`) |
| **Static Physics Colliders** | `361` (`UsdPhysics.CollisionAPI`) | Contact-accurate locomotion, obstacle avoidance & LiDAR/depth raycasting |
| **Manual Valve Workspace** | `23/23` within `0.7–1.6 m` | Humanoid whole-body reaching & manual valve turning (drop-in Rusty Valve anchors) |
| **Platform Valve Reach** | `≤ 400 mm` from platform edge | Safe humanoid manipulation from grated platforms without over-reaching |
| **Adjacent Valve Clearance** | `≥ 100 mm` | Collision-free end-effector / dexterous hand approach around valve handles |
| **Visual Inspection Targets** | `3` glass rotameters (`FI-1`–`FI-3`) + spill bund | Vision-language inspection & gauge reading along patrol routes |

## OpenUSD Stage Hierarchy (`plant_isaac.usd`)

```text
/World
├── PhysicsScene                                    # Gravity (0, 0, -9.81 m/s²)
├── Environment                                     # DomeLight + Key DistantLight
├── Cameras                                         # 5 pre-aimed cameras
│   ├── Hero_Isometric
│   ├── MainAisle_PipeBridge
│   ├── SolventBay_Gantry
│   ├── ResinColumn_Valves
│   └── Quadruped_EyeLevel_Walkway
└── ChemScape_PilotPlant
    ├── Looks                                       # 45 linear UsdPreviewSurface PBR materials
    ├── Building_Envelope                           # Floor, walkways, walls, roof beams
    ├── Gantries_And_Supports                       # 4 floor gantries, platforms, bund, stanchions
    ├── Equipment                                   # 19 process vessels, pumps, filters, drums
    ├── Pipelines                                   # 37 orthogonal pipelines (133 × 90° elbows)
    └── Interactive_Valves_Anchors                  # 30 exact Z-up Xform anchors w/ custom attributes
```

## Included Metadata Files

- [scene_meta.json](./scene_meta.json) — Complete equipment bboxes, nozzle ports, 37 orthogonal pipe centerlines, 30 inline devices, and service color map.
- [valve_anchors.json](./valve_anchors.json) — Robotics-ready list of all 30 inline valves/instruments with exact Isaac Sim Z-up coordinates, ergonomic heights, and USD prim paths.
- [rules_report.json](./rules_report.json) — Full 22-rule hard/soft engineering & robot-affordance compliance audit (`100.0%`).
