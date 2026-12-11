# Scene 002: Three-Story Batch Reaction, Vacuum Drying & Dual-Column Distillation Workshop

**Scene ID:** `002_multistory_batch_distillation_plant`  
**Footprint:** `24.0 m × 12.0 m × 12.6 m` three-story reinforced-concrete + steel-frame chemical workshop (`1F EL +0.00 m`, `2F EL +4.20 m`, `3F EL +8.20 m`, Roof `+12.60 m`)  
**Engineering Code Audit:** **100.0%** (`14/14` Hard Constraints, `1/1` Soft Objective, `0` geometric collisions, `0` open flanges)

<p align="center">
  <img src="../../assets/002_overview.png" alt="Scene 002 Three-Story Chemical Workshop Isometric Overview" width="96%">
</p>

---

## Multi-Story Process Layout

A full-scale **three-story fine-chemical production workshop** with solid concrete slabs, a dog-leg staircase serving all three floors, a central equipment hoistway, a fire-rated MCC room, emergency eyewash/safety showers on every floor, and gravity-driven multi-level process flow.

- **3F: Batch Reaction, Condensation & Cold-Trap Deck (`EL +8.20 m`)**
  - Four floor-penetrating, aluminum-clad jacketed batch reactors (`R301`–`R302` `1600 L`, `R303`–`R304` `3000 L`) with steel deck seal plates and `100 mm` spill curbs
  - Two enclosed screw solid feeders (`SF301`–`SF302`, hopper rim `+0.89 m`)
  - Four close-coupled `10 m²` vertical shell-and-tube condensers (`E301`–`E304`), each paired with a `250 L` condensate receiver (`V301`–`V304`)
  - Two `1000 L` solvent gravity head tanks (`V311A/B`) on `+1.85 m` steel stands, feeding all four reactors downhill by gravity
  - Two cryogenic vacuum cold traps (`CT301`–`CT302`) with cooling jackets, vacuum gauges and capped drain valves
  - 3F operator control room, overhead cooling-water and nitrogen racks
- **2F: Vacuum Rake Drying & Dual-Column Distillation Deck (`EL +4.20 m`)**
  - Two aluminum-clad `3000 L` horizontal vacuum rake dryers (`D201`–`D202`) directly beneath the reactors, fed by vertical `DN80` gravity slurry chutes (chainwheel-operated gate valves `V-SLR01`–`V-SLR04`)
  - `800 L` condensate surge receiver (`V201`) with an eye-level vertical rotameter (`FI-201`)
  - Two cross-floor `5000 L` vacuum distillation units: `T202` (solvent recovery) and `T201` (product purification). Each has a 2F insulated reboiler kettle with level gauge and residue drain valve, plus a 3F packed column and overhead condenser
  - Wall-mounted `210 °C` thermal-oil supply/return rack with 8 pneumatic control valves (`TV-*`)
- **1F: High-Vacuum Pump Station, Bunded Tanks & Cake Discharge (`EL +0.00 m`)**
  - Two enclosed solid-cake bulk-bag discharge stations (`SD101`–`SD102`) beneath the dryer chutes
  - `1200 L` crude distillate receiver (`V107`) and explosion-proof feed pump (`P201`) with suction Y-strainer and rotameter (`FI-CRU1`)
  - Grounded spill bund (`BUND1`) with `1500 L` solvent day tank (`T101`), `1500 L` product tank (`V203`), transfer pump (`P101`) with safety relief valve (`PSV1`), rotameter (`FI-SLV1`) and sampling station (`SAMPLE`)
  - Horizontal vacuum surge buffer (`V403`) feeding a `DN150` manifold that serves **10 staggered oil-free reciprocating vacuum pumps (`VP101`–`VP110`)** and a `DN100` off-gas header
  - Fire-rated MCC / switchgear room in the SW corner. Process tie-ins enter from the open south battery limit, and no process piping passes through the room.

<p align="center">
  <img src="../../assets/002_f2_dryers_distillation.png" alt="2F Horizontal Vacuum Rake Dryers and Gravity Slurry Chute Gate Valves" width="48%">
  <img src="../../assets/002_f1_vacuum_station.png" alt="1F 10-Pump Oil-Free Vacuum Station and DN150 Manifold" width="48%">
</p>

---

## Robot Navigation & Affordances

Every number below comes from a per-floor occupancy-grid analysis (5 cm cells; equipment, pipes, valves, columns, rooms, showers and floor openings within the `0–1.9 m` body band above each slab). The full data is in `scene_meta.json → navigation`.

| Property | Value | Notes |
| :--- | :--- | :--- |
| **Walkable floors** | `3` solid slabs + 1 OSHA/GB walkable dog-leg staircase (`28.3°` 1F→2F / `27.1°` 2F→3F, `1.58 m` clear flight width) | `14` solid closed-riser steps per flight (`15.0 cm` / `14.3 cm` risers × `27.9 cm` treads), `1.20 m` solid intermediate landing, flush slab-to-stair nosing, baked-in anti-slip `UsdPhysics.MaterialAPI` (`μ = 1.0`) |
| **Central walkway** | `3.25 m` min clear width, `≥ 2.20 m` headroom | **1F: continuous.** **2F / 3F:** the railed equipment hoistway (`x 12.40–14.80 m`) interrupts the walkway; robots bypass it through the south bay |
| **Static physics colliders** | `956` (`UsdPhysics.CollisionAPI`, triangle mesh) | Contact-accurate locomotion & LiDAR raycasting |
| **Inline valves & instruments** | `50` total: `27` ball, `8` gate, `8` control, `4` check, `3` rotameters (`21` on 1F, `19` on 2F, `10` on 3F) | Ball / gate / control = `43` operable valves |
| **Humanoid-operable from the floor** | **`23`** valves with a verified standing pose (`14` on 1F, `7` on 2F, `2` on 3F) | See `training/configs/002_humanoid_valve_tasks.json` |
| **Chainwheel-operated** | `9` valves (`+1.86 m` to `+3.68 m` above slab) | Chainwheel drop modelled; suitable for chain-pull manipulation tasks |
| **Rear-access only** | `11` valves (3F reactor-top solvent & dryer vacuum valves, 2F thermal-oil control valves) | Within reach height, but no collision-free standing pose is connected to the walkways. Flagged `access = rear_access_unverified` |
| **Inspection-only targets** | `4` check valves + `3` eye-level rotameters (`FI-201`, `FI-CRU1`, `FI-SLV1`), plus pressure / vacuum / level gauges and `BUND1` | Vision-language gauge reading & leak inspection |
| **Piping integrity** | `117` pipelines (`593.3 m`, `187` R=1.5D elbows), `141/141` closed nozzles | `0` clashes with columns, beams, rooms, stairs, showers or equipment (min pipe-to-pipe outer gap `33 mm` incl. insulation) |

Each anchor in [`valve_anchors.json`](./valve_anchors.json) carries an `access` field (`direct_floor_verified`, `chainwheel`, `rear_access_unverified`, `inspection_only`) so training pipelines can filter targets directly.

### Isaac Lab Physical Verification (Unitree Go2 · 3-Story Patrol & 112-Step Stair Traversal)

Scene `002_multistory_batch_distillation_plant` has been **end-to-end physics-verified in NVIDIA Isaac Lab 2.1.0** using a stair-capable Unitree Go2 PPO policy (`checkpoints/002_go2_multistory_stairs/policy_actor.pt` on Hugging Face) directly inside the unmodified `956`-collider `plant_isaac.usd` stage (no runtime physics patches):

| Verification Metric | Measured Result (`eval_scene002_results.json`) |
| :--- | :--- |
| **Complete 3-Story Mission** | `1F Patrol → 1F→2F Climb → 2F Patrol (Hoistway Bypass & Dryers) → 2F→3F Climb → 3F Reactor Deck → 3F→2F→1F Descent` |
| **Waypoints Reached** | **`51 / 51` (`100.0%`)** |
| **Stair Steps Traversed** | **`112` consecutive solid steps** (`56` ascending + `56` descending) + **`4` × `180°` landing U-turns** |
| **Elevation Profile (`Z`)** | `0.00 m (1F) → 4.20 m (2F @ 28.5 s) → 8.20 m (3F @ 87.8 s, peak torso Z = 8.597 m) → 4.20 m (147.6 s) → 0.00 m (175.1 s)` |
| **Falls / Base Collisions** | **`0` falls · `0.0 N` peak base contact force** |
| **Stair Physics Guarantee** | `28.3° / 15.0 cm` (1F→2F) & `27.1° / 14.3 cm` (2F→3F) × `27.9 cm` closed risers · baked-in `Industrial_AntiSlip_PhysicsMat` (`μ = 1.0`) |

<p align="center">
  <img src="../../assets/002_go2_multistory_strip.png" alt="Unitree Go2 Isaac Lab 3-Story Patrol and Stair Climb/Descent Verification in Scene 002" width="96%">
</p>

### Training Configs

- [`training/configs/002_inspection_waypoints.json`](../../training/configs/002_inspection_waypoints.json): `24` collision-checked Go2 / Spot / Carter patrol waypoints across 1F → 2F → 3F (min clearance `≥ 0.42 m`, connected through the verified walkable staircase).
- [`training/configs/002_humanoid_valve_tasks.json`](../../training/configs/002_humanoid_valve_tasks.json): `23` geometry-verified humanoid standing poses (position + yaw facing the valve) for every floor-operable valve, each with clearance and difficulty tier.
- [`training/go2_inspection/train_go2_stairs.py`](../../training/go2_inspection/train_go2_stairs.py) & [`training/go2_inspection/eval_scene002_stairs.py`](../../training/go2_inspection/eval_scene002_stairs.py): Reproducible Isaac Lab stair-policy training and full 51-waypoint Scene 002 USD verification scripts.

---

## OpenUSD Stage Hierarchy (`plant_isaac.usd`)

```text
/World
├── PhysicsScene                                    # Gravity (0, 0, -9.81 m/s²)
├── Environment                                     # DomeLight + Key DistantLight
├── Cameras                                         # 6 pre-aimed cameras
│   ├── Hero_Isometric
│   ├── MainAisle_PipeBridge
│   ├── Floor1_VacuumPumpStation
│   ├── Floor2_Dryers_Distillation
│   ├── Floor3_BatchReactors_ColdTraps
│   └── Quadruped_EyeLevel_Walkway
└── ChemScape_PilotPlant
    ├── Looks                                       # Linear UsdPreviewSurface PBR + Industrial_AntiSlip_PhysicsMat (mu=1.0)
    ├── Building_Envelope                           # 1F/2F/3F slabs, concrete frame, 28.3° walkable stairs, walls, MCC & control room
    ├── Gantries_And_Supports                       # Floor penetration sleeves, beam trapezes, wall brackets, BUND1
    ├── Equipment                                   # 42 vessels, reactors, dryers, distillation units, condensers & pumps
    ├── Pipelines                                   # 117 orthogonal pipelines (187 × 90° elbows, 593.3 m)
    └── Interactive_Valves_Anchors                  # 50 Z-up Xform anchors (chemscape:floor, ergoHeightM, operatorAid)
```

---

## Download & Launch

```bash
python scripts/download_scene.py --scene 002_multistory_batch_distillation_plant
python scripts/inspect_valves.py --scene 002_multistory_batch_distillation_plant --floor 1 --kind ball
~/.local/share/ov/pkg/isaac-sim-*/python.sh scripts/launch_isaac_sim.py \
    --scene 002_multistory_batch_distillation_plant --robot go2 --camera MainAisle_PipeBridge
```

## Included Metadata Files

- [scene_meta.json](./scene_meta.json): equipment specs, bounding boxes, nozzles, 117 pipe centerlines, 50 inline devices, 12 services, and the `navigation` block (walkways, floor openings, staircase entry points).
- [valve_anchors.json](./valve_anchors.json): all 50 valves/instruments with Isaac Sim Z-up coordinates, floor, ergonomic height, operator aid, `access` class and USD prim path.
- [rules_report.json](./rules_report.json): 15-rule multi-story engineering compliance audit (`100.0%`).
- [mto.csv](./mto.csv): English material take-off (`123` line items).
