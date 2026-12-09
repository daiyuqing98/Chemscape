#!/usr/bin/env python3
"""Convert any Chemscape plant.glb + scene_meta.json into an NVIDIA Isaac Sim Z-up OpenUSD (.usd/.usda) scene.

Features:
- Converts glTF Y-up (x, y, z) -> Isaac Sim Z-up (x, -z, y) with det=+1 (preserves outward normals)
- Organizes meshes into a semantic OpenUSD Stage hierarchy:
    /World/ChemScape_PilotPlant/Equipment
    /World/ChemScape_PilotPlant/Pipelines
    /World/ChemScape_PilotPlant/Gantries_And_Supports
    /World/ChemScape_PilotPlant/Building_Envelope
    /World/ChemScape_PilotPlant/Interactive_Valves_Anchors
    /World/ChemScape_PilotPlant/Looks (UsdPreviewSurface PBR materials, sRGB -> linear)
- Adds PhysicsScene, UsdPhysics static triangle-mesh colliders, lighting, and pre-aimed cameras
- Compiles binary .usd (usdc) when `usdcat` is available (e.g. macOS /usr/bin/usdcat or Isaac Sim USD tools)

Usage:
    python scripts/export_isaac_usd.py \
        --glb downloads/scenes/001_resin_purification_pilot/plant.glb \
        --meta scenes/001_resin_purification_pilot/scene_meta.json \
        --out plant_isaac.usd
"""
import argparse
import json
import re
import shutil
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import trimesh

STRUCTURAL_EQ_KINDS = {"gantry", "platform", "stand", "bund"}


def usd_ident(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_]", "_", name)
    return ("_" + s) if (not s or s[0].isdigit()) else s


def srgb_to_linear(c: float) -> float:
    c = max(0.0, min(1.0, c))
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def yup_to_zup_points(pts: np.ndarray) -> np.ndarray:
    """Transform glTF Y-up (x, y, z) -> Isaac Sim Z-up (x, -z, y). det = +1."""
    out = np.empty_like(pts, dtype=np.float64)
    out[:, 0] = pts[:, 0]
    out[:, 1] = -pts[:, 2]
    out[:, 2] = pts[:, 1]
    return out


def yup_to_zup_vec(v) -> tuple[float, float, float]:
    return (float(v[0]), float(-v[2]), float(v[1]))


def lookat_matrix_usd(eye, target, up=(0.0, 0.0, 1.0)) -> str:
    """Row-major OpenUSD matrix4d for a Camera at `eye` looking at `target`."""
    e = np.array(eye, dtype=np.float64)
    t = np.array(target, dtype=np.float64)
    u = np.array(up, dtype=np.float64)
    fwd = t - e
    fwd /= np.linalg.norm(fwd)
    back = -fwd
    right = np.cross(fwd, u)
    right /= np.linalg.norm(right)
    cam_up = np.cross(back, right)
    cam_up /= np.linalg.norm(cam_up)
    m = [
        (right[0], right[1], right[2], 0.0),
        (cam_up[0], cam_up[1], cam_up[2], 0.0),
        (back[0], back[1], back[2], 0.0),
        (e[0], e[1], e[2], 1.0),
    ]
    rows = ", ".join(f"({r[0]:.6f}, {r[1]:.6f}, {r[2]:.6f}, {r[3]:.6f})" for r in m)
    return f"({rows})"


def format_vec3_array(arr: np.ndarray) -> str:
    return "[" + ", ".join(f"({p[0]:.5f}, {p[1]:.5f}, {p[2]:.5f})" for p in arr) + "]"


def format_int_array(arr: np.ndarray) -> str:
    return "[" + ", ".join(str(int(x)) for x in arr) + "]"


def write_mesh_prim(
    f, indent: str, prim_name: str, verts: np.ndarray, faces: np.ndarray,
    mat_name: str, collider: bool = True, invisible: bool = False,
) -> None:
    fvc = np.full(len(faces), 3, dtype=np.int32)
    fvi = faces.reshape(-1)
    vmin = verts.min(axis=0)
    vmax = verts.max(axis=0)

    schemas = '["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI", "MaterialBindingAPI"]' if collider else '["MaterialBindingAPI"]'
    f.write(f'{indent}def Mesh "{prim_name}" (\n{indent}    prepend apiSchemas = {schemas}\n{indent})\n{indent}{{\n')
    f.write(f'{indent}    float3[] extent = [({vmin[0]:.5f}, {vmin[1]:.5f}, {vmin[2]:.5f}), ({vmax[0]:.5f}, {vmax[1]:.5f}, {vmax[2]:.5f})]\n')
    f.write(f'{indent}    int[] faceVertexCounts = {format_int_array(fvc)}\n')
    f.write(f'{indent}    int[] faceVertexIndices = {format_int_array(fvi)}\n')
    f.write(f'{indent}    rel material:binding = </World/ChemScape_PilotPlant/Looks/{usd_ident(mat_name)}>\n')
    if collider:
        f.write(f'{indent}    uniform token physics:approximation = "none"\n')
        f.write(f'{indent}    bool physics:collisionEnabled = 1\n')
    f.write(f'{indent}    point3f[] points = {format_vec3_array(verts)}\n')
    f.write(f'{indent}    uniform token subdivisionScheme = "none"\n')
    if invisible:
        f.write(f'{indent}    token visibility = "invisible"\n')
    f.write(f'{indent}}}\n')


def export_usd(glb_path: Path, meta_path: Path, out_path: Path) -> None:
    print(f"[Chemscape] Loading glTF: {glb_path}")
    scene = trimesh.load(str(glb_path))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    materials = {}
    groups = {
        "Equipment": defaultdict(list),
        "Pipelines": defaultdict(list),
        "Gantries_And_Supports": defaultdict(list),
        "Building_Envelope": defaultdict(list),
    }

    total_verts, total_faces = 0, 0
    for node_name in scene.graph.nodes_geometry:
        xform, geom_name = scene.graph[node_name]
        mesh = scene.geometry[geom_name]
        parts = node_name.split("|")
        kind = parts[0] if len(parts) > 0 else "E"
        tag = parts[1] if len(parts) > 1 else geom_name
        mat_key = parts[2] if len(parts) > 2 else "default_mat"

        if mat_key not in materials:
            rgba, metallic, roughness = [200, 205, 212, 255], 0.2, 0.5
            if hasattr(mesh.visual, "material") and mesh.visual.material is not None:
                m = mesh.visual.material
                if getattr(m, "baseColorFactor", None) is not None:
                    rgba = list(m.baseColorFactor)
                if getattr(m, "metallicFactor", None) is not None:
                    metallic = float(m.metallicFactor)
                if getattr(m, "roughnessFactor", None) is not None:
                    roughness = float(m.roughnessFactor)
            scale = 255.0 if max(rgba[:3]) > 1.0 else 1.0
            r, g, b, a = [c / scale for c in rgba[:4]]
            materials[mat_key] = {
                "rgb_lin": (srgb_to_linear(r), srgb_to_linear(g), srgb_to_linear(b)),
                "opacity": float(a),
                "metallic": metallic,
                "roughness": roughness,
            }

        v_yup = np.asarray(mesh.vertices, dtype=np.float64)
        if xform is not None and not np.allclose(xform, np.eye(4)):
            v_h = np.hstack([v_yup, np.ones((len(v_yup), 1))])
            v_yup = (v_h @ xform.T)[:, :3]
        v_zup = yup_to_zup_points(v_yup)
        faces = np.asarray(mesh.faces, dtype=np.int32)
        total_verts += len(v_zup)
        total_faces += len(faces)

        if kind == "R":
            sub = "Roof_Beams" if mat_key == "beam" else ("Floor_And_Walkways" if mat_key in ("floor", "floor_joint", "floor_yellow") else "Walls")
            groups["Building_Envelope"][sub].append((mat_key, v_zup, faces, mat_key != "beam", mat_key == "beam"))
        elif kind == "S":
            groups["Gantries_And_Supports"]["Floor_Stanchions_And_Clamps"].append((mat_key, v_zup, faces, True, False))
        elif kind == "L":
            groups["Pipelines"][usd_ident(tag)].append((mat_key, v_zup, faces, True, False))
        else:
            eq_meta = meta.get("equipment", {}).get(tag, {})
            clean_tag = usd_ident(f"{tag}_{eq_meta.get('name', '')}".strip("_"))
            cat = "Gantries_And_Supports" if eq_meta.get("kind") in STRUCTURAL_EQ_KINDS else "Equipment"
            groups[cat][clean_tag].append((mat_key, v_zup, faces, True, False))

    st = meta.get("stats", {})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_usda = out_path if out_path.suffix == ".usda" else Path(tempfile.mkstemp(suffix=".usda")[1])

    with tmp_usda.open("w", encoding="utf-8") as f:
        f.write('#usda 1.0\n(\n    defaultPrim = "World"\n    doc = "Chemscape Procedural 3D Chemical Plant (Z-up, Meters, Isaac Sim / OpenUSD)"\n    metersPerUnit = 1\n    upAxis = "Z"\n)\n\n')
        f.write('def Xform "World"\n{\n')
        f.write('    def PhysicsScene "PhysicsScene"\n    {\n        vector3f physics:gravityDirection = (0, 0, -1)\n        float physics:gravityMagnitude = 9.81\n    }\n\n')
        f.write('    def Xform "Environment"\n    {\n')
        f.write('        def DomeLight "Industrial_DomeLight"\n        {\n            color3f inputs:color = (0.86, 0.92, 1.0)\n            float inputs:exposure = 0\n            float inputs:intensity = 650\n        }\n')
        f.write('        def DistantLight "Key_SunLight"\n        {\n            float inputs:angle = 1.5\n            color3f inputs:color = (1.0, 0.96, 0.91)\n            float inputs:intensity = 2200\n            float3 xformOp:rotateXYZ = (48, 18, -32)\n            uniform token[] xformOpOrder = ["xformOp:rotateXYZ"]\n        }\n    }\n\n')

        cams = [
            ("Hero_Isometric", (-1.5, -12.2, 9.8), (8.6, 4.2, 0.6), 34.0),
            ("MainAisle_PipeBridge", (10.5, 0.5, 2.3), (6.2, 6.2, 1.45), 28.0),
        ]
        f.write('    def Xform "Cameras"\n    {\n')
        for cname, eye, tgt, fl in cams:
            f.write(f'        def Camera "{cname}"\n        {{\n            float2 clippingRange = (0.05, 200)\n            float focalLength = {fl}\n            float horizontalAperture = 36\n            matrix4d xformOp:transform = {lookat_matrix_usd(eye, tgt)}\n            uniform token[] xformOpOrder = ["xformOp:transform"]\n        }}\n')
        f.write('    }\n\n')

        f.write('    def Xform "ChemScape_PilotPlant"\n    {\n')
        f.write(f'        custom string chemscape:generator = "Chemscape"\n')
        f.write(f'        custom int chemscape:equipmentCount = {int(st.get("equipment", 0))}\n')
        f.write(f'        custom int chemscape:pipelineCount = {int(st.get("lines", 0))}\n')
        f.write(f'        custom int chemscape:valveCount = {int(st.get("valves", 0))}\n')
        f.write(f'        custom double chemscape:codeAuditScore = {float(st.get("rules_score", 100.0))}\n\n')

        f.write('        def Scope "Looks"\n        {\n')
        for mkey, mval in sorted(materials.items()):
            mid = usd_ident(mkey)
            r, g, b = mval["rgb_lin"]
            f.write(f'            def Material "{mid}"\n            {{\n                token outputs:surface.connect = </World/ChemScape_PilotPlant/Looks/{mid}/PreviewSurface.outputs:surface>\n                def Shader "PreviewSurface"\n                {{\n                    uniform token info:id = "UsdPreviewSurface"\n                    color3f inputs:diffuseColor = ({r:.5f}, {g:.5f}, {b:.5f})\n                    float inputs:metallic = {mval["metallic"]:.4f}\n                    float inputs:opacity = {mval["opacity"]:.4f}\n                    float inputs:roughness = {mval["roughness"]:.4f}\n                    token outputs:surface\n                }}\n            }}\n')
        f.write('        }\n\n')

        for cat_name in ("Building_Envelope", "Gantries_And_Supports", "Equipment", "Pipelines"):
            f.write(f'        def Xform "{cat_name}"\n        {{\n')
            for sub_name, mesh_list in sorted(groups[cat_name].items()):
                f.write(f'            def Xform "{usd_ident(sub_name)}"\n            {{\n')
                used = defaultdict(int)
                for mat_key, verts, faces, has_col, is_invis in mesh_list:
                    base_m = usd_ident(f"Mesh_{mat_key}")
                    used[base_m] += 1
                    mname = base_m if used[base_m] == 1 else f"{base_m}_{used[base_m]}"
                    write_mesh_prim(f, "                ", mname, verts, faces, mat_key, collider=has_col, invisible=is_invis)
                f.write('            }\n')
            f.write('        }\n\n')

        f.write('        def Xform "Interactive_Valves_Anchors"\n        {\n')
        for dev in meta.get("devices", []):
            tag = dev["tag"]
            vx, vy, vz = yup_to_zup_vec(dev["pos"])
            ergo = dev.get("ergo") or {}
            h_rel = float(ergo.get("h_rel", vz))
            f.write(f'            def Xform "{usd_ident("Valve_" + tag)}"\n            {{\n')
            f.write(f'                custom string chemscape:valveTag = "{tag}"\n')
            f.write(f'                custom string chemscape:deviceKind = "{dev["kind"]}"\n')
            f.write(f'                custom string chemscape:pipeline = "{dev["line"]}"\n')
            f.write(f'                custom int chemscape:dn = {int(dev["dn"])}\n')
            f.write(f'                custom double chemscape:ergoHeightM = {h_rel:.3f}\n')
            f.write(f'                custom bool chemscape:rustyValveArticulationTarget = true\n')
            f.write(f'                double3 xformOp:translate = ({vx:.5f}, {vy:.5f}, {vz:.5f})\n')
            f.write('                uniform token[] xformOpOrder = ["xformOp:translate"]\n            }\n')
        f.write('        }\n    }\n}\n')

    if out_path.suffix != ".usda":
        usdcat = shutil.which("usdcat") or ("/usr/bin/usdcat" if Path("/usr/bin/usdcat").exists() else None)
        if not usdcat:
            fallback = out_path.with_suffix(".usda")
            shutil.move(str(tmp_usda), str(fallback))
            print(f"[Chemscape] `usdcat` not found; saved ASCII OpenUSD to {fallback}")
            return
        subprocess.run([usdcat, str(tmp_usda), "-o", str(out_path), "--usdFormat", "usdc"], check=True)
        tmp_usda.unlink(missing_ok=True)
        print(f"[Chemscape] Compiled binary OpenUSD: {out_path} ({total_verts:,} verts, {total_faces:,} tris)")
    else:
        print(f"[Chemscape] Wrote ASCII OpenUSD: {out_path} ({total_verts:,} verts, {total_faces:,} tris)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Chemscape plant.glb + scene_meta.json to Isaac Sim OpenUSD")
    parser.add_argument("--glb", required=True, help="Input plant.glb path")
    parser.add_argument("--meta", required=True, help="Input scene_meta.json path")
    parser.add_argument("--out", required=True, help="Output .usd or .usda path")
    args = parser.parse_args()
    export_usd(Path(args.glb), Path(args.meta), Path(args.out))


if __name__ == "__main__":
    main()
