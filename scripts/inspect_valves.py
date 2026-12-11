#!/usr/bin/env python3
"""Inspect robot-reachable SE(3) valve and instrument anchors for any Chemscape scene (no Isaac Sim required)."""
import argparse
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect valve manipulation anchors for a Chemscape scene")
    parser.add_argument("--scene", type=str, default="001_resin_purification_pilot", help="Scene ID")
    parser.add_argument(
        "--kind",
        type=str,
        choices=["all", "ball", "gate", "control", "drain", "check", "rota"],
        default="all",
    )
    parser.add_argument("--floor", type=int, default=0, help="Filter by floor level (0 = all floors)")
    args = parser.parse_args()

    anchor_path = REPO_ROOT / "scenes" / args.scene / "valve_anchors.json"
    if not anchor_path.exists():
        raise FileNotFoundError(f"Anchor file not found: {anchor_path}")

    data = json.loads(anchor_path.read_text(encoding="utf-8"))
    anchors = [
        a for a in data["anchors"]
        if (args.kind == "all" or a["kind"] == args.kind)
        and (args.floor == 0 or int(a.get("floor", 1)) == args.floor)
    ]

    print(f"\nScene: {data['scene_id']} | Root: {data['usd_root']}")
    print(f"Showing {len(anchors)} / {data['total_inline_assets']} inline assets (kind={args.kind}, floor={args.floor or 'all'})\n")
    print(f"{'Tag':<10} {'Kind':<8} {'FL':<3} {'DN':<4} {'Z-up Isaac (X, Y, Z) m':<28} {'Height':<8} {'Surface':<24} {'Description'}")
    print("-" * 124)
    for a in anchors:
        x, y, z = a["pos_zup_isaac_m"]
        fl = f"{a.get('floor', 1)}F"
        coord = f"({x:6.3f}, {y:6.3f}, {z:6.3f})"
        print(
            f"{a['tag']:<10} {a['kind']:<8} {fl:<3} {a['dn_mm']:<4} {coord:<28} "
            f"+{a['ergonomic_height_m']:.2f} m  {a['ergonomic_surface_name']:<24} {a['description']}"
        )
    print()


if __name__ == "__main__":
    main()
