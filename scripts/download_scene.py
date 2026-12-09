#!/usr/bin/env python3
"""Download Chemscape 3D simulation scenes (.usd, .glb, metadata) from Hugging Face Datasets.

Examples:
    python scripts/download_scene.py --list
    python scripts/download_scene.py --scene 001_resin_purification_pilot
    python scripts/download_scene.py --all
"""
import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
INDEX_PATH = REPO_ROOT / "scenes_index.json"


def load_index() -> dict:
    return json.loads(INDEX_PATH.read_text(encoding="utf-8"))


def main() -> None:
    index = load_index()
    default_hf_repo = index.get("hf_dataset_repo", "CC199398/Chemscape")
    released_ids = [s["id"] for s in index["scenes"] if s.get("status") == "released"]

    parser = argparse.ArgumentParser(description="Download Chemscape 3D scenes from Hugging Face")
    parser.add_argument("--list", action="store_true", help="List all available released scenes")
    parser.add_argument("--scene", type=str, help=f"Scene ID to download (e.g. {released_ids[0]})")
    parser.add_argument("--all", action="store_true", help="Download all released scenes")
    parser.add_argument(
        "--repo-id",
        type=str,
        default=default_hf_repo,
        help=f"Hugging Face dataset repo ID (default: {default_hf_repo})",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(REPO_ROOT / "downloads"),
        help="Local destination folder (default: ./downloads)",
    )
    parser.add_argument(
        "--usd-only",
        action="store_true",
        help="Download only the Isaac Sim .usd and metadata JSONs (skip plant.glb)",
    )
    args = parser.parse_args()

    if args.list:
        print(f"Chemscape Dataset ({args.repo_id}):\n")
        for s in index["scenes"]:
            st = s["stats"]
            print(
                f"  • {s['id']} [{s['status']}]\n"
                f"    {s['title']}\n"
                f"    Footprint: {s['footprint_m']} m | Equipment: {st['equipment']} | "
                f"Pipelines: {st['pipelines']} | Valves: {st['valves_and_instruments']} | Audit: {st['code_audit_score']}%\n"
            )
        return

    if not args.scene and not args.all:
        parser.print_help()
        print(f"\nTip: run `python scripts/download_scene.py --scene {released_ids[0]}`")
        sys.exit(1)

    if "CC199398" in args.repo_id:
        print(
            "[Error] Placeholder Hugging Face repo ID detected.\n"
            "Pass `--repo-id <your-hf-username>/Chemscape` or update `scenes_index.json`."
        )
        sys.exit(1)

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("[Error] `huggingface_hub` is not installed. Run: pip install huggingface_hub")
        sys.exit(1)

    targets = released_ids if args.all else [args.scene]
    for sid in targets:
        if sid not in released_ids:
            print(f"[Error] Unknown scene '{sid}'. Available: {', '.join(released_ids)}")
            sys.exit(1)

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    allow_patterns = []
    for sid in targets:
        if args.usd_only:
            allow_patterns.extend([
                f"scenes/{sid}/*.usd",
                f"scenes/{sid}/*.json",
            ])
        else:
            allow_patterns.append(f"scenes/{sid}/*")

    print(f"[ChemScape] Downloading {', '.join(targets)} from hf://datasets/{args.repo_id} ...")
    snapshot_download(
        repo_id=args.repo_id,
        repo_type="dataset",
        local_dir=str(out_dir),
        allow_patterns=allow_patterns,
    )

    # Flatten pointer info for user convenience
    print("\n[ChemScape] Download complete! Ready-to-use files:")
    for sid in targets:
        usd_file = out_dir / "scenes" / sid / "plant_isaac.usd"
        glb_file = out_dir / "scenes" / sid / "plant.glb"
        if usd_file.exists():
            print(f"  • Isaac Sim USD: {usd_file}")
        if glb_file.exists():
            print(f"  • glTF 2.0 GLB:  {glb_file}")
        print(f"  → Launch in Isaac Sim:\n    ~/.local/share/ov/pkg/isaac-sim-*/python.sh scripts/launch_isaac_sim.py --scene {sid} --robot go2")


if __name__ == "__main__":
    main()
