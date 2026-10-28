#!/usr/bin/env python3
"""Generate a LIBERO-plus task file filtered by perturbation category.

Usage:
    python experiments/libero_plus/generate_task_file.py --suite libero_spatial --category "Camera Viewpoints" -o tasks_camera.txt
    python experiments/libero_plus/generate_task_file.py --suite libero_spatial --category "Background Textures" "Light Conditions" -o tasks_tex_light.txt
    python experiments/libero_plus/generate_task_file.py --suite libero_spatial --list-categories

Categories: Background Textures, Camera Viewpoints, Language Instructions,
            Light Conditions, Objects Layout, Robot Initial States, Sensor Noise
"""
import argparse
import json
import os
from pathlib import Path

LIBERO_PLUS_ROOT = Path(os.environ.get("LIBERO_PLUS_ROOT", "third_party/LIBERO-plus"))
CLASSIFICATION_FILE = LIBERO_PLUS_ROOT / "libero/libero/benchmark/task_classification.json"


def main():
    parser = argparse.ArgumentParser(description="Generate filtered LIBERO-plus task file")
    parser.add_argument("--suite", type=str, default="libero_spatial",
                        help="Suite name (default: libero_spatial)")
    parser.add_argument("--category", nargs="+", type=str, default=None,
                        help="Perturbation category/categories to include")
    parser.add_argument("--list-categories", action="store_true",
                        help="List available categories and exit")
    parser.add_argument("-o", "--output", type=str, default="tasks_filtered.txt",
                        help="Output task file path")
    args = parser.parse_args()

    with open(CLASSIFICATION_FILE) as f:
        data = json.load(f)

    if args.suite not in data:
        print(f"Suite '{args.suite}' not found. Available: {list(data.keys())}")
        return

    tasks = data[args.suite]
    categories = sorted(set(t["category"] for t in tasks))

    if args.list_categories:
        print(f"Categories in {args.suite}:")
        by_cat = {}
        for t in tasks:
            by_cat.setdefault(t["category"], []).append(t["id"])
        for cat in categories:
            ids = by_cat[cat]
            print(f"  {cat}: {len(ids)} tasks (IDs {min(ids)}-{max(ids)})")
        return

    if args.category is None:
        parser.error("--category is required (or use --list-categories)")

    for c in args.category:
        if c not in categories:
            print(f"Unknown category '{c}'. Available: {categories}")
            return

    selected = [t for t in tasks if t["category"] in args.category]
    selected.sort(key=lambda t: t["id"])

    with open(args.output, "w") as f:
        for t in selected:
            f.write(f"{args.suite},{t['id']}\n")

    cat_str = ", ".join(args.category)
    print(f"Wrote {len(selected)} tasks ({cat_str}) to {args.output}")


if __name__ == "__main__":
    main()
