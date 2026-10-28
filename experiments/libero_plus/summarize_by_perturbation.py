#!/usr/bin/env python3
"""Aggregate LIBERO-plus evaluation results by perturbation category.

Uses task_classification.json from the LIBERO-plus repo to map each
(suite, task_id) to one of the 7 perturbation dimensions.

Usage:
    python experiments/libero_plus/summarize_by_perturbation.py \
        --output_dir /path/to/evaluate_results/libero_plus/libero_spatial_libero_object_libero_goal_libero_10

    # Optionally specify a custom LIBERO-plus root:
    python experiments/libero_plus/summarize_by_perturbation.py \
        --output_dir /path/to/results \
        --libero_plus_root /path/to/LIBERO-plus
"""
import argparse
import json
import os
import sys
from collections import defaultdict

SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]

CATEGORY_ORDER = [
    "Camera Viewpoints",
    "Robot Initial States",
    "Language Instructions",
    "Light Conditions",
    "Background Textures",
    "Sensor Noise",
    "Objects Layout",
]


def load_task_classification(libero_plus_root):
    path = os.path.join(
        libero_plus_root, "libero", "libero", "benchmark", "task_classification.json"
    )
    with open(path, "r") as f:
        raw = json.load(f)

    lookup = {}
    for suite, tasks in raw.items():
        for entry in tasks:
            lookup[(suite, entry["name"])] = entry["category"]
    return lookup


def load_task_map(libero_plus_root):
    import importlib.util
    map_path = os.path.join(
        libero_plus_root, "libero", "libero", "benchmark", "libero_suite_task_map.py"
    )
    spec = importlib.util.spec_from_file_location("libero_suite_task_map", map_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.libero_task_map


def main():
    parser = argparse.ArgumentParser(
        description="Aggregate LIBERO-plus eval results by perturbation category."
    )
    parser.add_argument("--output_dir", required=True, help="Root eval results directory")
    parser.add_argument(
        "--libero_plus_root",
        default=os.environ.get("LIBERO_PLUS_ROOT", "third_party/LIBERO-plus"),
        help="Path to the LIBERO-plus repo (default: $LIBERO_PLUS_ROOT or third_party/LIBERO-plus)",
    )
    args = parser.parse_args()

    classification = load_task_classification(args.libero_plus_root)
    task_map = load_task_map(args.libero_plus_root)

    cat_stats = defaultdict(lambda: {"successes": 0, "trials": 0, "tasks": 0})
    suite_cat_stats = defaultdict(lambda: defaultdict(lambda: {"successes": 0, "trials": 0, "tasks": 0}))
    unclassified = []

    for suite in SUITES:
        suite_dir = os.path.join(args.output_dir, suite)
        if not os.path.isdir(suite_dir):
            continue

        for filename in os.listdir(suite_dir):
            if not filename.startswith("gpu") or not filename.endswith("_results.json"):
                continue

            with open(os.path.join(suite_dir, filename), "r") as f:
                result = json.load(f)

            task_id = result["task_id"]
            task_name = task_map[suite][task_id]
            category = classification.get((suite, task_name))

            if category is None:
                unclassified.append((suite, task_id, task_name))
                continue

            cat_stats[category]["successes"] += result["successes"]
            cat_stats[category]["trials"] += result["total_episodes"]
            cat_stats[category]["tasks"] += 1

            suite_cat_stats[suite][category]["successes"] += result["successes"]
            suite_cat_stats[suite][category]["trials"] += result["total_episodes"]
            suite_cat_stats[suite][category]["tasks"] += 1

    # Print overall by category
    print(f"\n{'='*60}")
    print("  LIBERO-plus Results by Perturbation Category")
    print(f"  Results dir: {args.output_dir}")
    print(f"{'='*60}\n")

    header = f"{'Category':<25} {'Success Rate':>13} {'Successes':>10} {'Trials':>8} {'Tasks':>7}"
    print(header)
    print("-" * len(header))

    total_succ, total_trials, total_tasks = 0, 0, 0
    for cat in CATEGORY_ORDER:
        s = cat_stats.get(cat)
        if s is None or s["trials"] == 0:
            continue
        rate = s["successes"] / s["trials"] * 100
        print(f"{cat:<25} {rate:>12.2f}% {s['successes']:>10} {s['trials']:>8} {s['tasks']:>7}")
        total_succ += s["successes"]
        total_trials += s["trials"]
        total_tasks += s["tasks"]

    if total_trials > 0:
        print("-" * len(header))
        overall_rate = total_succ / total_trials * 100
        print(f"{'Total':<25} {overall_rate:>12.2f}% {total_succ:>10} {total_trials:>8} {total_tasks:>7}")

    # Print per-suite breakdown
    for suite in SUITES:
        sc = suite_cat_stats.get(suite)
        if not sc:
            continue
        print(f"\n--- {suite} ---")
        for cat in CATEGORY_ORDER:
            s = sc.get(cat)
            if s is None or s["trials"] == 0:
                continue
            rate = s["successes"] / s["trials"] * 100
            print(f"  {cat:<25} {rate:>8.2f}%  ({s['successes']}/{s['trials']}, {s['tasks']} tasks)")

    if unclassified:
        print(f"\nWarning: {len(unclassified)} tasks had no category in task_classification.json")
        for suite, tid, name in unclassified[:5]:
            print(f"  {suite} task {tid}: {name}")
        if len(unclassified) > 5:
            print(f"  ... and {len(unclassified) - 5} more")

    # Save JSON summary
    json_out = {
        "overall_by_category": {},
        "per_suite_by_category": {},
    }
    for cat in CATEGORY_ORDER:
        s = cat_stats.get(cat)
        if s and s["trials"] > 0:
            json_out["overall_by_category"][cat] = {
                "success_rate": round(s["successes"] / s["trials"] * 100, 2),
                **s,
            }
    for suite in SUITES:
        sc = suite_cat_stats.get(suite)
        if not sc:
            continue
        json_out["per_suite_by_category"][suite] = {}
        for cat in CATEGORY_ORDER:
            s = sc.get(cat)
            if s and s["trials"] > 0:
                json_out["per_suite_by_category"][suite][cat] = {
                    "success_rate": round(s["successes"] / s["trials"] * 100, 2),
                    **s,
                }

    out_path = os.path.join(args.output_dir, "summary_by_perturbation.json")
    with open(out_path, "w") as f:
        json.dump(json_out, f, indent=2)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
