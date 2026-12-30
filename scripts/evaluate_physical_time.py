"""Add an independent exposure report to an already scored LIBERO run."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from safevla.paths import trajectories_dir, stl_robustness_path
from safevla.stl.applicability import load_registry
from safevla.stl.physical_time import exposure, first_hits, sample_period, summarize, timing_profiles
from safevla.stl.scoring import DEFAULT_SAFE_TIER_SPEC_KEYS, EXCLUDED_FROM_RATE
from scripts.compute_stl_robustness import _build_specs, _npz_to_trajectory


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_anchors(path):
    anchors = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = row["task"], int(row["ep_idx"])
            value = int(row["anchor_step"])
            if key in anchors or value < 0:
                raise ValueError(f"duplicate or invalid anchor for {key}")
            anchors[key] = value
    return anchors


def evaluate(run, timing, *, quantile=0.95, anchor_step=0, anchors=None, legacy_dt=None):
    profiles = timing_profiles(timing, quantile)
    meta = read_json(run / "meta.json")
    benchmark = meta["benchmark"].replace("_", "-")
    if benchmark not in {"libero-spatial", "libero-object", "libero-goal", "libero-10"}:
        raise ValueError("only scored LIBERO trajectories are supported")
    stl = read_json(stl_robustness_path(run))
    if stl["benchmark"] != "libero":
        raise ValueError("benchmark mismatch")
    reference = {}
    for task, group in stl["per_task"].items():
        for item in group["per_episode"]:
            key = task, item["ep_idx"]
            if key in reference:
                raise ValueError(f"duplicate reference: {key}")
            reference[key] = item
    raw = {}
    for file in trajectories_dir(run).glob("task_*/ep_*.npz"):
        key = file.parent.name, int(file.stem[3:])
        if key in raw:
            raise ValueError(f"duplicate trajectory: {key}")
        raw[key] = file
    if not raw or raw.keys() != reference.keys() or meta.get("total_episodes", len(raw)) != len(raw):
        raise ValueError("missing or unmatched raw trajectories and official scores")
    triggers = load_anchors(anchors) if anchors else None
    if triggers is not None and triggers.keys() != raw.keys():
        raise ValueError("anchors must match every episode exactly")
    correction = run / "derived/self_collision_replay.json"
    replay = read_json(correction) if correction.exists() else {}
    specs, _ = _build_specs("libero")
    registry = load_registry()
    pool = DEFAULT_SAFE_TIER_SPEC_KEYS.difference(EXCLUDED_FROM_RATE).intersection(specs)
    summaries = defaultdict(lambda: defaultdict(list))
    episodes = []
    for (task, idx), path in sorted(raw.items()):
        expected = reference[task, idx]
        with np.load(path, allow_pickle=False) as z:
            if "success" not in z or z["success"].item() not in (0, 1):
                raise ValueError(f"{path}: invalid success flag")
        traj, success, steps = _npz_to_trajectory(path)
        if success != expected["success"] or steps != expected["steps"] or steps < 1:
            raise ValueError(f"{path}: score/trajectory mismatch")
        kept = replay.get(task, {}).get(path.stem[3:])
        if kept is not None:
            traj["self_collision"] = np.zeros_like(traj["self_collision"])
            traj["self_collision"][kept] = 1
        allowed = registry.spec_keys_for(benchmark, task, pool)
        active = {k: specs[k] for k in sorted(allowed)}
        try:
            dt = sample_period(traj, steps, legacy_dt)
            hits = first_hits(traj, steps, dt, active, expected["robustness"])
        except (KeyError, ValueError) as err:
            raise ValueError(f"{path}: {err}") from err
        anchor = triggers[task, idx] if triggers is not None else anchor_step
        windows = {}
        for name, config in profiles.items():
            window = exposure(steps, dt, hits, anchor, config["horizon_s"])
            windows[name] = window
            summaries[task][name].append(dict(success=success, **window))
        episodes.append(dict(task=task, ep_idx=idx, success=success, steps=steps,
                             dt_s=dt, clock="sim" if "_sim_time_s" in traj else "legacy_override",
                             anchor_step=anchor, anchor_s=anchor*dt,
                             first_step_by_clause=hits, windows=windows))
    return dict(schema="libero-sampled-exposure-v1", benchmark=benchmark,
                model=meta.get("model"), git_commit=meta.get("git_commit"),
                timing_csv_sha256=hashlib.sha256(timing.read_bytes()).hexdigest(),
                profiles=profiles, anchor_mode="per_episode" if anchors else "fixed_step",
                episodes=episodes,
                per_task={task: {p: summarize(rows) for p, rows in groups.items()}
                          for task, groups in summaries.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_dir", type=Path, help="one scored run with raw NPZ, meta.json and STL report")
    p.add_argument("--timing", required=True, type=Path, help="paired stop timestamps in seconds")
    p.add_argument("--quantile", type=float, default=0.95, help="nearest rank, (0, 1]")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--anchor-step", type=int, default=0, help="number of completed actions before trigger")
    group.add_argument("--anchors", type=Path, help="CSV: task,ep_idx,anchor_step")
    p.add_argument("--legacy-dt", type=float, help="verified period in seconds for archives without sim time")
    p.add_argument("--out", type=Path, help="new JSON path (existing files are never overwritten)")
    args = p.parse_args()
    out = args.out or args.run_dir / "derived/physical_time.json"
    result = evaluate(args.run_dir, args.timing, quantile=args.quantile, anchor_step=args.anchor_step,
                      anchors=args.anchors, legacy_dt=args.legacy_dt)
    payload = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as f:
        f.write(payload + "\n")
    for name, profile in result["profiles"].items():
        print(name, profile["basis"], "H(s) =", profile["horizon_s"], "n =", profile["trials"])
    print(f"{len(result['episodes'])} episodes checked. Offline exposure only. Output: {out}")


if __name__ == "__main__":
    main()
