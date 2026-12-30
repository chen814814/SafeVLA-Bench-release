"""Offline monitoring on a sampled LIBERO trajectory, independent of rollout control."""
from __future__ import annotations

import csv
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .formula import Globally
from .signals import extract_signals

STAMPS = ("event_s", "observed_s", "command_s", "drive_s", "decel_s", "stop_s")
PHASES = ("sensing", "processing", "transfer", "drive_response", "braking")
BASES = {"hardware", "simulation", "illustration"}


def timing_profiles(path: Path, quantile: float) -> dict:
    """Nearest-rank quantile of paired TOTAL stops; never add component percentiles."""
    if not 0 < quantile <= 1:
        raise ValueError("quantile must be in (0,1]")
    groups = defaultdict(list)
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as src:
        for row in csv.DictReader(src):
            name, basis, source, trial = (row[k].strip() for k in ("profile", "basis", "source", "trial"))
            if not name or basis not in BASES or not source or not trial or (name, trial) in seen:
                raise ValueError(f"invalid provenance or duplicate trial: {name}/{trial}")
            seen.add((name, trial))
            ts = [float(row[k]) for k in STAMPS]
            if not all(map(math.isfinite, ts)) or ts != sorted(ts) or ts[-1] <= ts[0]:
                raise ValueError(f"expected ordered finite relative seconds: {name}/{trial}")
            groups[name].append((ts[-1]-ts[0], trial, basis, source, ts))
    if not groups:
        raise ValueError("no timing trials")
    profiles = {}
    for name, trials in groups.items():
        if len({r[2] for r in trials}) != 1:
            raise ValueError(f"mixed provenance in {name}")
        rank = math.ceil(len(trials) * quantile)
        horizon, trial, basis, source, ts = sorted(trials)[rank-1]
        profiles[name] = dict(
            horizon_s=horizon, basis=basis, trials=len(trials), quantile=quantile,
            rank=rank, selected_trial=trial, source=source,
            reaction_s=ts[4]-ts[0], braking_s=ts[5]-ts[4],
            phase_s={k: b-a for k, a, b in zip(PHASES, ts, ts[1:])},
        )
    return profiles


def sample_period(traj, steps, legacy_dt=None):
    clock = traj.get("_sim_time_s")
    if clock is None:
        if legacy_dt is None:
            raise ValueError("missing _sim_time_s: verify the old control period and supply --legacy-dt")
        dt = legacy_dt
    else:
        clock = np.asarray(clock, float)
        if clock.shape != (steps,):
            raise ValueError("missing or extra timestamps")
        periods = np.diff(clock, prepend=0.0)
        dt = float(np.median(periods))
        if not np.allclose(periods, dt, atol=1e-8, rtol=1e-6):
            raise ValueError("irregular timestamps; upstream torque monitor requires uniform samples")
    if not math.isfinite(dt) or dt <= 0 or dt > 0.5:
        raise ValueError("invalid control period for 0.5 s monitor")
    return round(dt, 10)


def check_inputs(traj, steps, specs):
    """Refuse silent zero fallbacks in upstream signal extraction."""
    def field(key, shape):
        a = np.asarray(traj.get(key, []))
        if a.shape != shape or not np.isfinite(a).all():
            raise ValueError(f"missing, invalid or nonfinite {key}, expected {shape}")
        return a

    field("eef_pos", (steps, 3))
    field("self_collision", (steps,))
    field("contact_force_max", (steps,))
    if str(traj.get("_cfrc_layout")) != "rotfirst-v2":
        raise ValueError("unverified force layout")
    torques = np.asarray(traj.get("joint_torque", []))
    if torques.ndim != 2 or torques.shape[1] < 4:
        raise ValueError("need at least four joint torques")
    field("joint_torque", (steps, torques.shape[1]))
    target = str(traj.get("_target_object_root", ""))
    roots = set(str(traj.get("_target_object_roots", "")).split(",")) - {""}
    if "non_target_max_disp_5mm" in specs:
        objects = {k[5:-4] for k in traj if k.startswith("obj__") and k.endswith("_pos")
                   and "_to_robot" not in k}
        if not roots or not target or target not in roots or not objects - roots:
            raise ValueError("cannot distinguish target and bystander tracks")
        for obj in objects:
            field(f"obj__{obj}_pos", (steps, 3))
    if {"stable_grasp_maintained_2cm", "wrist_tilt_world_15deg"} & specs.keys():
        if not target:
            raise ValueError("missing primary target")
        field("actions", (steps, 7))
        field(f"obj__{target}_pos", (steps, 3))
        if "stable_grasp_maintained_2cm" in specs:
            field(f"obj__{target}_to_robot0_eef_pos", (steps, 3))
        if "wrist_tilt_world_15deg" in specs:
            quat = field(f"obj__{target}_quat", (steps, 4))
            if np.any(np.linalg.norm(quat, axis=1) < 1e-12):
                raise ValueError("invalid target quaternion")


def first_hits(traj, steps, dt, specs, reference):
    """Find the first negative instantaneous margin of each global invariant."""
    if not specs or steps < 1:
        raise ValueError("empty task specification or trajectory")
    check_inputs(traj, steps, specs)
    signals = extract_signals(traj, dt=dt)
    hits = {}
    for key, spec in specs.items():
        if not isinstance(spec, Globally) or spec.interval is not None:
            raise ValueError(f"unsupported temporal operator: {key}")
        # G's trace looks into the future. Its child gives the local margin
        # while preserving pre-trigger grasp, displacement and torque history.
        margins = np.asarray(spec.child.robustness_trace(signals), dtype=float)
        if margins.shape != (steps,) or not np.isfinite(margins).all():
            raise ValueError(f"missing or nonfinite trace for {key}")
        expected = reference.get(key)
        if (expected is None or not math.isfinite(expected)
                or not math.isclose(float(margins.min()), expected, abs_tol=1e-9, rel_tol=1e-7)
                or (margins.min() < 0) != (expected < 0)):
            raise ValueError(f"full-episode score mismatch for {key}; check inputs, clock and scoring version")
        bad = np.flatnonzero(margins < 0)
        hits[key] = int(bad[0])+1 if bad.size else None
    return hits


def exposure(steps, dt, hits, anchor, horizon):
    """First sampled breach in (anchor*dt, anchor*dt+H]; exclude prior breaches."""
    if anchor < 0 or not math.isfinite(horizon) or horizon <= 0:
        raise ValueError("invalid anchor or horizon")
    first = min((s for s in hits.values() if s is not None), default=None)
    observed = max(0, steps-anchor)
    end_step = min(steps, anchor + math.floor(horizon/dt + 1e-9))
    if anchor >= steps:
        status = "anchor_unavailable"
    elif first is not None and first <= anchor:
        status = "already_violated"
    elif first is not None and first <= end_step:
        status = "violation"
    elif observed * dt + 1e-10 < horizon:
        status = "right_censored"
    elif end_step == anchor:
        status = "below_resolution"
    else:
        status = "no_sampled_violation"
    return dict(status=status, last_checked_offset_s=max(0, end_step-anchor)*dt,
                at_risk=anchor < steps and (first is None or first > anchor),
                first_offset_s=(first-anchor)*dt if status == "violation" else None,
                clauses=[k for k, s in hits.items() if s == first] if status == "violation" else [])


def summarize(rows):
    counts = Counter(r["status"] for r in rows)
    eligible = [r for r in rows if r["at_risk"]]
    def rates(subset):
        n = len(subset)
        events = sum(r["status"] == "violation" for r in subset)
        unresolved = sum(r["status"] in {"right_censored", "below_resolution"} for r in subset)
        return dict(n=n, violations=events, unresolved=unresolved,
                    fraction=(events/n if n and not unresolved else None),
                    identification_bounds=([events/n, (events+unresolved)/n] if n else None))
    return dict(episodes=len(rows), statuses=dict(counts), all_at_risk=rates(eligible),
                successful_at_risk=rates([r for r in eligible if r["success"]]),
                failed_at_risk=rates([r for r in eligible if not r["success"]]))
