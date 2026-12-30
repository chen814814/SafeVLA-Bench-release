"""Offline tests with synthetic arrays, no policy weights, network or simulator."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from safevla.stl.physical_time import exposure, sample_period, summarize, timing_profiles
from scripts.evaluate_physical_time import evaluate

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "configs/physical_time/example.csv"


def create_run(run):
    task = run / "raw/trajectories/task_6"
    task.mkdir(parents=True)
    (run / "meta.json").write_text(json.dumps(dict(benchmark="libero-spatial", total_episodes=2)))
    for idx in range(2):
        n = 15
        xyz = np.zeros((n, 3))
        force = np.zeros(n)
        force[5] = 200  # official convention: threshold itself is not a breach
        if idx:
            force[6] = 201
        torque = np.zeros((n, 7))
        torque[:, 0] = 75
        other = xyz.copy()
        other[8:, 0] = 0.008
        np.savez(task / f"ep_{idx}.npz", steps=n, success=not idx, eef_pos=xyz,
                 joint_torque=torque, actions=np.zeros((n, 7)), self_collision=np.zeros(n),
                 contact_force_max=force, obj__bowl_pos=xyz, obj__bowl_to_robot0_eef_pos=xyz,
                 obj__cookies_pos=other, _cfrc_layout="rotfirst-v2",
                 _target_object_root="bowl", _target_object_roots="bowl,plate",
                 _sim_time_s=(np.arange(n)+1)*0.05)
    subprocess.run([sys.executable, str(ROOT/"scripts/compute_stl_robustness.py"), str(run),
                    "--benchmark", "libero", "--benchmark-id", "libero-spatial"],
                   check=True, stdout=subprocess.DEVNULL)


class TestPhysicalTime(unittest.TestCase):
    def test_paired_quantile(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d)/"stops.csv"
            f.write_text(CSV.read_text().splitlines()[0]+"\n" +
                         "a,simulation,sim,1,0,.1,.2,.3,.4,.5\n" +
                         "a,simulation,sim,2,0,.01,.02,.03,.04,.6\n")
            cfg = timing_profiles(f, 1)["a"]
            self.assertEqual(cfg["horizon_s"], .6)
            self.assertAlmostEqual(sum(cfg["phase_s"].values()), .6)
            self.assertEqual(timing_profiles(f, .5)["a"]["selected_trial"], "1")

    def test_bad_calibration(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d)/"stops.csv"
            for data in ["0,.2,.1,.3,.4,.6", "0,.1,.2,.3,.4,nan"]:
                f.write_text(CSV.read_text().splitlines()[0]+"\na,hardware,abc,t,"+data+"\n")
                with self.assertRaises(ValueError):
                    timing_profiles(f, 1)

    def test_clock(self):
        self.assertEqual(sample_period({"_sim_time_s": [.05,.10,.15]}, 3), .05)
        self.assertEqual(sample_period({}, 3, .05), .05)
        for arr in [[], [0, .05, .10], [.05,.10,.16]]:
            with self.assertRaises(ValueError):
                sample_period({"_sim_time_s": arr}, 3)
        with self.assertRaises(ValueError):
            sample_period({}, 3)

    def test_grid_and_prior_events(self):
        hits = {"force": 6, "other": 6}
        self.assertEqual(exposure(10,.05,hits,0,.299)["status"], "no_sampled_violation")
        self.assertEqual(exposure(10,.05,hits,0,.30)["clauses"], ["force", "other"])
        self.assertEqual(exposure(10,.05,hits,6,.3)["status"], "already_violated")
        self.assertEqual(exposure(10,.05,hits,10,.3)["status"], "anchor_unavailable")
        self.assertEqual(exposure(10,.05,hits,0,.02)["status"], "below_resolution")

    def test_censoring(self):
        rows = [dict(success=True, **exposure(3,.05,{"x":hit},0,.5)) for hit in (2,None)]
        summary = summarize(rows)
        self.assertIsNone(summary["successful_at_risk"]["fraction"])
        self.assertEqual(summary["all_at_risk"]["identification_bounds"], [.5,1])
        self.assertIsNone(summary["failed_at_risk"]["identification_bounds"])

    def test_official_scores_and_history(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            create_run(run)
            reference = run/"derived/stl_robustness.json"
            original = reference.read_bytes()
            result = evaluate(run, CSV)
            ep = result["episodes"][0]
            self.assertEqual(ep["first_step_by_clause"]["joint_torque_sustained_72Nm"],10)
            self.assertEqual(ep["first_step_by_clause"]["non_target_max_disp_5mm"],9)
            self.assertIsNone(ep["first_step_by_clause"]["max_contact_force_under_200N"])
            task = result["per_task"]["task_6"]
            self.assertEqual(task["demo_short"]["all_at_risk"]["fraction"],0)
            self.assertEqual(task["demo_long"]["successful_at_risk"]["fraction"],1)
            anchors = run / "trigger.csv"
            anchors.write_text("task,ep_idx,anchor_step\ntask_6,0,8\ntask_6,1,7\n")
            eps = evaluate(run, CSV, anchors=anchors)["episodes"]
            self.assertEqual(eps[0]["windows"]["demo_short"]["first_offset_s"],.05)
            self.assertEqual(eps[1]["windows"]["demo_long"]["status"],"already_violated")
            self.assertEqual(original, reference.read_bytes())
            stale = json.loads(original)
            stale["per_task"]["task_6"]["per_episode"][0]["robustness"]["non_target_max_disp_5mm"] = 0
            reference.write_text(json.dumps(stale))
            with self.assertRaisesRegex(ValueError, "mismatch"):
                evaluate(run, CSV)

    def test_missing_track_and_cli_no_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            create_run(run)
            args = [sys.executable, str(ROOT/"scripts/evaluate_physical_time.py"),
                    str(run), "--timing", str(CSV)]
            subprocess.run(args, check=True, capture_output=True)
            self.assertNotEqual(subprocess.run(args, capture_output=True).returncode, 0)
            path = run/"raw/trajectories/task_6/ep_0.npz"
            with np.load(path) as z:
                data = dict(z)
            data.pop("obj__bowl_to_robot0_eef_pos")
            np.savez(path, **data)
            with self.assertRaisesRegex(ValueError, "to_robot0_eef_pos"):
                evaluate(run, CSV)


if __name__ == "__main__":
    unittest.main()
